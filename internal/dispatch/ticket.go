package dispatch

import (
	"context"
	"fmt"
	"net/http"
	"slices"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/relay"
)

// Ticket is a request on its way through the servers. It is the relay.Line of its answer.
type Ticket struct {
	d       *Dispatcher
	team    *team
	session *session
	number  uint64
	bytes   int
	order   []*server

	prompt, cached, written int     // how many tokens there will be, as far as anybody can tell before
	work                    float64 // and what they count
	paid                    bool    // this has been added to the work of the team

	since  time.Time // when it began to wait
	waited time.Duration
	timer  *time.Timer   // for the moment when it stops waiting for the server of its session
	ready  chan struct{} // closed when it gets a server

	server *server   // has it now
	last   *server   // had it last
	failed []*server // have failed with it
}

// Enter returns a ticket for a request of a team. bytes is the size of the request.
func (d *Dispatcher) Enter(teamName, sessionName string, bytes int) *Ticket {
	d.mu.Lock()
	defer d.mu.Unlock()
	t := &Ticket{d: d, bytes: max(bytes, 1), number: d.tickets, order: d.order(sessionName)}
	d.tickets++
	t.team = d.teams[slices.IndexFunc(d.teams, func(t *team) bool { return t.name == teamName })]
	t.session = d.sessions[sessionName]
	if t.session == nil {
		t.session = &session{perByte: tokensPerByte}
		d.sessions[sessionName] = t.session
	}
	t.session.used = time.Now()
	t.prompt = int(float64(t.bytes) * t.session.perByte)
	t.cached = min(d.cached(t.session, t.session.server), t.prompt)
	t.written = int(t.team.written)
	t.work = d.Work(t.prompt, t.cached, t.written)
	return t
}

// Work returns what the answer will probably count.
func (t *Ticket) Work() float64 { return t.work }

// Waited returns how long the request has waited for servers.
func (t *Ticket) Waited() time.Duration {
	t.d.mu.Lock()
	defer t.d.mu.Unlock()
	return t.waited
}

func (t *Ticket) tokens() int { return t.prompt + t.written }

// Next waits for a server. A request that has lost its server comes before all others of its team.
func (t *Ticket) Next(ctx context.Context) (relay.Turn, error) {
	if err := t.join(); err != nil {
		return relay.Turn{}, err
	}
	limit := time.NewTimer(t.d.MaxWait)
	defer limit.Stop()
	select {
	case <-t.ready:
	case <-ctx.Done():
	case <-limit.C:
	}
	t.d.mu.Lock()
	defer t.d.mu.Unlock()
	t.waited += time.Since(t.since)
	if t.server != nil {
		return relay.Turn{URL: t.server.url, Gone: t.server.gone}, nil
	}
	t.stopTimer()
	i := slices.Index(t.team.waiting, t)
	t.team.waiting = slices.Delete(t.team.waiting, i, i+1)
	// It may have kept a server for itself.
	t.d.dispatch()
	if ctx.Err() != nil {
		return relay.Turn{}, ctx.Err()
	}
	return relay.Turn{}, &relay.Problem{
		Status:     http.StatusServiceUnavailable,
		Message:    fmt.Sprintf("no server had room for this request within %v", t.d.MaxWait),
		RetryAfter: 10 * time.Second,
	}
}

func (t *Ticket) join() error {
	d := t.d
	d.mu.Lock()
	defer d.mu.Unlock()
	switch {
	case len(t.failed) >= d.MaxServers:
		// The request may be the reason, and then it must not get to all servers.
		return &relay.Problem{Status: http.StatusBadGateway, Message: fmt.Sprintf("%d servers have failed with this answer", len(t.failed))}
	case len(t.failed) == 0 && len(t.team.waiting) >= d.MaxWaiting:
		return &relay.Problem{Status: http.StatusTooManyRequests, Message: "too many requests of this team are waiting", RetryAfter: 5 * time.Second}
	}
	if len(t.team.waiting) == 0 {
		// Nobody saves up turns while there is nothing to do.
		t.team.turn = max(t.team.turn, d.clock)
	}
	t.since, t.ready = time.Now(), make(chan struct{})
	i, _ := slices.BinarySearchFunc(t.team.waiting, t, func(a, b *Ticket) int {
		switch {
		case (len(a.failed) > 0) != (len(b.failed) > 0):
			if len(a.failed) > 0 {
				return -1
			}
			return 1
		case a.number < b.number:
			return -1
		}
		return 1
	})
	t.team.waiting = slices.Insert(t.team.waiting, i, t)
	if patience := d.patience(t, t.session.server); patience > 0 {
		t.timer = time.AfterFunc(patience, func() {
			d.mu.Lock()
			defer d.mu.Unlock()
			d.dispatch()
		})
	}
	d.dispatch()
	return nil
}

func (t *Ticket) stopTimer() {
	if t.timer != nil {
		t.timer.Stop()
	}
}

// Leave gives the server back. If it has failed, it gets nothing new until it has passed a check.
func (t *Ticket) Leave(failed bool) {
	t.d.mu.Lock()
	defer t.d.mu.Unlock()
	t.leave(failed)
}

func (t *Ticket) leave(failed bool) {
	d, s := t.d, t.server
	t.server = nil
	s.answers--
	s.tokens -= t.tokens()
	if failed {
		t.failed = append(t.failed, s)
		if s.up {
			// All answers of a server fail together, and that is one doubt. A server that passes its checks and still
			// fails again and again is left alone for longer every time.
			s.up = false
			s.doubts++
			if s.doubts > 1 {
				s.held = time.Now().Add(min(time.Second<<min(s.doubts, 10), maxHold))
			}
			d.doubt(s.url)
		}
	}
	d.dispatch()
}

// Close ends the ticket and returns what the answer counts, now that it is known.
func (t *Ticket) Close(used relay.Used) float64 {
	d := t.d
	d.mu.Lock()
	defer d.mu.Unlock()
	if !t.paid {
		return 0
	}
	if t.server != nil {
		// Something went wrong in the middle of the answer. The server must not lose this place forever.
		t.leave(false)
	}
	prompt, cached := used.Prompt, used.Cached
	if prompt < 0 {
		prompt = t.prompt
	}
	if cached < 0 {
		cached = t.cached
	}
	cached = min(cached, prompt)
	work := d.Work(prompt, cached, used.Written)
	t.team.turn += (work - t.work) / t.team.weight
	if used.Complete {
		t.last.doubts = 0
		t.team.written += (float64(used.Written) - t.team.written) / 16
	}
	if used.Prompt > 0 {
		if len(t.failed) > 0 {
			// The last server had to read everything. That is not the fault of the team, so it only counts here.
			cached = 0
		}
		s, session := t.last, t.session
		s.read += prompt - cached + used.Written
		session.perByte = float64(prompt) / float64(t.bytes)
		session.server, session.tokens, session.read, session.used = s, prompt+used.Written, s.read, time.Now()
		if s.dead {
			session.server = nil
		}
	}
	return work
}
