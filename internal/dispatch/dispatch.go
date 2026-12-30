// Package dispatch decides which waiting request goes next, and to which server.
//
// Requests of people go before batch jobs. Within both, the teams take turns by the work that they have had, not by the
// number of their requests. A request goes to the server that still has its session in the cache. A server only gets what fits into it, so requests wait here, where the order
// is known, and not in the servers. That is also why no waiting request is lost when a server dies: it belongs to none.
package dispatch

import (
	"cmp"
	"hash/fnv"
	"slices"
	"sync"
	"time"
)

// Settings say how much fits into a server and how work is counted. All servers are the same.
type Settings struct {
	Answers    int           // answers that a server writes at the same time
	Tokens     int           // tokens of prompts and answers that a server holds at the same time
	Speed      float64       // tokens of a prompt that a server reads per second
	Cached     float64       // what a token counts that the server still has, if one that it has to read counts 1
	Written    float64       // what a written token counts
	MaxWait    time.Duration // how long a request waits for a server
	BatchWait  time.Duration // how long one of a batch job does
	MaxWaiting int           // how many new requests of a team can wait at the same time, and as many of its batch jobs
	MaxServers int           // how many servers can fail with the same answer
}

// Work returns what an answer counts. It is never nothing, because a team could otherwise take every turn for free.
func (s *Settings) Work(prompt, cached, written int) float64 {
	return max(float64(prompt-cached)+s.Cached*float64(cached)+s.Written*float64(written), 1)
}

const (
	// What a request is taken for until its session is known better.
	tokensPerByte = 0.25
	usualAnswer   = 400
	// A busy server can be late for a check, so one failed check says little if its answers go on.
	missedChecks = 3
	maxHold      = time.Minute
)

// Dispatcher knows all servers, teams, and sessions.
type Dispatcher struct {
	Settings
	doubt func(server string)

	mu       sync.Mutex
	servers  []*server
	teams    []*team
	sessions map[string]*session
	clock    [2]float64 // the turn that was given out last, for people and for batch jobs
	tickets  uint64
}

// The two kinds of requests. Each has turns of its own, so batch jobs of a team do not push back its people.
const (
	people = iota
	batch
)

type server struct {
	url     string
	up      bool          // it has passed a check, and no answer has failed since
	dead    bool          // it has failed a check, and passed none since
	gone    chan struct{} // closed when it is dead
	missed  int           // failed checks in a row
	doubts  int           // how often an answer has failed since one was completed
	held    time.Time     // it gets nothing before this time
	answers int           // that it has now
	tokens  int           // that these can take
	read    int           // tokens that have gone into its cache so far
	taken   bool          // what is left of it is kept for a request that comes first
}

type team struct {
	name    string
	weight  float64
	turn    [2]float64 // when its next request is due: its work so far, divided by its weight
	waiting []*Ticket  // in the order of before
	written float64    // tokens of a usual answer
}

type session struct {
	server  *server // has it in the cache
	tokens  int     // of the last prompt and its answer
	read    int     // what the server had read by then
	perByte float64 // tokens per byte of a request
	used    time.Time
}

// New returns a Dispatcher for these servers and teams. weights has the share of every team. A server gets requests as
// soon as it has passed a check. doubt is called when an answer has failed and the server should be checked at once. It
// must not wait for anything.
func New(settings Settings, servers []string, weights map[string]float64, doubt func(server string)) *Dispatcher {
	d := &Dispatcher{Settings: settings, doubt: doubt, sessions: map[string]*session{}}
	for _, url := range servers {
		d.servers = append(d.servers, &server{url: url, gone: make(chan struct{})})
	}
	for name, weight := range weights {
		d.teams = append(d.teams, &team{name: name, weight: weight, written: usualAnswer})
	}
	slices.SortFunc(d.teams, func(a, b *team) int { return cmp.Compare(a.name, b.name) })
	return d
}

// Check reports the result of a check of a server.
func (d *Dispatcher) Check(url string, healthy bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	i := slices.IndexFunc(d.servers, func(s *server) bool { return s.url == url })
	s := d.servers[i]
	if healthy {
		s.missed = 0
		if s.up || time.Now().Before(s.held) {
			return
		}
		if s.dead {
			s.dead, s.gone = false, make(chan struct{})
		}
		s.up = true
		d.dispatch()
		return
	}
	s.missed++
	if s.up && s.missed < missedChecks {
		return
	}
	s.up = false
	if s.dead {
		return
	}
	s.dead = true
	close(s.gone)
	for _, session := range d.sessions {
		if session.server == s {
			session.server = nil
		}
	}
	d.dispatch()
}

// Up returns how many servers can get requests.
func (d *Dispatcher) Up() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	up := 0
	for _, s := range d.servers {
		if s.up {
			up++
		}
	}
	return up
}

// Status is what happens at one moment.
type Status struct {
	Servers []ServerStatus
	Waiting []WaitingStatus
}

// ServerStatus is how much a server has to do.
type ServerStatus struct {
	URL     string
	Up      bool // it can get requests
	Answers int
	Tokens  int // that these answers can take
}

// WaitingStatus is how many requests of one kind wait in a team.
type WaitingStatus struct {
	Team     string
	Batch    bool
	Requests int
	Tokens   int
}

// Status returns what happens at the moment.
func (d *Dispatcher) Status() Status {
	d.mu.Lock()
	defer d.mu.Unlock()
	var status Status
	for _, s := range d.servers {
		status.Servers = append(status.Servers, ServerStatus{s.url, s.up, s.answers, s.tokens})
	}
	for _, t := range d.teams {
		kinds := [2]WaitingStatus{people: {Team: t.name}, batch: {Team: t.name, Batch: true}}
		for _, ticket := range t.waiting {
			kinds[ticket.kind].Requests++
			kinds[ticket.kind].Tokens += ticket.tokens()
		}
		status.Waiting = append(status.Waiting, kinds[:]...)
	}
	return status
}

// Forget drops the sessions that were not used since a time.
func (d *Dispatcher) Forget(since time.Time) {
	d.mu.Lock()
	defer d.mu.Unlock()
	for name, s := range d.sessions {
		if s.used.Before(since) {
			delete(d.sessions, name)
		}
	}
}

// cached returns how many tokens of a session a server still has. It keeps what was used last, so a session is gone when
// the server has read as much as fits into it since then.
func (d *Dispatcher) cached(s *session, on *server) int {
	if on == nil || s.server != on || on.read-s.read > d.Tokens {
		return 0
	}
	return s.tokens
}

// dispatch gives out the room that there is. mu has to be held here and in everything below.
func (d *Dispatcher) dispatch() {
	now := time.Now()
	for _, s := range d.servers {
		s.taken = false
	}
	seen := make(map[*team]int, len(d.teams)) // requests of a team that cannot go now
	for d.room() {
		var first *team
		var ticket *Ticket
		for _, t := range d.teams {
			if seen[t] == len(t.waiting) {
				continue
			}
			if next := t.waiting[seen[t]]; first == nil || next.due(ticket) {
				first, ticket = t, next
			}
		}
		if first == nil {
			return
		}
		s, free := d.place(ticket, now)
		if free {
			first.waiting = slices.Delete(first.waiting, seen[first], seen[first]+1)
			d.give(ticket, s)
			continue
		}
		seen[first]++
		if s != nil {
			// Nobody gets ahead of this request on its server. Otherwise a large one would wait forever, because a small
			// one always fits first.
			s.taken = true
		}
	}
}

func (d *Dispatcher) room() bool {
	return slices.ContainsFunc(d.servers, func(s *server) bool { return s.up && !s.taken && s.answers < d.Answers })
}

// place returns the server for a request, and whether it can go there now.
func (d *Dispatcher) place(t *Ticket, now time.Time) (*server, bool) {
	servers := d.choices(t)
	if len(servers) == 0 {
		return nil, false
	}
	if d.fits(t, servers[0]) {
		return servers[0], true
	}
	if now.Sub(t.since) >= d.patience(t, servers[0]) {
		for _, s := range servers[1:] {
			if d.fits(t, s) {
				return s, true
			}
		}
	}
	return servers[0], false
}

func (d *Dispatcher) fits(t *Ticket, s *server) bool {
	// What is larger than a server gets one for itself. The server has to say whether it is too large.
	return !s.taken && s.answers < d.Answers && (s.answers == 0 || s.tokens+t.tokens() <= d.Tokens)
}

// patience returns how long a request waits for the server that has its session: as long as another server would need to
// read the session again. Whichever would have been better, this costs at most twice as much.
func (d *Dispatcher) patience(t *Ticket, s *server) time.Duration {
	return time.Duration(float64(d.cached(t.session, s)) / d.Speed * float64(time.Second))
}

// choices returns the servers that can take a request, the best one first.
func (d *Dispatcher) choices(t *Ticket) []*server {
	servers := make([]*server, 0, len(t.order))
	for _, s := range t.order {
		if s.up && !slices.Contains(t.failed, s) {
			servers = append(servers, s)
		}
	}
	if len(servers) == 0 {
		// All of them have failed with this answer, but some are well again.
		for _, s := range t.order {
			if s.up {
				servers = append(servers, s)
			}
		}
	}
	if home := slices.Index(servers, t.session.server); home >= 0 {
		s := servers[home]
		copy(servers[1:], servers[:home])
		servers[0] = s
	} else if len(servers) > 1 && servers[0].tokens-servers[1].tokens > d.Tokens/4 {
		// A new session has nothing to lose, so it evens out what chance has made uneven.
		servers[0], servers[1] = servers[1], servers[0]
	}
	return servers
}

func (d *Dispatcher) give(t *Ticket, s *server) {
	turn := &t.team.turn[t.kind]
	d.clock[t.kind] = max(d.clock[t.kind], *turn)
	if !t.paid {
		// An answer that has lost its server has paid already.
		t.paid = true
		*turn += t.work / t.team.weight
	}
	s.answers++
	s.tokens += t.tokens()
	t.server, t.last = s, s
	if t.session.server != s {
		t.session.server, t.session.tokens = s, 0
	}
	t.stopTimer()
	close(t.ready)
}

// order returns all servers in an order that is always the same for a session and different for others. If a server dies,
// only its own sessions move, and after a restart of this program, sessions go where they were.
func (d *Dispatcher) order(session string) []*server {
	score := func(s *server) uint64 {
		h := fnv.New64a()
		h.Write([]byte(session))
		h.Write([]byte{0})
		h.Write([]byte(s.url))
		// The last bytes hardly reach the high bits otherwise, and these decide.
		x := h.Sum64()
		x ^= x >> 32
		x *= 0xd6e8feb86659fd93
		return x ^ x>>32
	}
	servers := slices.Clone(d.servers)
	slices.SortFunc(servers, func(a, b *server) int { return cmp.Compare(score(b), score(a)) })
	return servers
}
