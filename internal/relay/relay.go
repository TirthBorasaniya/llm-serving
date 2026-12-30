// Package relay passes the answers of vLLM servers on to a client. If a server dies in the middle of an answer, another
// one continues it from the last token, and the client gets one unbroken answer.
//
// The relay does not know how a model writes tool calls. It keeps the tokens of an answer, not only its text. The next
// server continues after exactly these tokens, and then the parser of that server reads the old and the new ones
// together. What the client has already is taken off from the result, and the rest is sent.
package relay

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/vllm"
)

const (
	// Parsing starts at the first token every time. So that it stays cheap for the server, there is a pause of at least
	// pause between two times, and of idle times as long as the last one took.
	pause = 100 * time.Millisecond
	idle  = 10
)

// Relay passes answers on.
type Relay struct {
	client *vllm.Client
	log    *slog.Logger
	beat   time.Duration // how often a client that waits for the rest of its answer gets a sign of life
	// How long a client can take to accept something. It has a place on a server all the time.
	patience time.Duration
}

// New returns a Relay.
func New(client *vllm.Client, log *slog.Logger) *Relay {
	return &Relay{client, log, 5 * time.Second, 30 * time.Second}
}

// Through returns a handler for chat requests that tries these servers for every answer, in this order, each one once.
func (r *Relay) Through(servers ...string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		q, err := ReadRequest(w, req)
		if err != nil {
			_ = (&answer{w: w}).fail(err)
			return
		}
		_, _ = r.Answer(req.Context(), w, q, &list{servers})
	})
}

// final is an error that another server would not change.
type final struct{ error }

func (f final) Unwrap() error { return f.error }

// Answer gets the answer to a request from the servers in line and passes it on. It returns what that has taken, and why
// the client does not have the whole answer, if it does not. The client knows that already, unless it has left.
func (r *Relay) Answer(ctx context.Context, w http.ResponseWriter, q *Request, line Line) (Used, error) {
	a := &answer{request: q, w: w, patience: r.patience}
	for {
		turn, err := r.wait(ctx, a, line)
		if err == nil {
			err = r.try(ctx, turn, a)
			failed := err != nil && !a.complete() && ctx.Err() == nil && !errors.As(err, new(final))
			line.Leave(failed)
			if failed {
				r.log.Warn("a server did not complete an answer", "server", turn.URL, "tokens", len(a.tokens), "error", err)
				if err = a.stuck(); err == nil {
					continue
				}
			}
		}
		// If something cannot be written here, it is because the client has left.
		switch {
		case a.complete():
			err = nil
			_ = a.close()
		case ctx.Err() != nil:
			err = fmt.Errorf("%w: %w", ErrLeft, ctx.Err())
		default:
			_ = a.fail(err)
		}
		return a.used(), err
	}
}

// wait gets the next server for an answer.
func (r *Relay) wait(ctx context.Context, a *answer, line Line) (Turn, error) {
	if !a.begun {
		return line.Next(ctx)
	}
	type place struct {
		turn Turn
		err  error
	}
	found := make(chan place, 1)
	go func() {
		turn, err := line.Next(ctx)
		found <- place{turn, err}
	}()
	signs := time.NewTicker(r.beat)
	defer signs.Stop()
	for {
		select {
		case p := <-found:
			return p.turn, p.err
		case <-signs.C:
			_ = a.beat()
		}
	}
}

// try lets one server begin or continue an answer.
func (r *Relay) try(ctx context.Context, turn Turn, a *answer) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	a.tried = true
	a.moving.Store(false)
	if turn.Gone != nil {
		go func() {
			select {
			case <-turn.Gone:
				// An answer that moves shows better than any check that its server is alive.
				if !a.moving.Load() {
					cancel()
				}
			case <-ctx.Done():
			}
		}()
	}
	switch {
	case !a.request.stream:
		return r.whole(ctx, turn.URL, a)
	case !a.begun:
		return r.begin(ctx, turn.URL, a)
	case a.finish == "":
		if err := r.generate(ctx, turn.URL, a); err != nil {
			return err
		}
	}
	return r.parse(ctx, turn.URL, a)
}

// whole gets an answer in one piece. As long as the client has nothing, any server can start again.
func (r *Relay) whole(ctx context.Context, server string, a *answer) error {
	data, err := r.client.Whole(ctx, server, a.request.body)
	if err != nil {
		return a.refuse(err)
	}
	var result struct{ Usage *vllm.Usage }
	// Without the number of tokens, the answer is still good.
	_ = json.Unmarshal(data, &result)
	a.usage = result.Usage
	a.begun, a.whole, a.first = true, true, time.Now()
	return reply(a.w, http.StatusOK, data)
}

func (r *Relay) begin(ctx context.Context, server string, a *answer) error {
	a.restart()
	events, err := r.client.Chat(ctx, server, a.request.upstream)
	if err != nil {
		return a.refuse(err)
	}
	defer events.Close()
	for {
		chunk, event, err := events.Next()
		if errors.Is(err, io.EOF) && !a.complete() {
			return io.ErrUnexpectedEOF
		}
		if err != nil {
			return a.refuse(err)
		}
		a.moving.Store(true)
		if err := a.pass(chunk, event); err != nil {
			return err
		}
	}
}

// generate lets a server write the rest of an answer.
func (r *Relay) generate(ctx context.Context, server string, a *answer) error {
	g, err := r.client.Render(ctx, server, a.request.upstream)
	if err != nil {
		return err
	}
	if err := g.Continue(a.prompt, a.tokens); err != nil {
		return final{err}
	}
	events, err := r.client.Generate(ctx, server, g)
	if err != nil {
		return err
	}
	defer events.Close()

	type arrival struct {
		chunk *vllm.Chunk
		err   error
	}
	arrivals := make(chan arrival, 256)
	go func() {
		defer close(arrivals)
		for {
			chunk, _, err := events.Next()
			select {
			case arrivals <- arrival{chunk, err}:
			case <-ctx.Done():
				return
			}
			if err != nil {
				return
			}
		}
	}()
	signs := time.NewTicker(r.beat)
	defer signs.Stop()
	var due time.Time
	for {
		var next arrival
		var open bool
		select {
		case <-signs.C:
			_ = a.beat()
			continue
		case next, open = <-arrivals:
		}
		if !open {
			// The client has left, or the server is gone.
			return ctx.Err()
		}
		if next.err != nil {
			return next.err
		}
		a.moving.Store(true)
		if err := a.take(next.chunk); err != nil {
			return err
		}
		if a.finish != "" {
			return nil
		}
		if len(arrivals) > 0 || time.Now().Before(due) {
			continue
		}
		start := time.Now()
		if err := r.parse(ctx, server, a); err != nil {
			return err
		}
		due = time.Now().Add(max(pause, idle*time.Since(start)))
	}
}

// parse lets a server read all tokens of the answer, and sends the client what it lacks.
func (r *Relay) parse(ctx context.Context, server string, a *answer) error {
	parsed, err := r.client.Derender(ctx, server, a.request.upstream, a.prompt, a.visibleTokens(), a.finish)
	if err != nil {
		return err
	}
	if err := a.add(parsed); err != nil {
		return final{err}
	}
	return nil
}

// refuse marks an error as final if it is the fault of the request.
func (a *answer) refuse(err error) error {
	var refusal *vllm.Refusal
	if errors.As(err, &refusal) {
		switch s := refusal.Status; {
		case s == http.StatusRequestTimeout, s == http.StatusTooManyRequests:
		case s >= 400 && s < 500:
			a.refused = true
			return final{err}
		}
	}
	return err
}
