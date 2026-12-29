// Package relay passes the answers of vLLM servers on to a client. If a server dies in the middle of an answer, another
// one continues it from the last token, and the client gets one unbroken answer.
//
// The relay does not know how a model writes tool calls. It keeps the tokens of an answer, not only its text. The next
// server continues after exactly these tokens, and then the parser of that server reads the old and the new ones
// together. What the client has already is taken off from the result, and the rest is sent.
package relay

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/vllm"
)

const (
	maxRequest = 64 << 20
	// Parsing starts at the first token every time. So that it stays cheap for the server, there is a pause of at least
	// pause between two times, and of idle times as long as the last one took.
	pause = 100 * time.Millisecond
	idle  = 10
)

// Relay is an HTTP handler for chat requests.
type Relay struct {
	servers []string
	client  *vllm.Client
	log     *slog.Logger
}

// New returns a Relay that tries the servers in this order. Each one is a base URL.
func New(servers []string, client *vllm.Client, log *slog.Logger) *Relay {
	return &Relay{servers, client, log}
}

// final is an error that another server would not change.
type final struct{ error }

func (f final) Unwrap() error { return f.error }

func (r *Relay) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	// Errors of writing to the client are not reported to anybody, because it is the client that has left.
	body, err := io.ReadAll(http.MaxBytesReader(w, req.Body, maxRequest))
	if err != nil {
		_ = reply(w, http.StatusRequestEntityTooLarge, problem(http.StatusRequestEntityTooLarge, err))
		return
	}
	q, err := newRequest(body)
	if err != nil {
		_ = reply(w, http.StatusBadRequest, problem(http.StatusBadRequest, err))
		return
	}
	a := &answer{request: q, w: w}
	try := r.stream
	if !q.stream {
		try = r.whole
	}
	ctx := req.Context()
	for _, server := range r.servers {
		err := try(ctx, server, a)
		if ctx.Err() != nil {
			return
		}
		if a.complete() {
			_ = a.close()
			return
		}
		if err == nil {
			return
		}
		if errors.As(err, new(final)) {
			_ = a.fail(err)
			return
		}
		r.log.Warn("a server did not complete an answer", "server", server, "tokens", len(a.tokens), "error", err)
	}
	_ = a.fail(errors.New("no server could complete the answer"))
}

// whole gets an answer in one piece. As long as the client has nothing, any server can start again.
func (r *Relay) whole(ctx context.Context, server string, a *answer) error {
	data, err := r.client.Whole(ctx, server, a.request.body)
	if err != nil {
		return refused(err)
	}
	return reply(a.w, http.StatusOK, data)
}

// stream begins an answer, or continues it if there is a part of it already.
func (r *Relay) stream(ctx context.Context, server string, a *answer) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	switch {
	case !a.begun:
		return r.begin(ctx, server, a)
	case a.request.fixed != "":
		return final{fmt.Errorf("the server has died, and the answer cannot be continued, because %s", a.request.fixed)}
	case a.blind || len(a.prompt) == 0:
		return final{errors.New("the server has died, and it did not say which tokens it has written")}
	}
	if a.finish == "" {
		if err := r.generate(ctx, server, a); err != nil {
			return err
		}
	}
	return r.parse(ctx, server, a)
}

func (r *Relay) begin(ctx context.Context, server string, a *answer) error {
	*a = answer{request: a.request, w: a.w}
	events, err := r.client.Chat(ctx, server, a.request.upstream)
	if err != nil {
		return refused(err)
	}
	defer events.Close()
	for {
		chunk, event, err := events.Next()
		if errors.Is(err, io.EOF) && !a.complete() {
			return io.ErrUnexpectedEOF
		}
		if err != nil {
			return refused(err)
		}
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
	var due time.Time
	for next := range arrivals {
		if next.err != nil {
			return next.err
		}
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
	// The client has left.
	return ctx.Err()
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

// refused marks an error as final if it is the fault of the request.
func refused(err error) error {
	var refusal *vllm.Refusal
	if errors.As(err, &refusal) {
		switch s := refusal.Status; {
		case s == http.StatusRequestTimeout, s == http.StatusTooManyRequests:
		case s >= 400 && s < 500:
			return final{err}
		}
	}
	return err
}
