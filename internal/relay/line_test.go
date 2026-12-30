package relay

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/cut"
	"github.com/TirthBorasaniya/llm-serving/internal/vllm"
)

// script is a Line with fixed turns.
type script struct {
	turns  []func(context.Context) (Turn, error)
	failed []bool
}

func (s *script) Next(ctx context.Context) (Turn, error) {
	next := s.turns[0]
	s.turns = s.turns[1:]
	return next(ctx)
}

func (s *script) Leave(failed bool) { s.failed = append(s.failed, failed) }

func at(url string) func(context.Context) (Turn, error) {
	return func(context.Context) (Turn, error) { return Turn{URL: url}, nil }
}

// send gets an answer from a line and returns the response, the work, and whether each server has failed.
func send(t *testing.T, body []byte, turns ...func(context.Context) (Turn, error)) (*http.Response, string, Used, []bool) {
	t.Helper()
	r := New(normal, slog.New(slog.DiscardHandler))
	r.beat = 10 * time.Millisecond
	q, err := newRequest(body)
	if err != nil {
		t.Fatal(err)
	}
	line, w := &script{turns: turns}, httptest.NewRecorder()
	begun := time.Now()
	used, failure := r.Answer(t.Context(), w, q, line)
	if used.Complete != (failure == nil) {
		t.Errorf("used %+v, error %v", used, failure)
	}
	if used.Complete && used.First.Before(begun) {
		t.Errorf("the first word came at %v, before the request at %v", used.First, begun)
	}
	used.First = time.Time{}
	data, err := io.ReadAll(w.Result().Body)
	if err != nil {
		t.Fatal(err)
	}
	return w.Result(), string(data), used, line.failed
}

func TestUsageIsOnlyShownIfWanted(t *testing.T) {
	s := start(t)
	body := change(t, find(t, "read").Request, map[string]any{"stream_options": nil, "return_token_ids": nil})
	for name, h := range map[string]http.Handler{
		"without a break": relayTo(normal, s.good),
		"after a break":   relayTo(normal, s.broken+cut.Path(cut.Chat, cut.Reset, 20), s.good),
	} {
		got := ask(t, h, body)
		if got.usage != nil || got.finish != "tool_calls" || !got.done {
			t.Errorf("%s: usage %v, finish %q, done %v", name, got.usage, got.finish, got.done)
		}
	}
}

func TestUsed(t *testing.T) {
	s := start(t)
	read := find(t, "read")
	var last vllm.Chunk
	for _, event := range read.Events {
		last = vllm.Chunk{}
		if err := decode(event, &last); err != nil {
			t.Fatal(err)
		}
	}
	prompt, written := last.Usage.PromptTokens, last.Usage.CompletionTokens
	broken := s.broken + cut.Path(cut.Chat, cut.Reset, 20)
	tests := []struct {
		name   string
		body   []byte
		turns  []func(context.Context) (Turn, error)
		want   Used
		failed []bool
	}{
		{"complete", read.Request, []func(context.Context) (Turn, error){at(s.good)}, Used{Prompt: prompt, Cached: -1, Written: written, Complete: true}, []bool{false}},
		{"broken", read.Request, []func(context.Context) (Turn, error){at(broken), at(s.good)}, Used{Prompt: prompt, Cached: -1, Written: written, Complete: true}, []bool{true, false}},
		{
			"broken and not completed", change(t, read.Request, map[string]any{"n": 2}),
			[]func(context.Context) (Turn, error){at(broken)}, Used{Prompt: prompt, Cached: -1, Written: 19}, []bool{true},
		},
		{
			"refused", []byte(`{"stream": true, "messages": [], "tools": []}`),
			[]func(context.Context) (Turn, error){at(s.good)}, Used{Cached: -1}, []bool{false},
		},
		{
			"dead before the first word", read.Request,
			[]func(context.Context) (Turn, error){at(s.broken + cut.Path(cut.Chat, cut.Reset, 0)), func(context.Context) (Turn, error) {
				return Turn{}, &Problem{Status: http.StatusServiceUnavailable, Message: "no room"}
			}}, Used{Prompt: -1, Cached: -1}, []bool{true},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			_, _, used, failed := send(t, test.body, test.turns...)
			if used != test.want || !reflect.DeepEqual(failed, test.failed) {
				t.Errorf("used %+v, failed %v, want %+v, %v", used, failed, test.want, test.failed)
			}
		})
	}
}

func TestProblemOfTheLine(t *testing.T) {
	s := start(t)
	full := func(context.Context) (Turn, error) {
		return Turn{}, &Problem{Status: http.StatusTooManyRequests, Message: "too many", RetryAfter: 1500 * time.Millisecond}
	}
	response, body, _, _ := send(t, find(t, "read").Request, full)
	if response.StatusCode != http.StatusTooManyRequests || response.Header.Get("Retry-After") != "2" || !strings.Contains(body, "too many") {
		t.Errorf("status %d, Retry-After %q, %s", response.StatusCode, response.Header.Get("Retry-After"), body)
	}
	_, body, _, _ = send(t, find(t, "read").Request, at(s.broken+cut.Path(cut.Chat, cut.Reset, 20)), full)
	if !strings.HasSuffix(body, "data: [DONE]\n\n") || !strings.Contains(body, `data: {"error":`) || !strings.Contains(body, "too many") {
		t.Errorf("within an answer, the client got %s", body[max(len(body)-300, 0):])
	}
}

// While the rest of an answer waits for a server, the client gets comments. Before an answer, it gets nothing, because
// the status of the response is still open.
func TestSignsOfLife(t *testing.T) {
	s := start(t)
	late := func(ctx context.Context) (Turn, error) {
		time.Sleep(100 * time.Millisecond)
		return at(s.good)(ctx)
	}
	_, body, used, _ := send(t, find(t, "read").Request, late)
	if !used.Complete || strings.Contains(body, ": waiting") {
		t.Errorf("there are comments before the answer: %.100s", body)
	}
	_, body, used, _ = send(t, find(t, "read").Request, at(s.broken+cut.Path(cut.Chat, cut.Reset, 20)), late)
	if !used.Complete || strings.Count(body, ": waiting\n\n") < 3 {
		t.Errorf("there are %d comments while the client waits", strings.Count(body, ": waiting\n\n"))
	}
}

// A check has found that a server is dead. That only matters for an answer that has not begun to move.
func TestServerIsGone(t *testing.T) {
	s := start(t)
	gone := func(url string, after time.Duration) func(context.Context) (Turn, error) {
		return func(context.Context) (Turn, error) {
			c := make(chan struct{})
			time.AfterFunc(after, func() { close(c) })
			return Turn{URL: url, Gone: c}, nil
		}
	}
	silent := s.broken + cut.Path(cut.Chat, cut.Silent, 0)
	for _, stream := range []bool{true, false} {
		body := change(t, find(t, "text").Request, map[string]any{"stream": stream})
		begun := time.Now()
		_, _, used, failed := send(t, body, gone(silent, 50*time.Millisecond), at(s.good))
		if !used.Complete || !reflect.DeepEqual(failed, []bool{true, false}) || time.Since(begun) > 5*time.Second {
			t.Errorf("stream %v: used %+v, failed %v after %v", stream, used, failed, time.Since(begun))
		}
	}
	if _, _, used, failed := send(t, find(t, "text").Request, gone(s.slow(t), 20*time.Millisecond)); !used.Complete || failed[0] {
		t.Errorf("a moving answer was given up: %+v", used)
	}
}

// leaving is a client whose connection breaks after some writes.
type leaving struct {
	*httptest.ResponseRecorder
	left int
}

func (l *leaving) Write(data []byte) (int, error) {
	if l.left--; l.left < 0 {
		return 0, io.ErrClosedPipe
	}
	return l.ResponseRecorder.Write(data)
}

func (l *leaving) WriteString(text string) (int, error) { return l.Write([]byte(text)) }

// If it is the client that has left, the server has not failed.
func TestClientLeavingIsNoFailure(t *testing.T) {
	s := start(t)
	for _, first := range []string{s.good, s.broken + cut.Path(cut.Chat, cut.Close, 10)} {
		q, err := newRequest(find(t, "read").Request)
		if err != nil {
			t.Fatal(err)
		}
		line := &script{turns: []func(context.Context) (Turn, error){at(first), at(s.good)}}
		used, err := New(normal, slog.New(slog.DiscardHandler)).Answer(t.Context(), &leaving{httptest.NewRecorder(), 10}, q, line)
		if used.Complete || line.failed[len(line.failed)-1] || !errors.Is(err, ErrLeft) {
			t.Errorf("used %+v, failed %v, error %v", used, line.failed, err)
		}
	}
}

// A client that does not read any more gives its server back after a while.
func TestClientDoesNotRead(t *testing.T) {
	s := start(t)
	r := New(normal, slog.New(slog.DiscardHandler))
	r.patience = 50 * time.Millisecond
	ended := make(chan Used, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		q, err := ReadRequest(w, req)
		if err != nil {
			t.Error(err)
		}
		used, _ := r.Answer(req.Context(), w, q, &list{[]string{s.endless(t)}})
		ended <- used
	}))
	defer server.Close()
	response, err := http.Post(server.URL, "application/json", strings.NewReader(`{"stream": true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	select {
	case used := <-ended:
		if used.Complete {
			t.Error("the answer is said to be complete")
		}
	case <-time.After(10 * time.Second):
		t.Error("the relay still writes")
	}
}
