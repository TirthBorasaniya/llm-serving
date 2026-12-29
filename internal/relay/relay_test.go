package relay

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/cut"
	"github.com/TirthBorasaniya/llm-serving/internal/fakevllm"
	"github.com/TirthBorasaniya/llm-serving/internal/sse"
	"github.com/TirthBorasaniya/llm-serving/internal/vllm"
)

var recordings = fakevllm.Recordings()

// response is what a client gets.
type response struct {
	status  int
	body    string // if it is not a stream
	events  []map[string]any
	message vllm.Message
	ids     []string // of the calls, every time one came
	finish  string
	usage   map[string]any
	problem string
	done    bool
}

// front serves one handler under each path, so that all tests share their connections.
var front = sync.OnceValue(func() *struct {
	url      string
	handlers sync.Map
	count    atomic.Int64
	client   *http.Client
} {
	f := new(struct {
		url      string
		handlers sync.Map
		count    atomic.Int64
		client   *http.Client
	})
	f.url = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h, _ := f.handlers.Load(r.URL.Path)
		h.(http.Handler).ServeHTTP(w, r)
	})).URL
	f.client = &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 64}}
	return f
})

// ask sends a request to a handler, over a real connection.
func ask(t *testing.T, h http.Handler, body []byte) *response {
	t.Helper()
	path := fmt.Sprintf("/%d", front().count.Add(1))
	front().handlers.Store(path, h)
	defer front().handlers.Delete(path)
	answer, err := front().client.Post(front().url+path, "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer answer.Body.Close()
	r := &response{status: answer.StatusCode}
	if !strings.HasPrefix(answer.Header.Get("Content-Type"), "text/event-stream") {
		data, err := io.ReadAll(answer.Body)
		if err != nil {
			t.Fatal(err)
		}
		r.body = string(data)
		return r
	}
	for events := sse.NewReader(answer.Body); ; {
		event, err := events.Next()
		if errors.Is(err, io.EOF) {
			return r
		}
		if err != nil {
			t.Fatal(err)
		}
		if r.done {
			t.Errorf("there is more after the end: %s", event)
		}
		if string(event) == "[DONE]" {
			r.done = true
			continue
		}
		var fields map[string]any
		var chunk vllm.Chunk
		if err := errors.Join(json.Unmarshal(event, &fields), json.Unmarshal(event, &chunk)); err != nil {
			t.Fatal(err)
		}
		r.events = append(r.events, fields)
		if problem, found := fields["error"].(map[string]any); found {
			r.problem = problem["message"].(string)
			continue
		}
		if usage, found := fields["usage"].(map[string]any); found {
			r.usage = usage
		}
		for _, choice := range chunk.Choices {
			if r.finish != "" {
				t.Errorf("the answer goes on after its end: %s", event)
			}
			r.message.Add(&choice.Delta)
			r.finish = choice.FinishReason
			for _, call := range choice.Delta.ToolCalls {
				if call.ID != "" {
					r.ids = append(r.ids, call.ID)
				}
			}
		}
	}
}

// change returns a request with other values for some fields. nil removes a field.
func change(t *testing.T, request json.RawMessage, fields map[string]any) []byte {
	t.Helper()
	var all map[string]any
	if err := json.Unmarshal(request, &all); err != nil {
		t.Fatal(err)
	}
	for name, value := range fields {
		if value == nil {
			delete(all, name)
		} else {
			all[name] = value
		}
	}
	return encode(all)
}

type servers struct {
	good, broken string
	calls        atomic.Int32
}

// slow starts a server that takes a moment for every event.
func (s *servers) slow(t *testing.T) string {
	t.Helper()
	fake := fakevllm.New(recordings)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fake.ServeHTTP(slowly{w}, r)
	}))
	t.Cleanup(server.Close)
	return server.URL
}

// endless starts a server that never stops writing.
func (s *servers) endless(t *testing.T) string {
	t.Helper()
	event := fmt.Sprintf(`data: {"id": "x", "prompt_token_ids": [1], "choices": [{"delta": {"content": %q}, "token_ids": [1]}]}`, strings.Repeat("x", 10_000))
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for r.Context().Err() == nil {
			fmt.Fprintf(w, "%s\n\n", event)
		}
	}))
	t.Cleanup(server.Close)
	return server.URL
}

type slowly struct{ http.ResponseWriter }

func (s slowly) FlushError() error {
	time.Sleep(2 * time.Millisecond)
	return http.NewResponseController(s.ResponseWriter).Flush()
}

func decode(event json.RawMessage, value any) error { return json.Unmarshal(event, value) }

func start(t *testing.T) *servers {
	t.Helper()
	s := &servers{}
	fake := fakevllm.New(recordings)
	good := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.calls.Add(1)
		fake.ServeHTTP(w, r)
	}))
	t.Cleanup(good.Close)
	broken := httptest.NewUnstartedServer(nil)
	broken.Config = cut.Server(good.URL)
	broken.Start()
	t.Cleanup(broken.Close)
	s.good, s.broken = good.URL, broken.URL
	return s
}

const impatient = 200 * time.Millisecond

var (
	normal = vllm.NewClient(10*time.Second, 10*time.Second)
	hasty  = vllm.NewClient(10*time.Second, impatient)
)

func relayTo(client *vllm.Client, servers ...string) http.Handler {
	return New(client, slog.New(slog.DiscardHandler)).Through(servers...)
}

func plain(m *vllm.Message) []string {
	flat := []string{string(m.Reasoning), string(m.Content)}
	for _, call := range m.Calls {
		flat = append(flat, call.Name, string(call.Arguments))
	}
	return flat
}

// check compares a broken answer with the one that did not break.
func check(got, want *response) error {
	switch {
	case got.status != http.StatusOK || got.problem != "":
		return fmt.Errorf("status %d, problem %q, %s", got.status, got.problem, got.body)
	case !got.done:
		return errors.New("the stream has no end")
	case !slices.Equal(plain(&got.message), plain(&want.message)):
		return fmt.Errorf("got %q, want %q", plain(&got.message), plain(&want.message))
	case got.finish != want.finish:
		return fmt.Errorf("the answer ended with %q, not with %q", got.finish, want.finish)
	case len(got.ids) != len(want.message.Calls):
		return fmt.Errorf("%d IDs came for %d calls", len(got.ids), len(want.message.Calls))
	case !reflect.DeepEqual(got.usage, want.usage):
		return fmt.Errorf("usage is %v, not %v", got.usage, want.usage)
	}
	for _, event := range got.events {
		for _, name := range []string{"id", "model", "created", "object"} {
			if event[name] != got.events[0][name] {
				return fmt.Errorf("%s changed from %v to %v", name, got.events[0][name], event[name])
			}
		}
	}
	return nil
}

func TestStreamIsNotChanged(t *testing.T) {
	s := start(t)
	for _, recording := range recordings {
		for _, tokens := range []bool{false, true} {
			body := change(t, recording.Request, map[string]any{"return_token_ids": tokens})
			direct := ask(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				r.URL.Path = "/v1/chat/completions"
				fakevllm.New(recordings).ServeHTTP(w, r)
			}), body)
			if got := ask(t, relayTo(normal, s.good), body); !reflect.DeepEqual(got, direct) {
				t.Errorf("%s, with tokens %v: the relay sent %v, and the server %v", recording.Name, tokens, got, direct)
			}
		}
	}
}

// less returns a smaller number if the tests have to be short, which they are when the race detector slows them down.
func less(full, short int) int {
	if testing.Short() {
		return short
	}
	return full
}

// Breaks every answer after every event, in every way.
func TestBrokenAnswerIsCompleted(t *testing.T) {
	s := start(t)
	slots := make(chan struct{}, 48)
	for i, recording := range recordings {
		t.Run(recording.Name, func(t *testing.T) {
			t.Parallel()
			// Half of the clients also want to see the tokens.
			body := change(t, recording.Request, map[string]any{"return_token_ids": i%2 == 0})
			want := ask(t, relayTo(normal, s.good), body)
			if want.finish == "" {
				t.Fatalf("the answer without a break is not complete: %+v", want)
			}
			var group sync.WaitGroup
			for after := 0; after <= len(recording.Events); after += less(1, 7) {
				for _, mode := range cut.Modes {
					slots <- struct{}{}
					group.Go(func() {
						defer func() { <-slots }()
						client := normal
						if mode == cut.Silent {
							client = hasty
						}
						// The last server is there in case this computer is so busy that the second one seems silent as well.
						r := relayTo(client, s.broken+cut.Path(cut.Chat, mode, after), s.good, s.good)
						if err := check(ask(t, r, body), want); err != nil {
							t.Errorf("%s after %d events: %v", mode, after, err)
						}
					})
				}
			}
			group.Wait()
		})
	}
}

// The servers that continue an answer die as well, at any of the steps that this takes.
func TestSeveralServersDie(t *testing.T) {
	s := start(t)
	random := rand.New(rand.NewPCG(1, 2))
	endpoints := []string{cut.Render, cut.Generate, cut.Derender}
	var group sync.WaitGroup
	slots := make(chan struct{}, 16)
	for range less(600, 60) {
		recording := recordings[random.IntN(len(recordings))]
		mode := cut.Modes[random.IntN(len(cut.Modes)-1)]
		list := []string{s.broken + cut.Path(cut.Chat, mode, random.IntN(len(recording.Events)))}
		for range 1 + random.IntN(3) {
			list = append(list, s.broken+cut.Path(endpoints[random.IntN(3)], cut.Reset, random.IntN(20)))
		}
		slots <- struct{}{}
		group.Go(func() {
			defer func() { <-slots }()
			want := ask(t, relayTo(normal, s.good), recording.Request)
			if err := check(ask(t, relayTo(normal, append(list, s.good)...), recording.Request), want); err != nil {
				t.Errorf("%s with %q: %v", recording.Name, list, err)
			}
		})
	}
	group.Wait()
}

// If an answer reaches its limit within a call, an agent must not run the incomplete call.
func TestLimitIsKept(t *testing.T) {
	s := start(t)
	recording := find(t, "write")
	for limit := 5; limit < 60; limit += less(5, 25) {
		body := change(t, recording.Request, map[string]any{"max_tokens": limit})
		for after := range limit {
			r := relayTo(normal, s.broken+cut.Path(cut.Chat, cut.Reset, after+1), s.good)
			got := ask(t, r, body)
			if got.finish != "length" || got.usage["completion_tokens"] != float64(limit) {
				t.Fatalf("limit %d, broken after %d events: it ended with %q and %v", limit, after+1, got.finish, got.usage)
			}
		}
	}
}

func find(t *testing.T, name string) fakevllm.Recording {
	t.Helper()
	i := slices.IndexFunc(recordings, func(r fakevllm.Recording) bool { return r.Name == name })
	if i < 0 {
		t.Fatalf("there is no recording %q", name)
	}
	return recordings[i]
}

// These answers cannot be continued exactly. The client gets an error, and not something that looks complete.
func TestSomeAnswersEndWithAnError(t *testing.T) {
	s := start(t)
	recording := find(t, "read")
	format := map[string]any{"structural_tag": "{}"}
	forced := slices.Clone(recordings)
	i := slices.IndexFunc(forced, func(r fakevllm.Recording) bool { return r.Name == "read" })
	forced[i].Render = vllm.Generation{"sampling_params": encode(map[string]any{"max_tokens": 3000, "structured_outputs": format})}
	strict := httptest.NewServer(fakevllm.New(forced))
	defer strict.Close()
	tests := []struct {
		name   string
		fields map[string]any
		next   string
		want   string
	}{
		{"several answers", map[string]any{"n": 2}, s.good, "several answers"},
		{"probabilities", map[string]any{"logprobs": true}, s.good, "probabilities"},
		{"a stop word", map[string]any{"stop": "END"}, s.good, "stop words"},
		{"a list of stop words", map[string]any{"stop": []string{"END"}}, s.good, "stop words"},
		{"an enforced format", nil, strict.URL, "enforced format"},
		{"no other server", nil, "http://127.0.0.1:1", "no server could complete the answer"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			r := relayTo(normal, s.broken+cut.Path(cut.Chat, cut.Reset, 20), test.next)
			got := ask(t, r, change(t, recording.Request, test.fields))
			if got.finish != "" || !got.done || !strings.Contains(got.problem, test.want) || strings.Contains(got.problem, "127.0.0.1") {
				t.Errorf("finish %q, problem %q, want an error with %q", got.finish, got.problem, test.want)
			}
		})
	}
}

func TestProblemOfTheRequestIsPassedOn(t *testing.T) {
	s := start(t)
	body := []byte(`{"stream": true, "messages": [{"role": "user", "content": "unknown"}]}`)
	got := ask(t, relayTo(normal, s.good, s.good, s.good), body)
	if got.status != http.StatusBadRequest || !strings.Contains(got.body, "no recording") {
		t.Errorf("status %d, %s", got.status, got.body)
	}
	if calls := s.calls.Load(); calls != 1 {
		t.Errorf("%d servers got the request, although the first one has refused it", calls)
	}
	for _, body := range []string{"", "[]", `{"stream": "maybe"}`} {
		if got := ask(t, relayTo(normal, s.good), []byte(body)); got.status != http.StatusBadRequest {
			t.Errorf("status %d for the request %q", got.status, body)
		}
	}
}

func TestNoServer(t *testing.T) {
	for _, list := range [][]string{nil, {"http://127.0.0.1:1", "http://127.0.0.1:1"}} {
		if got := ask(t, relayTo(normal, list...), recordings[0].Request); got.status != http.StatusBadGateway {
			t.Errorf("status %d with the servers %q", got.status, list)
		}
	}
}

func TestAnswerInOnePiece(t *testing.T) {
	s := start(t)
	body := change(t, find(t, "text").Request, map[string]any{"stream": false, "stream_options": nil})
	got := ask(t, relayTo(normal, "http://127.0.0.1:1", s.good), body)
	if got.status != http.StatusOK || !strings.Contains(got.body, "It is true if b is larger") {
		t.Errorf("status %d, %s", got.status, got.body)
	}
}

// If the client leaves, the server must not go on writing.
func TestClientLeaves(t *testing.T) {
	stopped := make(chan struct{})
	first := recordings[0].Events[0]
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: %s\n\n", first)
		_ = http.NewResponseController(w).Flush()
		<-r.Context().Done()
		close(stopped)
	}))
	defer server.Close()
	front := httptest.NewServer(relayTo(normal, server.URL, server.URL))
	defer front.Close()
	ctx, leave := context.WithCancel(context.Background())
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, front.URL, bytes.NewReader(recordings[0].Request))
	if err != nil {
		t.Fatal(err)
	}
	answer, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	defer answer.Body.Close()
	leave()
	select {
	case <-stopped:
	case <-time.After(5 * time.Second):
		t.Error("the server still writes")
	}
}

// The client leaves while another server continues the answer.
func TestClientLeavesAfterABreak(t *testing.T) {
	s := start(t)
	r := relayTo(normal, s.broken+cut.Path(cut.Chat, cut.Reset, 10), s.broken+cut.Path(cut.Generate, cut.Silent, 5), s.good)
	for range 30 {
		ctx, leave := context.WithTimeout(context.Background(), 40*time.Millisecond)
		returned := make(chan struct{})
		go func() {
			defer close(returned)
			request := httptest.NewRequestWithContext(ctx, http.MethodPost, "/", bytes.NewReader(recordings[0].Request))
			r.ServeHTTP(httptest.NewRecorder(), request)
		}()
		select {
		case <-returned:
		case <-time.After(3 * time.Second):
			t.Fatal("the relay still waits for the server")
		}
		leave()
	}
}
