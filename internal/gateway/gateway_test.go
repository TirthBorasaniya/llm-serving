package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/fakevllm"
	"github.com/TirthBorasaniya/llm-serving/internal/redis/redistest"
	"github.com/TirthBorasaniya/llm-serving/internal/relay"
	"github.com/TirthBorasaniya/llm-serving/internal/sse"
	"github.com/TirthBorasaniya/llm-serving/internal/vllm"
)

var recordings = fakevllm.Recordings()

// machine is a fake vLLM server that can die and come back at the same address. It takes a moment for every event.
type machine struct {
	t       *testing.T
	address string
	server  *http.Server
	running atomic.Int32
	most    atomic.Int32 // that ran at the same time
	begun   atomic.Int32
	resumed atomic.Int32
}

func newMachine(t *testing.T) *machine {
	m := &machine{t: t, address: "127.0.0.1:0"}
	m.live()
	t.Cleanup(m.die)
	return m
}

func (m *machine) live() {
	listener, err := net.Listen("tcp", m.address)
	if err != nil {
		m.t.Fatal(err)
	}
	m.address = listener.Addr().String()
	fake := fakevllm.New(recordings)
	m.server = &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			return
		case "/v1/chat/completions":
			m.begun.Add(1)
		case "/inference/v1/generate":
			m.resumed.Add(1)
		default:
			fake.ServeHTTP(w, r)
			return
		}
		running := m.running.Add(1)
		var once sync.Once
		over := func() { once.Do(func() { m.running.Add(-1) }) }
		defer over()
		for most := m.most.Load(); running > most && !m.most.CompareAndSwap(most, running); most = m.most.Load() {
		}
		fake.ServeHTTP(slowly{w, over}, r)
	})}
	go func() { _ = m.server.Serve(listener) }()
}

// die closes all connections at once and takes no new ones, like a process that was killed.
func (m *machine) die() { _ = m.server.Close() }

func (m *machine) url() string { return "http://" + m.address }

type slowly struct {
	http.ResponseWriter
	over func()
}

func (s slowly) Write(data []byte) (int, error) {
	if bytes.Contains(data, []byte("[DONE]")) {
		// The answer is over before the client knows it.
		s.over()
	}
	return s.ResponseWriter.Write(data)
}

func (s slowly) FlushError() error {
	time.Sleep(3 * time.Millisecond)
	return http.NewResponseController(s.ResponseWriter).Flush()
}

// open starts a gateway for two teams, whose keys are their names.
func open(t *testing.T, change func(*Config), machines ...*machine) string {
	t.Helper()
	url, _ := openWithMetrics(t, change, machines...)
	return url
}

func openWithMetrics(t *testing.T, change func(*Config), machines ...*machine) (string, http.Handler) {
	t.Helper()
	var c Config
	data, err := json.Marshal(map[string]any{"teams": []Team{
		{Name: "red", KeySHA256: hash([]byte("red"))}, {Name: "blue", KeySHA256: hash([]byte("blue"))},
	}, "servers": func() (urls []string) {
		for _, m := range machines {
			urls = append(urls, m.url())
		}
		return urls
	}()})
	if err != nil {
		t.Fatal(err)
	}
	parsed, err := parse(data)
	if err != nil {
		t.Fatal(err)
	}
	c = *parsed
	if change != nil {
		change(&c)
	}
	g, err := New(&c, slog.New(slog.DiscardHandler))
	if err != nil {
		t.Fatal(err)
	}
	g.every = 20 * time.Millisecond
	ctx, stop := context.WithCancel(context.Background())
	ended := make(chan struct{})
	go func() {
		g.Run(ctx)
		close(ended)
	}()
	server := httptest.NewServer(g)
	t.Cleanup(func() {
		server.Close()
		stop()
		<-ended
	})
	return server.URL, g.Metrics()
}

// result is what a client got.
type result struct {
	status  int
	header  http.Header
	body    string
	message vllm.Message
	finish  string
	problem string
	done    bool
}

func (r *result) String() string {
	flat := []string{strconv.Itoa(r.status), string(r.message.Content), r.finish, r.problem, r.body}
	for _, call := range r.message.Calls {
		flat = append(flat, call.Name, string(call.Arguments))
	}
	return strings.Join(flat, " | ")
}

func ask(t *testing.T, url, key, session string, request []byte) *result {
	t.Helper()
	r, err := http.NewRequest(http.MethodPost, url+"/v1/chat/completions", bytes.NewReader(request))
	if err != nil {
		t.Error(err)
		return &result{}
	}
	if key != "" {
		r.Header.Set("Authorization", "Bearer "+key)
	}
	if session != "" {
		r.Header.Set("X-Session-ID", session)
	}
	response, err := http.DefaultClient.Do(r)
	if err != nil {
		t.Error(err)
		return &result{}
	}
	defer response.Body.Close()
	got := &result{status: response.StatusCode, header: response.Header}
	if got.status != http.StatusOK {
		data, err := io.ReadAll(response.Body)
		if err != nil {
			t.Error(err)
		}
		got.body = string(data)
		return got
	}
	for events := sse.NewReader(response.Body); ; {
		event, err := events.Next()
		if errors.Is(err, io.EOF) {
			return got
		}
		if err != nil {
			t.Error(err)
			return got
		}
		if string(event) == "[DONE]" {
			got.done = true
			continue
		}
		var chunk vllm.Chunk
		if err := json.Unmarshal(event, &chunk); err != nil {
			t.Error(err)
			return got
		}
		if chunk.Error != nil {
			got.problem = string(chunk.Error)
		}
		for _, choice := range chunk.Choices {
			got.message.Add(&choice.Delta)
			got.finish = choice.FinishReason
		}
	}
}

func wait(t *testing.T, what string, until func() bool) {
	t.Helper()
	for range 1000 {
		if until() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("waited in vain until %s", what)
}

func TestKeys(t *testing.T) {
	t.Parallel()
	url := open(t, nil, newMachine(t))
	for key, want := range map[string]int{"red": 200, "blue": 200, "green": 401, "": 401, hash([]byte("red")): 401} {
		got := ask(t, url, key, "", recordings[0].Request)
		if got.status != want {
			t.Errorf("the key %q got status %d, want %d", key, got.status, want)
		}
		if want == 200 && (got.finish != "tool_calls" || !got.done) {
			t.Errorf("the answer is not complete: %v", got)
		}
	}
	if got := ask(t, url, "red", "", []byte("{")); got.status != 400 {
		t.Errorf("a broken request got status %d", got.status)
	}
}

func TestBudget(t *testing.T) {
	t.Parallel()
	url := open(t, func(c *Config) { c.Teams[0].DailyTokens = 500 }, newMachine(t))
	if got := ask(t, url, "red", "", recordings[0].Request); got.finish != "tool_calls" {
		t.Errorf("the first request got %v", got)
	}
	got := ask(t, url, "red", "", recordings[0].Request)
	after, err := strconv.Atoi(got.header.Get("Retry-After"))
	if got.status != http.StatusTooManyRequests || err != nil || after > 24*60*60 || !strings.Contains(got.body, "budget") {
		t.Errorf("without a budget, the team got %v and Retry-After %q", got, got.header.Get("Retry-After"))
	}
	if got := ask(t, url, "blue", "", recordings[0].Request); got.finish != "tool_calls" {
		t.Errorf("the other team got %v", got)
	}
}

// Two gateways share a budget, and one that starts again still knows it. If Redis is down, the agents go on.
func TestBudgetInRedis(t *testing.T) {
	store := redistest.Start(t)
	m := newMachine(t)
	run := fmt.Sprint(time.Now().UnixNano())
	start := func() string {
		return open(t, func(c *Config) {
			c.Gateways, c.Redis = 2, store.URL
			c.RedisPassword = store.Password
			c.Teams[0].DailyTokens = 500
			for i := range c.Teams {
				// Another run of this test can have left its counts.
				c.Teams[i].Name += run
			}
		}, m)
	}
	one, two := start(), start()
	if got := ask(t, one, "red", "", recordings[0].Request); got.finish != "tool_calls" {
		t.Errorf("the first request got %v", got)
	}
	for name, url := range map[string]string{"the other gateway": two, "a gateway that starts again": start()} {
		if got := ask(t, url, "red", "", recordings[0].Request); got.status != http.StatusTooManyRequests {
			t.Errorf("%s does not know that the budget is used up: %v", name, got)
		}
	}
	store.Down()
	if got := ask(t, two, "blue", "", recordings[0].Request); got.finish != "tool_calls" {
		t.Errorf("without Redis, a request got %v", got)
	}
	if got := ask(t, two, "red", "", recordings[0].Request); got.status != http.StatusTooManyRequests {
		t.Errorf("without Redis, the gateway forgets that the budget is used up: %v", got)
	}
	store.Up()
	if got := ask(t, one, "red", "", recordings[0].Request); got.status != http.StatusTooManyRequests {
		t.Errorf("after a restart of Redis, the budget is there again: %v", got)
	}
}

func TestStartWithoutRedis(t *testing.T) {
	store := redistest.Start(t)
	c, err := Load("../../gateway.example.json")
	if err != nil {
		t.Fatal(err)
	}
	log := slog.New(slog.DiscardHandler)
	c.Redis = store.URL
	if _, err := New(c, log); err == nil || !strings.Contains(err.Error(), "NOAUTH") {
		t.Errorf("without the password, the gateway starts with the error %v", err)
	}
	c.RedisPassword = store.Password
	if _, err := New(c, log); err != nil {
		t.Error(err)
	}
	c.Redis = "redis://127.0.0.1:1"
	if _, err := New(c, log); err != nil {
		t.Errorf("if Redis is not there, the gateway does not start: %v", err)
	}
}

// A server dies while answers run and others wait. All of them end well, and the other server never gets too much.
func TestServerDies(t *testing.T) {
	t.Parallel()
	first, second := newMachine(t), newMachine(t)
	url := open(t, func(c *Config) { c.Server.Answers = 3 }, first, second)
	fast := httptest.NewServer(fakevllm.New(recordings))
	defer fast.Close()
	want := map[string]string{}
	for _, r := range recordings {
		want[r.Name] = ask(t, fast.URL, "", "", r.Request).String()
	}
	var group sync.WaitGroup
	for i := range 24 {
		group.Go(func() {
			r := recordings[i%len(recordings)]
			team := []string{"red", "blue"}[i%2]
			if got := ask(t, url, team, fmt.Sprint(i), r.Request); got.String() != want[r.Name] || !got.done {
				t.Errorf("request %d for %q got %v, want %s", i, r.Name, got, want[r.Name])
			}
		})
	}
	wait(t, "both servers are full", func() bool { return first.running.Load() == 3 && second.running.Load() == 3 })
	time.Sleep(30 * time.Millisecond)
	before := first.begun.Load()
	first.die()
	group.Wait()
	if second.most.Load() > 3 {
		t.Errorf("the second server had %d answers at the same time", second.most.Load())
	}
	if second.resumed.Load() == 0 {
		t.Error("no answer was continued")
	}
	if first.begun.Load() != before {
		t.Error("the dead server got a request")
	}
	// It is used again when it is back.
	first.live()
	time.Sleep(100 * time.Millisecond)
	for i := range 24 {
		group.Go(func() { ask(t, url, "red", fmt.Sprint(i), recordings[0].Request) })
	}
	group.Wait()
	if first.begun.Load() == before {
		t.Error("the server got nothing after it came back")
	}
}

// The only server dies. If it comes back in time, everything goes on. If not, everybody gets to know it.
func TestOnlyServerDies(t *testing.T) {
	t.Parallel()
	for _, back := range []bool{true, false} {
		t.Run(fmt.Sprintf("comes back %v", back), func(t *testing.T) {
			m := newMachine(t)
			url := open(t, func(c *Config) { c.Server.Answers, c.Limits.Wait = 1, 0.4 }, m)
			results := make([]*result, 2)
			var group sync.WaitGroup
			group.Go(func() { results[0] = ask(t, url, "red", "", recordings[0].Request) })
			wait(t, "the first request runs", func() bool { return m.running.Load() == 1 })
			group.Go(func() { results[1] = ask(t, url, "blue", "", recordings[0].Request) })
			time.Sleep(30 * time.Millisecond)
			m.die()
			if back {
				time.Sleep(100 * time.Millisecond)
				m.live()
			}
			group.Wait()
			if back {
				for i, r := range results {
					if r.finish != "tool_calls" || r.problem != "" || !r.done {
						t.Errorf("request %d got %v", i, r)
					}
				}
				return
			}
			if r := results[0]; r.status != 200 || r.finish != "" || !strings.Contains(r.problem, "no server") || !r.done {
				t.Errorf("the running answer ended with %v", r)
			}
			if r := results[1]; r.status != http.StatusServiceUnavailable || r.header.Get("Retry-After") == "" {
				t.Errorf("the waiting request got %v", r)
			}
			ready, err := http.Get(url + "/ready")
			if err != nil {
				t.Fatal(err)
			}
			ready.Body.Close()
			if ready.StatusCode != http.StatusServiceUnavailable {
				t.Errorf("without a server, the gateway says it is ready: %d", ready.StatusCode)
			}
		})
	}
}

func TestMetrics(t *testing.T) {
	t.Parallel()
	m := newMachine(t)
	url, numbers := openWithMetrics(t, func(c *Config) {
		c.Teams[0].DailyTokens, c.Server.Answers, c.Limits.Wait, c.Limits.BatchWait = 1e6, 1, 0.3, 0.1
	}, m)
	show := func() string {
		w := httptest.NewRecorder()
		numbers.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/metrics", nil))
		return w.Body.String()
	}
	wait(t, "the server is up", func() bool { return strings.Contains(show(), `gateway_server_up{server="`+m.url()+`"} 1`) })
	ask(t, url, "red", "", recordings[0].Request)
	ask(t, url, "blue", "", []byte("{"))
	ask(t, url, "green", "", recordings[0].Request)
	var group sync.WaitGroup
	group.Go(func() { ask(t, url, "red", "", recordings[1].Request) })
	wait(t, "an answer runs", func() bool { return m.running.Load() == 1 })
	flex := bytes.Replace(recordings[0].Request, []byte("{"), []byte(`{"service_tier": "flex", `), 1)
	group.Go(func() { ask(t, url, "blue", "", flex) })
	wait(t, "a request waits", func() bool {
		return strings.Contains(show(), `gateway_waiting_requests{team="blue",batch="true"} 1`)
	})
	if text := show(); !strings.Contains(text, `gateway_running_answers{server="`+m.url()+`"} 1`) {
		t.Errorf("no running answer is shown:\n%s", text)
	}
	m.die()
	group.Wait()
	text := show()
	for _, line := range []string{
		`gateway_requests_total{team="",batch="false",result="key"} 1`,
		`gateway_requests_total{team="blue",batch="false",result="invalid"} 1`,
		`gateway_requests_total{team="blue",batch="true",result="no_server"} 1`,
		`gateway_requests_total{team="red",batch="false",result="complete"} 1`,
		`gateway_requests_total{team="red",batch="false",result="no_server"} 1`,
		`gateway_broken_answers_total{result="no_server"} 1`,
		`gateway_tokens_total{team="red",kind="written"} `,
		`gateway_first_word_seconds_count{batch="false"} `,
		`gateway_wait_seconds_count{batch="true"} 1`,
		`gateway_server_up{server="` + m.url() + `"} 0`,
		`gateway_running_answers{server="` + m.url() + `"} 0`,
		`gateway_waiting_requests{team="blue",batch="true"} 0`,
		`gateway_budget_limit{team="red"} 1e+06`,
	} {
		if !strings.Contains(text, "\n"+line) {
			t.Errorf("%s is missing", line)
		}
	}
	if strings.Contains(text, `gateway_budget_limit{team="blue"}`) || strings.Contains(text, "gateway_redis_up") {
		t.Error("there are numbers about things that do not exist")
	}
	if t.Failed() {
		t.Log(text)
	}
}

func TestSession(t *testing.T) {
	name := func(header string, body string) string {
		r := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(body))
		if header != "" {
			r.Header.Set("X-Session-ID", header)
		}
		q, err := relay.ReadRequest(httptest.NewRecorder(), r)
		if err != nil {
			t.Fatal(err)
		}
		return session(r, q)
	}
	const begin = `{"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "one"}`
	same := []string{
		name("", begin+`]}`),
		name("", begin+`, {"role": "assistant", "content": "a"}, {"role": "user", "content": "two"}]}`),
	}
	other := []string{
		same[0],
		name("", `{"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "other"}]}`),
		name("", begin+`], "tools": [{}]}`),
		name("x", begin+`]}`),
		name("", begin+`], "prompt_cache_key": "y"}`),
	}
	if same[0] != same[1] {
		t.Error("a conversation gets another name when it grows")
	}
	slices.Sort(other)
	if len(slices.Compact(other)) != 5 {
		t.Error("different conversations have the same name")
	}
	if name("x", begin+`]}`) != name("x", `{}`) || name("x", `{}`) != name("", `{"session_id": "x"}`) {
		t.Error("the name that a client gives does not decide")
	}
}

func TestBatch(t *testing.T) {
	for _, test := range []struct {
		team Team
		body string
		want bool
	}{
		{Team{}, `{}`, false},
		{Team{}, `{"service_tier": "flex"}`, true},
		{Team{}, `{"service_tier": "priority"}`, false},
		{Team{}, `{"service_tier": null}`, false},
		{Team{Batch: true}, `{}`, true},
		{Team{Batch: true}, `{"service_tier": "priority"}`, true},
	} {
		q, err := relay.ReadRequest(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/", strings.NewReader(test.body)))
		if err != nil {
			t.Fatal(err)
		}
		if got := batch(test.team, q); got != test.want {
			t.Errorf("team %+v with %s: batch is %v, want %v", test.team, test.body, got, test.want)
		}
	}
}

func TestConfig(t *testing.T) {
	c, err := Load("../../gateway.example.json")
	if err != nil {
		t.Fatal(err)
	}
	if c.Teams[1].Weight != 1 || c.Limits.Quiet.Duration() != 15*time.Second {
		t.Errorf("the usual values are missing: %+v", c)
	}
	team := `{"name": "a", "key_sha256": "` + strings.Repeat("0", 64) + `"}`
	for name, data := range map[string]string{
		"no servers":        `{"teams": [` + team + `]}`,
		"no teams":          `{"servers": ["http://a"]}`,
		"an unknown field":  `{"servers": ["http://a"], "teams": [` + team + `], "sever": {}}`,
		"no URL":            `{"servers": ["a:8000"], "teams": [` + team + `]}`,
		"a server twice":    `{"servers": ["http://a", "http://a/"], "teams": [` + team + `]}`,
		"a team twice":      `{"servers": ["http://a"], "teams": [` + team + `, ` + team + `]}`,
		"a key, not a hash": `{"servers": ["http://a"], "teams": [{"name": "a", "key_sha256": "secret"}]}`,
		"no room":           `{"servers": ["http://a"], "teams": [` + team + `], "server": {"answers": -1}}`,
		"no budgets":        `{"servers": ["http://a"], "teams": [` + team + `], "gateways": 2}`,
		"a password":        `{"servers": ["http://a"], "teams": [` + team + `], "redis": "redis://:secret@a"}`,
		"a free cache":      `{"servers": ["http://a"], "teams": [` + team + `], "count": {"cached": 0}}`,
	} {
		if _, err := parse([]byte(data)); err == nil {
			t.Errorf("the configuration is accepted with %s", name)
		}
	}
}
