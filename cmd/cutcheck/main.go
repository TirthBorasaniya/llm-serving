// Command cutcheck checks with real vLLM servers that the relay completes broken answers.
//
// It asks for a few answers of a coding agent and gets each of them once without a break. Then it asks again, breaks the
// stream after every event, and lets the relay complete the answer on the second server. With -start, it starts both
// servers itself, and at the end it kills the first one while many answers are within a tool call.
package main

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"log/slog"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"os/signal"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/cut"
	"github.com/TirthBorasaniya/llm-serving/internal/fakevllm"
	"github.com/TirthBorasaniya/llm-serving/internal/relay"
	"github.com/TirthBorasaniya/llm-serving/internal/vllm"
)

//go:embed cases.json
var casesFile []byte

// question is a request, and the answer to it without a break.
type question struct {
	name    string
	body    []byte
	sampled []byte // the same without a temperature
	whole   *result
}

type checker struct {
	client  *vllm.Client
	servers []string
	judge   string // the server that parses the answers a second time
	relay   string
	tools   map[string]schema
	slots   chan struct{} // limits how many requests run at once
}

// count says how many answers were right in the end.
type count struct {
	Asked int `json:"asked"`
	Right int `json:"right"`
	// Same is how many have the same tokens as the answer without a break. On a GPU, a repeated request can get others.
	Same int `json:"same_tokens"`
}

func (c *count) add(right, same bool) {
	c.Asked++
	if right {
		c.Right++
	}
	if same {
		c.Same++
	}
}

func (c *count) sum(other count) {
	c.Asked += other.Asked
	c.Right += other.Right
	c.Same += other.Same
}

type answerReport struct {
	Name   string `json:"name"`
	Tokens int    `json:"tokens"`
	Events int    `json:"events"`
	Finish string `json:"finish"`
	// Unbroken answers show how often the servers repeat themselves.
	Unbroken count `json:"unbroken"`
	InText   count `json:"broken_in_text"`
	InCall   count `json:"broken_in_a_call"`
	Twice    count `json:"broken_twice"`
	// Sampled answers have the temperature that the model comes with, so every one is different.
	Sampled count `json:"broken_and_sampled"`
	// The control continues from the text, and the second server parses only what it writes itself.
	Control  count    `json:"control_in_a_call"`
	Misfits  int      `json:"calls_that_do_not_fit_their_tool"`
	Problems []string `json:"problems,omitempty"`
}

type report struct {
	Complete bool               `json:"complete"`
	Commit   string             `json:"commit"`
	Modified bool               `json:"modified"`
	Begun    time.Time          `json:"begun"`
	Seconds  float64            `json:"seconds"`
	VLLM     string             `json:"vllm"`
	Model    string             `json:"model"`
	Note     string             `json:"note,omitempty"`
	Settings map[string]any     `json:"settings"`
	Startup  []float64          `json:"seconds_to_start,omitempty"`
	Answers  []*answerReport    `json:"answers"`
	Modes    map[cut.Mode]count `json:"modes"`
	Kill     *killReport        `json:"kill,omitempty"`
	Unusable map[string]string  `json:"unusable,omitempty"`
}

type killReport struct {
	Answers int `json:"answers"`
	// The numbers are about the answers that were within a tool call when the server was killed.
	count
	LongestWait float64  `json:"longest_wait_seconds"`
	Problems    []string `json:"problems,omitempty"`
}

func main() {
	log.SetFlags(log.Ltime)
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	servers := flag.String("servers", "", "base URLs of two running servers, separated by a comma")
	command := flag.String("start", "", "start two servers with this command, to which --port is added")
	logs := flag.String("logs", ".", "folder for the logs of the servers")
	wait := flag.Duration("wait", 20*time.Minute, "how long the servers may take to start")
	model := flag.String("model", "", "name of the model")
	names := flag.String("cases", "", "names of cases, separated by commas, instead of all")
	cuts := flag.Int("cuts", 400, "break an answer at most this often, at regular distances")
	parallel := flag.Int("parallel", 32, "requests at the same time")
	quiet := flag.Duration("quiet", 5*time.Second, "how long a server may be silent within an answer")
	maxTokens := flag.Int("max-tokens", 3000, "longest answer")
	template := flag.String("template", "", "chat_template_kwargs as JSON")
	repeats := flag.Int("repeats", 8, "ask every question this often without a break")
	sampled := flag.Int("sampled", 24, "break this many answers to every question at random places, at the temperature that the model comes with")
	killed := flag.Int("kill", 0, "with -start: at the end, kill the first server during this many answers")
	note := flag.String("note", "", "text for the report, such as what the servers run on")
	record := flag.String("record", "", "write the answers to this file, for the fake server")
	out := flag.String("out", "", "write the report to this file")
	show := flag.String("show", "", "print the table of a report that exists already, and do nothing else")
	flag.Parse()
	if *show != "" {
		return showReport(*show)
	}

	rep := &report{Begun: time.Now().UTC(), Model: *model, Note: *note, Modes: map[cut.Mode]count{}, Settings: map[string]any{
		"cuts": *cuts, "parallel": *parallel, "quiet_seconds": quiet.Seconds(), "max_tokens": *maxTokens,
	}}
	rep.Commit, rep.Modified = revision()
	// The servers have to be stopped as well if somebody stops this program.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	c := &checker{client: vllm.NewClient(2*time.Minute, *quiet), slots: make(chan struct{}, *parallel)}
	var started []*server
	switch {
	case *command != "":
		limit, cancel := context.WithTimeout(ctx, *wait)
		defer cancel()
		for _, name := range []string{"server-1", "server-2"} {
			s, err := start(*command, name, *logs)
			if err != nil {
				return err
			}
			defer s.stop()
			started = append(started, s)
			c.servers = append(c.servers, s.url)
		}
		begun := time.Now()
		for _, s := range started {
			if err := s.ready(limit); err != nil {
				return err
			}
			rep.Startup = append(rep.Startup, round(time.Since(begun)))
		}
	case *servers != "":
		c.servers = strings.Split(*servers, ",")
	}
	if len(c.servers) != 2 {
		return errors.New("name two servers with -servers, or start them with -start")
	}
	c.judge = c.servers[1]
	rep.VLLM = version(c.servers[0])

	proxy := httptest.NewUnstartedServer(nil)
	proxy.Config = cut.Server(c.servers[0])
	proxy.Start()
	defer proxy.Close()
	second := httptest.NewUnstartedServer(nil)
	second.Config = cut.Server(c.servers[1])
	second.Start()
	defer second.Close()
	front := httptest.NewServer(c.front(proxy.URL, second.URL))
	defer front.Close()
	c.relay = front.URL

	questions, err := c.questions(*model, *maxTokens, *names, *template)
	if err != nil {
		return err
	}
	rep.Unusable = map[string]string{}
	usable := questions[:0]
	for i, err := range c.each(len(questions), func(i int) error {
		q := questions[i]
		whole, err := ask(ctx, c.servers[0], q.body, nil)
		if err != nil {
			return err
		}
		q.whole = whole
		return c.verify(ctx, q, whole)
	}) {
		if err != nil {
			log.Printf("%s cannot be used, because the answer without a break is wrong: %v", questions[i].name, err)
			rep.Unusable[questions[i].name] = err.Error()
			continue
		}
		usable = append(usable, questions[i])
	}
	if len(usable) == 0 {
		return errors.New("no question can be used")
	}
	if *record != "" {
		if err := c.record(ctx, *record, usable); err != nil {
			return err
		}
	}
	save := func() error {
		rep.Seconds = round(time.Since(rep.Begun))
		if *out == "" {
			return nil
		}
		data, err := json.MarshalIndent(rep, "", "  ")
		if err != nil {
			return err
		}
		return os.WriteFile(*out, append(data, '\n'), 0o644)
	}
	for _, q := range usable {
		if ctx.Err() != nil {
			break
		}
		rep.Answers = append(rep.Answers, c.breakAll(ctx, q, *cuts, *repeats, *sampled, rep.Modes))
		// What is known is kept if the job is stopped.
		if err := save(); err != nil {
			return err
		}
	}
	if *killed > 0 && len(started) > 0 && ctx.Err() == nil {
		longest := slices.MaxFunc(usable, func(a, b *question) int { return len(a.whole.tokens) - len(b.whole.tokens) })
		rep.Kill = c.killDuring(ctx, longest, *killed, started[0])
	}
	rep.Complete = ctx.Err() == nil
	if err := save(); err != nil {
		return err
	}
	if !rep.Complete {
		return errors.New("stopped before the end")
	}
	if wrong := print(rep); wrong > 0 {
		return fmt.Errorf("%d answers are wrong", wrong)
	}
	return nil
}

// showReport prints a report from a file.
func showReport(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var rep report
	if err := json.Unmarshal(data, &rep); err != nil {
		return err
	}
	if wrong := print(&rep); wrong > 0 {
		return fmt.Errorf("%d answers are wrong", wrong)
	}
	return nil
}

// front runs a relay for every request, with servers that depend on the path.
func (c *checker) front(first, second string) http.Handler {
	quiet := slog.New(slog.DiscardHandler)
	serve := func(w http.ResponseWriter, r *http.Request, servers ...string) {
		relay.New(c.client, quiet).Through(servers...).ServeHTTP(w, r)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/once/{mode}/{after}/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		after, _ := strconv.Atoi(r.PathValue("after"))
		serve(w, r, first+cut.Path(cut.Chat, cut.Mode(r.PathValue("mode")), after), c.servers[1])
	})
	mux.HandleFunc("/twice/{after}/{again}/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		after, _ := strconv.Atoi(r.PathValue("after"))
		again, _ := strconv.Atoi(r.PathValue("again"))
		serve(w, r, first+cut.Path(cut.Chat, cut.Reset, after), second+cut.Path(cut.Generate, cut.Reset, again), c.servers[0])
	})
	mux.HandleFunc("/both/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		serve(w, r, c.servers...)
	})
	return mux
}

func (c *checker) questions(model string, maxTokens int, names, template string) ([]*question, error) {
	var file struct {
		Tools []struct {
			Function struct {
				Name       string `json:"name"`
				Parameters schema `json:"parameters"`
			} `json:"function"`
		} `json:"tools"`
		Raw   json.RawMessage `json:"-"`
		Cases []struct {
			Name     string          `json:"name"`
			Messages json.RawMessage `json:"messages"`
		} `json:"cases"`
	}
	var raw struct{ Tools json.RawMessage }
	if err := errors.Join(json.Unmarshal(casesFile, &file), json.Unmarshal(casesFile, &raw)); err != nil {
		return nil, err
	}
	c.tools = map[string]schema{}
	for _, tool := range file.Tools {
		c.tools[tool.Function.Name] = tool.Function.Parameters
	}
	var questions []*question
	for _, one := range file.Cases {
		if names != "" && !slices.Contains(strings.Split(names, ","), one.Name) {
			continue
		}
		request := map[string]any{
			"model": model, "messages": one.Messages, "tools": raw.Tools, "temperature": 0, "max_tokens": maxTokens,
			"stream": true, "stream_options": map[string]any{"include_usage": true}, "return_token_ids": true,
		}
		if template != "" {
			request["chat_template_kwargs"] = json.RawMessage(template)
		}
		body, err := json.Marshal(request)
		if err != nil {
			return nil, err
		}
		delete(request, "temperature")
		sampled, err := json.Marshal(request)
		if err != nil {
			return nil, err
		}
		questions = append(questions, &question{name: one.Name, body: body, sampled: sampled})
	}
	if len(questions) == 0 {
		return nil, fmt.Errorf("there is no case with a name in %q", names)
	}
	return questions, nil
}

// each runs a function for all numbers below n, some of them at the same time, and returns what each one returned.
func (c *checker) each(n int, do func(int) error) []error {
	results := make([]error, n)
	var group sync.WaitGroup
	for i := range n {
		c.slots <- struct{}{}
		group.Go(func() {
			defer func() {
				<-c.slots
				if problem := recover(); problem != nil {
					results[i] = fmt.Errorf("%v\n%s", problem, debug.Stack())
				}
			}()
			results[i] = do(i)
		})
	}
	group.Wait()
	return results
}

// breakAll breaks an answer after every event, or after as many as allowed.
func (c *checker) breakAll(ctx context.Context, q *question, most, repeats, sampled int, modes map[cut.Mode]count) *answerReport {
	begun := time.Now()
	r := &answerReport{Name: q.name, Tokens: len(q.whole.tokens), Events: len(q.whole.events), Finish: q.whole.finish}
	last := len(q.whole.events) - 2 // before the events with the end and with the number of tokens

	// stage asks a number of times, and counts how often the answer was right.
	stage := func(n int, name func(int) string, ask func(int) (*result, error), add func(i int, right, same bool)) {
		if ctx.Err() != nil {
			return
		}
		results := make([]*result, n)
		for i, err := range c.each(n, func(i int) (err error) {
			results[i], err = ask(i)
			return err
		}) {
			if err != nil && ctx.Err() != nil {
				// This program was stopped, so the answer is not wrong.
				continue
			}
			if err != nil && name != nil && len(r.Problems) < 8 {
				r.Problems = append(r.Problems, fmt.Sprintf("%s: %v", name(i), err))
			}
			if results[i] != nil && err == nil && c.misfit(results[i]) != nil {
				r.Misfits++
			}
			add(i, err == nil, results[i] != nil && slices.Equal(results[i].tokens, q.whole.tokens))
		}
	}
	through := func(path string, body []byte) (*result, error) {
		got, err := ask(ctx, c.relay+path, body, nil)
		if err != nil {
			return got, err
		}
		return got, c.verify(ctx, q, got)
	}

	stage(repeats, func(int) string { return "without a break" }, func(int) (*result, error) {
		return through("/both", q.body)
	}, func(_ int, right, same bool) { r.Unbroken.add(right, same) })

	// After 0 events nothing has arrived. After all of them, only the end of the stream is missing.
	places := spread(0, len(q.whole.events), most)
	mode := func(i int) cut.Mode { return cut.Modes[i%len(cut.Modes)] }
	stage(len(places), func(i int) string { return fmt.Sprintf("%s after %d events", mode(i), places[i]) }, func(i int) (*result, error) {
		return through(fmt.Sprintf("/once/%s/%d", mode(i), places[i]), q.body)
	}, func(i int, right, same bool) {
		if q.whole.firstCall >= 0 && places[i] > q.whole.firstCall && places[i] <= last {
			r.InCall.add(right, same)
		} else {
			r.InText.add(right, same)
		}
		total := modes[mode(i)]
		total.add(right, same)
		modes[mode(i)] = total
	})

	twice := spread(1, last, min(most, 24))
	stage(len(twice), func(i int) string { return fmt.Sprintf("twice, first after %d events", twice[i]) }, func(i int) (*result, error) {
		return through(fmt.Sprintf("/twice/%d/%d", twice[i], (last-twice[i])/2), q.body)
	}, func(_ int, right, same bool) { r.Twice.add(right, same) })

	random := rand.New(rand.NewPCG(1, uint64(len(q.name))))
	anywhere := make([]int, sampled)
	for i := range anywhere {
		anywhere[i] = 1 + random.IntN(max(last, 1))
	}
	stage(sampled, func(i int) string { return fmt.Sprintf("sampled, %s after %d events", mode(i), anywhere[i]) }, func(i int) (*result, error) {
		return through(fmt.Sprintf("/once/%s/%d", mode(i), anywhere[i]), q.sampled)
	}, func(_ int, right, same bool) { r.Sampled.add(right, same) })

	if q.whole.firstCall >= 0 {
		control := spread(q.whole.firstCall+1, last, min(most, 48))
		stage(len(control), nil, func(i int) (*result, error) {
			return c.fromText(ctx, q, control[i])
		}, func(_ int, right, same bool) { r.Control.add(right, same) })
	}
	log.Printf("%-7s %4d tokens, right: text %d of %d, call %d of %d, twice %d of %d, sampled %d of %d, control %d of %d, %.0f s", q.name, r.Tokens,
		r.InText.Right, r.InText.Asked, r.InCall.Right, r.InCall.Asked, r.Twice.Right, r.Twice.Asked, r.Sampled.Right, r.Sampled.Asked,
		r.Control.Right, r.Control.Asked, time.Since(begun).Seconds())
	return r
}

// spread returns the numbers from first to last, or most of them at regular distances, always with both ends.
func spread(first, last, most int) []int {
	n := last - first + 1
	if n <= most {
		most = n
	}
	numbers := make([]int, 0, max(most, 0))
	for i := range most {
		numbers = append(numbers, first+i*(n-1)/max(most-1, 1))
	}
	return numbers
}

// fromText continues an answer the simple way: the raw text so far becomes the beginning of the answer.
func (c *checker) fromText(ctx context.Context, q *question, after int) (*result, error) {
	r := &result{prompt: q.whole.prompt, done: true}
	for _, event := range q.whole.events[:after] {
		var chunk vllm.Chunk
		if err := json.Unmarshal(event, &chunk); err != nil {
			return nil, err
		}
		for _, choice := range chunk.Choices {
			r.tokens = append(r.tokens, choice.TokenIDs...)
			r.message.Add(&choice.Delta)
		}
	}
	var request map[string]any
	if err := json.Unmarshal(q.body, &request); err != nil {
		return nil, err
	}
	text, err := c.detokenize(request["model"], r.tokens)
	if err != nil {
		return nil, err
	}
	request["messages"] = append(request["messages"].([]any), map[string]any{"role": "assistant", "content": text})
	request["continue_final_message"], request["add_generation_prompt"] = true, false
	body, err := json.Marshal(request)
	if err != nil {
		return nil, err
	}
	rest, err := ask(ctx, c.judge, body, nil)
	if err != nil {
		return nil, err
	}
	r.message.Reasoning = append(r.message.Reasoning, rest.message.Reasoning...)
	r.message.Content = append(r.message.Content, rest.message.Content...)
	r.message.Calls = append(r.message.Calls, rest.message.Calls...)
	r.tokens = append(r.tokens, rest.tokens...)
	r.finish = rest.finish
	r.usage = &usage{len(r.prompt), len(r.tokens), len(r.prompt) + len(r.tokens)}
	return r, c.verify(ctx, q, r)
}

func (c *checker) detokenize(model any, tokens []int) (string, error) {
	body, err := json.Marshal(map[string]any{"model": model, "tokens": tokens})
	if err != nil {
		return "", err
	}
	response, err := client.Post(c.judge+"/detokenize", "application/json", strings.NewReader(string(body)))
	if err != nil {
		return "", err
	}
	defer response.Body.Close()
	var text struct{ Prompt string }
	return text.Prompt, errors.Join(json.NewDecoder(response.Body).Decode(&text), status(response))
}

func status(response *http.Response) error {
	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("status %d", response.StatusCode)
	}
	return nil
}

// killDuring asks the same question many times at once, and kills the first server when all answers are within a call.
func (c *checker) killDuring(ctx context.Context, q *question, answers int, victim *server) *killReport {
	const before, within, over = 0, 1, 2
	k := &killReport{Answers: answers}
	var mu sync.Mutex
	states := make([]int, answers)
	killed := false
	move := func(i, state int) {
		mu.Lock()
		defer mu.Unlock()
		if killed {
			return
		}
		states[i] = state
		if killed = !slices.Contains(states, before); killed {
			log.Printf("killing %s", victim.url)
			if err := victim.kill(); err != nil {
				k.Problems = append(k.Problems, err.Error())
			}
		}
	}
	results := make([]*result, answers)
	errs := make([]error, answers)
	var group sync.WaitGroup
	for i := range answers {
		group.Go(func() {
			results[i], errs[i] = ask(ctx, c.relay+"/both", q.body, func(r *result) {
				if r.firstCall >= 0 && r.finish == "" {
					move(i, within)
				}
			})
			move(i, over)
			if errs[i] == nil {
				errs[i] = c.verify(ctx, q, results[i])
			}
		})
	}
	group.Wait()
	for i, state := range states {
		if errs[i] != nil {
			k.Problems = append(k.Problems, errs[i].Error())
		}
		if state != within {
			continue
		}
		k.add(errs[i] == nil, slices.Equal(results[i].tokens, q.whole.tokens))
		k.LongestWait = max(k.LongestWait, round(results[i].wait))
	}
	log.Printf("a server was killed during %d of %d answers, %d of them are right, longest wait %.1f s", k.Asked, answers, k.Right, k.LongestWait)
	return k
}

// record writes the answers in the form that the fake server reads.
func (c *checker) record(ctx context.Context, path string, questions []*question) error {
	var all []fakevllm.Recording
	for _, q := range questions {
		g, err := c.client.Render(ctx, c.servers[0], q.body)
		if err != nil {
			return err
		}
		all = append(all, fakevllm.Recording{Name: q.name, Request: q.body, Render: g, Events: q.whole.events})
	}
	data, err := json.Marshal(all)
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0o644)
}

// print shows the report and returns how many answers are wrong. Those of the control do not count.
func print(r *report) (wrong int) {
	var unbroken, text, call, twice, sampled, control count
	misfits := 0
	for _, a := range r.Answers {
		unbroken.sum(a.Unbroken)
		text.sum(a.InText)
		call.sum(a.InCall)
		twice.sum(a.Twice)
		sampled.sum(a.Sampled)
		control.sum(a.Control)
		misfits += a.Misfits
		for _, problem := range a.Problems {
			fmt.Printf("  %s, %s\n", a.Name, problem)
		}
	}
	fmt.Printf("\n%-34s %6s %6s %12s\n", "answers of vLLM "+r.VLLM, "asked", "right", "same tokens")
	line := func(name string, c count) {
		fmt.Printf("%-34s %6d %6d %12d\n", name, c.Asked, c.Right, c.Same)
		wrong += c.Asked - c.Right
	}
	line("without a break", unbroken)
	line("broken in text", text)
	line("broken in a tool call", call)
	line("broken twice", twice)
	line("broken, sampled", sampled)
	if r.Kill != nil {
		line("server killed", r.Kill.count)
		for _, problem := range r.Kill.Problems {
			fmt.Printf("  %s\n", problem)
		}
	}
	fmt.Printf("%-34s %6d %6d %12d\n", "control: from the text, in a call", control.Asked, control.Right, control.Same)
	if misfits > 0 {
		fmt.Printf("%d answers have a call that does not fit its tool, also in the second parser\n", misfits)
	}
	for name, reason := range r.Unusable {
		fmt.Printf("not used: %s, %s\n", name, reason)
	}
	return wrong
}

func version(server string) string {
	response, err := http.Get(server + "/version")
	if err != nil {
		return "unknown"
	}
	defer response.Body.Close()
	var v struct{ Version string }
	data, _ := io.ReadAll(response.Body)
	if json.Unmarshal(data, &v) != nil || v.Version == "" {
		return "unknown"
	}
	return v.Version
}

// revision returns the commit from which this program was built, and whether files were changed after it.
func revision() (commit string, modified bool) {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return "unknown", true
	}
	commit, modified = "unknown", true
	for _, setting := range info.Settings {
		switch setting.Key {
		case "vcs.revision":
			commit = setting.Value
		case "vcs.modified":
			modified = setting.Value == "true"
		}
	}
	return commit, modified
}

func round(d time.Duration) float64 {
	return float64(d.Round(100*time.Millisecond)) / float64(time.Second)
}
