// Package fakevllm answers like a vLLM server whose model gives fixed answers. The answers are recordings of vLLM's
// own server. A request that does not fit a recording gets an error, so that the fake cannot hide a mistake by making
// something up.
package fakevllm

import (
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"reflect"
	"slices"

	"github.com/TirthBorasaniya/llm-serving/internal/vllm"
)

// Recording is one request, and what a server has answered.
type Recording struct {
	Name    string            `json:"name"`
	Request json.RawMessage   `json:"request"`
	Render  vllm.Generation   `json:"render"`
	Events  []json.RawMessage `json:"events"`
}

//go:embed recordings.json
var recorded []byte

// Recordings returns the recordings that belong to this package.
func Recordings() []Recording {
	var all []Recording
	if err := json.Unmarshal(recorded, &all); err != nil {
		panic(err)
	}
	return all
}

// part is what one event of a recording has added.
type part struct {
	tokens []int
	delta  vllm.Delta
	finish string
	event  json.RawMessage
}

type answer struct {
	Recording
	messages, tools any
	prompt          []int
	first           json.RawMessage
	parts           []part
	last            json.RawMessage // the number of tokens
}

// New returns a server that has these answers.
func New(recordings []Recording) http.Handler {
	f := &fake{}
	for _, r := range recordings {
		a := &answer{Recording: r}
		var err error
		a.messages, a.tools, err = question(r.Request)
		must(err)
		for _, event := range r.Events {
			var chunk vllm.Chunk
			must(json.Unmarshal(event, &chunk))
			switch {
			case chunk.PromptTokenIDs != nil:
				a.prompt, a.first = chunk.PromptTokenIDs, event
			case len(chunk.Choices) == 0:
				a.last = event
			default:
				c := chunk.Choices[0]
				a.parts = append(a.parts, part{c.TokenIDs, c.Delta, c.FinishReason, event})
			}
		}
		f.answers = append(f.answers, a)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", f.serve(f.chat))
	mux.HandleFunc("POST /v1/chat/completions/render", f.serve(f.render))
	mux.HandleFunc("POST /inference/v1/generate", f.serve(f.generate))
	mux.HandleFunc("POST /v1/chat/completions/derender", f.serve(f.derender))
	return mux
}

type fake struct{ answers []*answer }

// body has the fields of all requests.
type body struct {
	Stream         bool      `json:"stream"`
	ReturnTokenIDs bool      `json:"return_token_ids"`
	StreamOptions  *struct{} `json:"stream_options"`
	MaxTokens      *int      `json:"max_tokens"`
	TokenIDs       []int     `json:"token_ids"`
	SamplingParams struct {
		MaxTokens int `json:"max_tokens"`
	} `json:"sampling_params"`
	GenerateChunk  vllm.Chunk      `json:"generate_chunk"`
	PromptTokenIDs []int           `json:"prompt_token_ids"`
	ChatRequest    json.RawMessage `json:"chat_request"`
	raw            json.RawMessage
}

func (f *fake) serve(handle func(http.ResponseWriter, *body) error) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var b body
		err := json.NewDecoder(r.Body).Decode(&b.raw)
		if err == nil {
			err = json.Unmarshal(b.raw, &b)
		}
		if err == nil {
			err = handle(w, &b)
		}
		if err != nil {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			write(w, map[string]any{"error": map[string]any{"message": err.Error(), "type": "BadRequestError", "code": 400}})
		}
	}
}

// question returns what decides about the answer to a chat request.
func question(request json.RawMessage) (messages, tools any, err error) {
	var r struct{ Messages, Tools any }
	err = json.Unmarshal(request, &r)
	return r.Messages, r.Tools, err
}

func (f *fake) find(request json.RawMessage) (*answer, error) {
	messages, tools, err := question(request)
	if err != nil {
		return nil, err
	}
	for _, a := range f.answers {
		if reflect.DeepEqual(messages, a.messages) && reflect.DeepEqual(tools, a.tools) {
			return a, nil
		}
	}
	return nil, errors.New("no recording has these messages and tools")
}

func (f *fake) chat(w http.ResponseWriter, b *body) error {
	a, err := f.find(b.raw)
	if err != nil {
		return err
	}
	if !b.Stream {
		var m vllm.Message
		for _, p := range a.parts {
			m.Add(&p.delta)
		}
		w.Header().Set("Content-Type", "application/json")
		write(w, map[string]any{"object": "chat.completion", "choices": []any{map[string]any{
			"index": 0, "message": map[string]any{"role": "assistant", "content": string(m.Content)}, "finish_reason": a.parts[len(a.parts)-1].finish,
		}}})
		return nil
	}
	limit := len(a.parts)
	if b.MaxTokens != nil {
		limit = min(limit, *b.MaxTokens)
	}
	send := stream(w)
	send(shown(a.first, b.ReturnTokenIDs, ""))
	for i, p := range a.parts[:limit] {
		finish := ""
		if i == limit-1 && p.finish == "" {
			finish = "length"
		}
		if event := shown(p.event, b.ReturnTokenIDs, finish); event != nil {
			send(event)
		}
	}
	if b.StreamOptions != nil {
		send(a.last)
	}
	send(json.RawMessage("[DONE]"))
	return nil
}

// shown returns an event as vLLM sends it to a client that has or has not asked for tokens.
func shown(event json.RawMessage, tokens bool, finish string) json.RawMessage {
	var chunk map[string]any
	must(json.Unmarshal(event, &chunk))
	choice := chunk["choices"].([]any)[0].(map[string]any)
	if finish != "" {
		choice["finish_reason"] = finish
	}
	if !tokens {
		if len(choice["delta"].(map[string]any)) == 0 && choice["finish_reason"] == nil {
			return nil
		}
		for _, fields := range []map[string]any{chunk, choice} {
			for _, name := range []string{"prompt_token_ids", "token_ids"} {
				if _, found := fields[name]; found {
					fields[name] = nil
				}
			}
		}
	}
	data, err := json.Marshal(chunk)
	must(err)
	return data
}

func (f *fake) render(w http.ResponseWriter, b *body) error {
	a, err := f.find(b.raw)
	if err != nil {
		return err
	}
	settings := map[string]any{}
	must(json.Unmarshal(a.Render["sampling_params"], &settings))
	if b.MaxTokens != nil {
		settings["max_tokens"] = *b.MaxTokens
	}
	g := map[string]any{}
	for name, value := range a.Render {
		g[name] = value
	}
	g["sampling_params"], g["token_ids"] = settings, a.prompt
	w.Header().Set("Content-Type", "application/json")
	write(w, g)
	return nil
}

func (f *fake) generate(w http.ResponseWriter, b *body) error {
	for _, a := range f.answers {
		if len(b.TokenIDs) < len(a.prompt) || !slices.Equal(b.TokenIDs[:len(a.prompt)], a.prompt) {
			continue
		}
		done, err := a.parsed(b.TokenIDs[len(a.prompt):], false)
		if err != nil {
			return err
		}
		send := stream(w)
		rest := a.parts[done:]
		limit := min(len(rest), b.SamplingParams.MaxTokens)
		for i, p := range rest[:limit] {
			var finish any
			if p.finish == "length" || i == limit-1 && p.finish == "" {
				finish = "length"
			} else if p.finish != "" {
				finish = "stop"
			}
			send(encode(map[string]any{"request_id": "x", "choices": []any{map[string]any{
				"index": 0, "token_ids": p.tokens, "finish_reason": finish, "stop_reason": nil,
			}}}))
		}
		send(json.RawMessage("[DONE]"))
		return nil
	}
	return errors.New("no recording has this prompt")
}

// parsed returns how many events of the recording have these tokens. The last token can be missing if it has no text.
func (a *answer) parsed(tokens []int, over bool) (int, error) {
	left := tokens
	for i, p := range a.parts {
		if len(left) == 0 {
			return i, nil
		}
		want := p.tokens
		if over && p.finish != "" && len(left) == len(want)-1 {
			want = want[:len(want)-1]
		}
		if len(left) < len(want) || !slices.Equal(left[:len(want)], want) {
			return 0, fmt.Errorf("token %d of the answer is not the one in the recording", len(tokens)-len(left))
		}
		left = left[len(want):]
	}
	if len(left) > 0 {
		return 0, errors.New("the answer has more tokens than the recording")
	}
	return len(a.parts), nil
}

// derender puts the recorded events together, up to the last token of the request.
func (f *fake) derender(w http.ResponseWriter, b *body) error {
	a, err := f.find(b.ChatRequest)
	if err != nil {
		return err
	}
	if !slices.Equal(b.PromptTokenIDs, a.prompt) {
		return errors.New("the prompt is not the one in the recording")
	}
	if len(b.GenerateChunk.Choices) != 1 {
		return errors.New("there has to be one answer")
	}
	choice := b.GenerateChunk.Choices[0]
	over := choice.FinishReason != ""
	done, err := a.parsed(choice.TokenIDs, over)
	if err != nil {
		return err
	}
	var m vllm.Message
	for _, p := range a.parts[:done] {
		delta := p.delta
		if len(m.Calls) > 0 && !over {
			// vLLM keeps text that follows a call until it knows what comes next.
			delta.Content = ""
		}
		m.Add(&delta)
	}
	if last := a.parts[len(a.parts)-1].tokens; over && len(m.Calls) == 0 && len(choice.TokenIDs) > 0 && choice.TokenIDs[len(choice.TokenIDs)-1] == last[len(last)-1] {
		// Some parsers of vLLM let the token through that ends the answer.
		m.Content = append(m.Content, "<|im_end|>"...)
	}
	calls := []any{}
	for i, call := range m.Calls {
		calls = append(calls, map[string]any{
			"index": i, "id": fmt.Sprintf("made-up-%p-%d", b, i), "type": "function",
			"function": map[string]any{"name": call.Name, "arguments": string(call.Arguments)},
		})
	}
	var finish any
	if over {
		finish = choice.FinishReason
		if len(calls) > 0 {
			// vLLM says this for every reason.
			finish = "tool_calls"
		}
	}
	w.Header().Set("Content-Type", "application/json")
	write(w, map[string]any{"chunk": map[string]any{"choices": []any{map[string]any{
		"index": 0, "finish_reason": finish, "stop_reason": nil, "token_ids": choice.TokenIDs,
		"delta": map[string]any{"role": "assistant", "content": orNull(m.Content), "reasoning": orNull(m.Reasoning), "tool_calls": calls},
	}}}, "stream_state": map[string]any{}})
	return nil
}

func orNull(text []byte) any {
	if len(text) == 0 {
		return nil
	}
	return string(text)
}

func stream(w http.ResponseWriter) func(json.RawMessage) {
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	return func(event json.RawMessage) {
		// If the client has left, nobody is there to be told.
		_, _ = fmt.Fprintf(w, "data: %s\n\n", event)
		_ = http.NewResponseController(w).Flush()
	}
}

func encode(value any) json.RawMessage {
	data, err := json.Marshal(value)
	must(err)
	return data
}

func write(w http.ResponseWriter, value any) {
	_, _ = w.Write(encode(value))
}

func must(err error) {
	if err != nil {
		panic(err)
	}
}
