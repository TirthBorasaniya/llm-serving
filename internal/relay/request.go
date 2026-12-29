package relay

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
)

const maxRequest = 64 << 20

// Request is a chat request of a client.
type Request struct {
	fields   map[string]json.RawMessage
	body     []byte // as it came
	upstream []byte // the same, but the server also has to say which tokens it writes
	stream   bool
	answers  int
	// What the client wants to see besides the answer: the tokens, their number at the end, and their number so far.
	tokens, usage, everyUsage bool
	// Why an answer to this request cannot be continued by another server. Empty if it can.
	fixed string
}

// ReadRequest reads and checks the body of a request. An error is a Problem.
func ReadRequest(w http.ResponseWriter, r *http.Request) (*Request, error) {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxRequest))
	if err != nil {
		return nil, &Problem{Status: http.StatusRequestEntityTooLarge, Message: err.Error()}
	}
	q, err := newRequest(body)
	if err != nil {
		return nil, &Problem{Status: http.StatusBadRequest, Message: err.Error()}
	}
	return q, nil
}

// Field returns a field of the request as it came, or nothing.
func (q *Request) Field(name string) json.RawMessage {
	return q.fields[name]
}

func newRequest(body []byte) (*Request, error) {
	var fields map[string]json.RawMessage
	var known struct {
		Stream         bool `json:"stream"`
		ReturnTokenIDs bool `json:"return_token_ids"`
		StreamOptions  struct {
			IncludeUsage         bool `json:"include_usage"`
			ContinuousUsageStats bool `json:"continuous_usage_stats"`
		} `json:"stream_options"`
		N           *int `json:"n"`
		Logprobs    bool `json:"logprobs"`
		Stop        any  `json:"stop"`
		IncludeStop bool `json:"include_stop_str_in_output"`
		Echo        bool `json:"echo"`
		BeamSearch  bool `json:"use_beam_search"`
	}
	if err := json.Unmarshal(body, &fields); err != nil {
		return nil, fmt.Errorf("the request is not a JSON object: %w", err)
	}
	if err := json.Unmarshal(body, &known); err != nil {
		return nil, fmt.Errorf("the request is not valid: %w", err)
	}
	q := &Request{
		fields:     fields,
		body:       body,
		stream:     known.Stream,
		answers:    1,
		tokens:     known.ReturnTokenIDs,
		usage:      known.StreamOptions.IncludeUsage,
		everyUsage: known.StreamOptions.IncludeUsage && known.StreamOptions.ContinuousUsageStats,
	}
	if known.N != nil {
		q.answers = *known.N
	}
	stops, _ := known.Stop.([]any)
	word, _ := known.Stop.(string)
	switch {
	case q.answers != 1:
		q.fixed = "it asks for several answers at once"
	case known.Logprobs:
		q.fixed = "it asks for probabilities"
	case len(stops) > 0 || word != "" || known.IncludeStop:
		// The server holds back text that could become a stop word, so tokens and text do not match.
		q.fixed = "it has stop words"
	case known.Echo:
		q.fixed = "it asks to repeat the prompt"
	case known.BeamSearch:
		q.fixed = "it uses beam search"
	}
	// The number of tokens is always of interest here, even if the client does not want to know it.
	upstream := maps.Clone(fields)
	upstream["return_token_ids"] = json.RawMessage("true")
	upstream["stream_options"] = encode(map[string]bool{"include_usage": true, "continuous_usage_stats": q.everyUsage})
	q.upstream = encode(upstream)
	return q, nil
}

// visible returns an event as the client should see it. If it has not asked for tokens, they are taken out, and an
// event with nothing else in it is dropped, as vLLM does it.
func (q *Request) visible(event []byte) ([]byte, error) {
	if q.tokens {
		return event, nil
	}
	var chunk map[string]json.RawMessage
	if err := json.Unmarshal(event, &chunk); err != nil {
		return nil, err
	}
	var choices []map[string]json.RawMessage
	if err := json.Unmarshal(chunk["choices"], &choices); err != nil {
		return nil, err
	}
	null := json.RawMessage("null")
	kept := choices[:0]
	for _, choice := range choices {
		if _, found := choice["token_ids"]; found {
			choice["token_ids"] = null
		}
		if string(choice["delta"]) == "{}" && isNull(choice["finish_reason"]) && isNull(choice["logprobs"]) {
			continue
		}
		kept = append(kept, choice)
	}
	if len(kept) == 0 && len(choices) > 0 {
		return nil, nil
	}
	if _, found := chunk["prompt_token_ids"]; found {
		chunk["prompt_token_ids"] = null
	}
	chunk["choices"] = encode(kept)
	return encode(chunk), nil
}

func isNull(value json.RawMessage) bool {
	return len(value) == 0 || string(value) == "null"
}

// encode returns the JSON of a value that always has one. Unlike json.Marshal, it leaves characters such as < alone.
func encode(value any) []byte {
	var b bytes.Buffer
	encoder := json.NewEncoder(&b)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(value); err != nil {
		panic(err)
	}
	return bytes.TrimSuffix(b.Bytes(), []byte("\n"))
}
