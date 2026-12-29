// Package vllm talks to vLLM's HTTP server.
package vllm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/sse"
)

// Client calls vLLM servers. Render, Generate, and Derender need servers that run with --enable-scale-out.
type Client struct {
	http *http.Client
	// How long a server may take to begin, and how long it may be silent after that.
	start, quiet time.Duration
}

// NewClient returns a Client that gives a server up if it takes longer than start to begin an answer, or if it is
// silent for longer than quiet in the middle of one.
func NewClient(start, quiet time.Duration) *Client {
	return &Client{
		http: &http.Client{Transport: &http.Transport{
			DialContext:         (&net.Dialer{Timeout: 2 * time.Second, KeepAlive: 15 * time.Second}).DialContext,
			MaxIdleConnsPerHost: 256,
			IdleConnTimeout:     30 * time.Second,
			DisableCompression:  true,
		}},
		start: start,
		quiet: quiet,
	}
}

// ErrSilent means that a server has not sent anything for too long.
var ErrSilent = errors.New("the server is silent")

// Refusal is an error that a server has reported itself, either as the status of the response or within a stream.
type Refusal struct {
	Status int
	Body   []byte
}

func (r *Refusal) Error() string {
	return fmt.Sprintf("the server answered with status %d: %.300s", r.Status, r.Body)
}

// Chunk is one event of a stream, either of a chat or of tokens.
type Chunk struct {
	ID             string          `json:"id"`
	Created        int64           `json:"created"`
	Model          string          `json:"model"`
	Choices        []Choice        `json:"choices"`
	PromptTokenIDs []int           `json:"prompt_token_ids"`
	Usage          *Usage          `json:"usage"`
	Error          json.RawMessage `json:"error"`
}

// Usage is how many tokens an answer has taken.
type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	// Details is only there if the server runs with --enable-prompt-tokens-details.
	Details *struct {
		CachedTokens *int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}

// Choice is one of the answers in a Chunk.
type Choice struct {
	Index        int    `json:"index"`
	Delta        Delta  `json:"delta"`
	TokenIDs     []int  `json:"token_ids"`
	FinishReason string `json:"finish_reason"`
	StopReason   any    `json:"stop_reason"`
}

// Events is a stream of chunks.
type Events struct {
	body   io.Closer
	reader *sse.Reader
	ctx    context.Context
	cancel context.CancelCauseFunc
	watch  *time.Timer
	limit  time.Duration
	quiet  time.Duration
}

// Chat begins to stream the answer to a chat request.
func (c *Client) Chat(ctx context.Context, server string, request []byte) (*Events, error) {
	return c.stream(ctx, server+"/v1/chat/completions", request)
}

// Generate streams the tokens that follow the ones in g.
func (c *Client) Generate(ctx context.Context, server string, g Generation) (*Events, error) {
	request, err := json.Marshal(g)
	if err != nil {
		return nil, err
	}
	return c.stream(ctx, server+"/inference/v1/generate", request)
}

func (c *Client) stream(ctx context.Context, url string, request []byte) (*Events, error) {
	ctx, cancel := context.WithCancelCause(ctx)
	watch := time.AfterFunc(c.start, func() { cancel(ErrSilent) })
	response, err := c.post(ctx, url, request)
	watch.Stop()
	if err != nil {
		if errors.Is(context.Cause(ctx), ErrSilent) {
			err = ErrSilent
		}
		cancel(nil)
		return nil, err
	}
	return &Events{response.Body, sse.NewReader(response.Body), ctx, cancel, watch, c.start, c.quiet}, nil
}

// Next returns the next chunk, and the data that it was made from. The error is io.EOF only if the server has said that
// the stream is complete.
func (e *Events) Next() (*Chunk, []byte, error) {
	// Only waiting counts as silence, and not the time that a slow client takes to read.
	e.watch.Reset(e.limit)
	data, err := e.reader.Next()
	e.watch.Stop()
	e.limit = e.quiet
	if err != nil {
		if errors.Is(context.Cause(e.ctx), ErrSilent) {
			err = ErrSilent
		} else if errors.Is(err, io.EOF) {
			err = io.ErrUnexpectedEOF
		}
		return nil, nil, err
	}
	if string(data) == "[DONE]" {
		return nil, nil, io.EOF
	}
	var chunk Chunk
	if err := json.Unmarshal(data, &chunk); err != nil {
		return nil, nil, fmt.Errorf("the server sent an event that is not a chunk: %w", err)
	}
	if len(chunk.Error) > 0 && string(chunk.Error) != "null" {
		problem := struct{ Code int }{http.StatusInternalServerError}
		// A server that has no number for its problem still has one.
		_ = json.Unmarshal(chunk.Error, &problem)
		return nil, nil, &Refusal{problem.Code, data}
	}
	return &chunk, data, nil
}

// Close ends the stream, and with it the work of the server.
func (e *Events) Close() {
	e.cancel(nil)
	e.body.Close()
}

// Whole returns the complete answer to a request that does not stream.
func (c *Client) Whole(ctx context.Context, server string, request []byte) ([]byte, error) {
	response, err := c.post(ctx, server+"/v1/chat/completions", request)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	return io.ReadAll(response.Body)
}

// Generation is a request for the tokens that follow a list of tokens.
type Generation map[string]json.RawMessage

// Render returns the generation that a server would run for a chat request, with all of its settings.
func (c *Client) Render(ctx context.Context, server string, request []byte) (Generation, error) {
	var g Generation
	err := c.call(ctx, server+"/v1/chat/completions/render", request, &g)
	return g, err
}

// ErrFixedFormat means that the format of an answer is enforced. vLLM starts to enforce it with the first token of a
// request, so it cannot be continued.
var ErrFixedFormat = errors.New("an answer with an enforced format cannot be continued")

// Continue makes a generation go on after the tokens of an answer that has already begun.
func (g Generation) Continue(prompt, answer []int) error {
	settings := map[string]json.RawMessage{}
	if err := json.Unmarshal(g["sampling_params"], &settings); err != nil {
		return fmt.Errorf("the server returned no sampling_params: %w", err)
	}
	if format := settings["structured_outputs"]; len(answer) > 0 && len(format) > 0 && string(format) != "null" {
		return ErrFixedFormat
	}
	for _, name := range []string{"max_tokens", "min_tokens"} {
		var limit int
		if raw := settings[name]; len(raw) == 0 || string(raw) == "null" {
			continue
		} else if err := json.Unmarshal(raw, &limit); err != nil {
			return fmt.Errorf("the server returned %s = %s", name, raw)
		}
		settings[name] = marshal(max(limit-len(answer), 0))
	}
	g["sampling_params"] = marshal(settings)
	g["token_ids"] = marshal(append(append([]int{}, prompt...), answer...))
	g["stream"] = marshal(true)
	delete(g, "stream_options")
	return nil
}

// Derender lets a server parse the first tokens of an answer in one piece. The result is what the server would have
// streamed for them until now. finish is empty if there are more tokens to come.
func (c *Client) Derender(ctx context.Context, server string, request []byte, prompt, answer []int, finish string) (*Choice, error) {
	choice := map[string]any{"index": 0, "token_ids": answer, "finish_reason": nil}
	if finish != "" {
		choice["finish_reason"] = finish
	}
	body := marshal(map[string]any{
		"stream":           true,
		"generate_chunk":   map[string]any{"choices": []any{choice}},
		"prompt_token_ids": prompt,
		"chat_request":     json.RawMessage(request),
	})
	var result struct{ Chunk Chunk }
	if err := c.call(ctx, server+"/v1/chat/completions/derender", body, &result); err != nil {
		return nil, err
	}
	if len(result.Chunk.Choices) != 1 {
		return nil, fmt.Errorf("the server parsed %d answers, not one", len(result.Chunk.Choices))
	}
	return &result.Chunk.Choices[0], nil
}

func (c *Client) call(ctx context.Context, url string, request []byte, result any) error {
	ctx, cancel := context.WithTimeoutCause(ctx, c.start, ErrSilent)
	defer cancel()
	response, err := c.post(ctx, url, request)
	if err == nil {
		defer response.Body.Close()
		err = json.NewDecoder(response.Body).Decode(result)
	}
	if err != nil && errors.Is(context.Cause(ctx), ErrSilent) {
		err = ErrSilent
	}
	return err
}

func (c *Client) post(ctx context.Context, url string, body []byte) (*http.Response, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	request.Header.Set("Content-Type", "application/json")
	response, err := c.http.Do(request)
	if err != nil {
		return nil, err
	}
	if response.StatusCode != http.StatusOK {
		defer response.Body.Close()
		// The status is known, so what is missing of the explanation does not matter.
		reason, _ := io.ReadAll(io.LimitReader(response.Body, 1<<20))
		return nil, &Refusal{response.StatusCode, reason}
	}
	return response, nil
}

// marshal encodes values that always have an encoding.
func marshal(value any) json.RawMessage {
	data, err := json.Marshal(value)
	if err != nil {
		panic(err)
	}
	return data
}
