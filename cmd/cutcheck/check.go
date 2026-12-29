package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"reflect"
	"slices"
	"strings"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/sse"
	"github.com/TirthBorasaniya/llm-serving/internal/vllm"
)

// client keeps enough connections open for many requests at once.
var client = &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 256, DisableCompression: true}}

// result is what a client got for a request.
type result struct {
	message   vllm.Message
	prompt    []int
	tokens    []int
	finish    string
	usage     *usage
	events    []json.RawMessage
	firstCall int // number of the event with which the first tool call begins, or -1
	done      bool
	wait      time.Duration // the longest one between two events
}

type usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

// ask sends a chat request and reads the answer to its end. seen is called after every event, if there is one.
func ask(ctx context.Context, url string, body []byte, seen func(*result)) (*result, error) {
	// Nobody watches a job on a cluster, so it must not hang.
	ctx, cancel := context.WithTimeout(ctx, 10*time.Minute)
	defer cancel()
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, url+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	request.Header.Set("Content-Type", "application/json")
	response, err := client.Do(request)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		reason, _ := io.ReadAll(response.Body)
		return nil, fmt.Errorf("status %d: %.300s", response.StatusCode, reason)
	}
	r := &result{firstCall: -1}
	quiet := -1 // the first of the events without text before the first call
	reader := sse.NewReader(response.Body)
	for last := time.Now(); ; last = time.Now() {
		event, err := reader.Next()
		if err != nil {
			return r, fmt.Errorf("the stream broke after %d events: %w", len(r.events), err)
		}
		if len(r.events) > 0 {
			r.wait = max(r.wait, time.Since(last))
		}
		if string(event) == "[DONE]" {
			r.done = true
			return r, nil
		}
		var chunk struct {
			vllm.Chunk
			Usage *usage `json:"usage"`
		}
		if err := json.Unmarshal(event, &chunk); err != nil {
			return r, err
		}
		if len(chunk.Error) > 0 && string(chunk.Error) != "null" {
			return r, fmt.Errorf("the stream ended with an error: %s", chunk.Error)
		}
		if chunk.PromptTokenIDs != nil {
			r.prompt = chunk.PromptTokenIDs
		}
		if chunk.Usage != nil {
			r.usage = chunk.Usage
		}
		for _, choice := range chunk.Choices {
			if r.finish != "" {
				return r, errors.New("there is more after the end of the answer")
			}
			r.tokens = append(r.tokens, choice.TokenIDs...)
			r.message.Add(&choice.Delta)
			r.finish = choice.FinishReason
			switch {
			case choice.Delta.Content != "" || choice.Delta.Reasoning != "" || choice.Delta.Role != "":
				quiet = -1
			case quiet < 0:
				quiet = len(r.events)
			}
			if len(choice.Delta.ToolCalls) > 0 && r.firstCall < 0 {
				r.firstCall = quiet
				if r.firstCall < 0 {
					r.firstCall = len(r.events)
				}
			}
		}
		r.events = append(r.events, event)
		if seen != nil {
			seen(r)
		}
	}
}

// verify returns what is wrong with an answer. If it has the same tokens as the one without a break, everything else has
// to be the same as well.
func (c *checker) verify(ctx context.Context, q *question, r *result) error {
	whole := q.whole
	switch {
	case !r.done || r.finish == "":
		return errors.New("the answer has no end")
	case !slices.Equal(r.prompt, q.whole.prompt):
		return errors.New("the client got another prompt")
	case r.usage == nil:
		return errors.New("the number of tokens is missing")
	case r.usage.CompletionTokens != len(r.tokens) || r.usage.PromptTokens != len(r.prompt) || r.usage.TotalTokens != len(r.prompt)+len(r.tokens):
		return fmt.Errorf("there are %d and %d tokens, and usage says %+v", len(r.prompt), len(r.tokens), *r.usage)
	}
	if slices.Equal(r.tokens, whole.tokens) {
		if err := same(&r.message, &whole.message); err != nil {
			return err
		}
		if r.finish != whole.finish {
			return fmt.Errorf("the answer ended with %s, not with %s", r.finish, whole.finish)
		}
	}
	ids := map[string]bool{}
	for i, call := range r.message.Calls {
		if call.ID == "" || ids[call.ID] {
			return fmt.Errorf("call %d has no ID of its own", i)
		}
		ids[call.ID] = true
	}
	if (r.finish == "tool_calls") != (len(ids) > 0) && r.finish != "length" {
		return fmt.Errorf("the answer has %d calls and ends with %s", len(ids), r.finish)
	}
	if r.finish == "length" {
		return nil
	}
	// vLLM has a second parser for answers that do not stream. It has to find the same in the same tokens.
	return c.compare(ctx, q, r)
}

func same(got, want *vllm.Message) error {
	if string(got.Content) != string(want.Content) || string(got.Reasoning) != string(want.Reasoning) {
		return fmt.Errorf("the text is %.200q, not %.200q", got.Content, want.Content)
	}
	if len(got.Calls) != len(want.Calls) {
		return fmt.Errorf("there are %d calls, not %d", len(got.Calls), len(want.Calls))
	}
	for i := range got.Calls {
		if got.Calls[i].Name != want.Calls[i].Name || string(got.Calls[i].Arguments) != string(want.Calls[i].Arguments) {
			return fmt.Errorf("call %d is %s %.300s, not %s %.300s", i, got.Calls[i].Name, got.Calls[i].Arguments, want.Calls[i].Name, want.Calls[i].Arguments)
		}
	}
	return nil
}

func (c *checker) compare(ctx context.Context, q *question, r *result) error {
	// The last token only says that the answer is over.
	tokens := r.tokens[:len(r.tokens)-1]
	body, err := json.Marshal(map[string]any{
		"generate_response": map[string]any{"choices": []any{map[string]any{"index": 0, "token_ids": tokens, "finish_reason": "stop"}}},
		"prompt_token_ids":  r.prompt,
		"chat_request":      json.RawMessage(q.body),
	})
	if err != nil {
		return err
	}
	response, err := client.Post(c.judge+"/v1/chat/completions/derender", "application/json", bytes.NewReader(body))
	if err != nil {
		return err
	}
	defer response.Body.Close()
	var parsed struct {
		Choices []struct {
			Message struct {
				Content   string          `json:"content"`
				ToolCalls []vllm.ToolCall `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	data, err := io.ReadAll(response.Body)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, &parsed); err != nil || len(parsed.Choices) != 1 {
		return fmt.Errorf("the second parser failed with status %d: %.300s", response.StatusCode, data)
	}
	want := parsed.Choices[0].Message
	if got := string(r.message.Content); strings.TrimSpace(got) != strings.TrimSpace(want.Content) {
		return fmt.Errorf("the text is %.200q, and the second parser says %.200q", got, want.Content)
	}
	if len(want.ToolCalls) != len(r.message.Calls) {
		return fmt.Errorf("there are %d calls, and the second parser says %d", len(r.message.Calls), len(want.ToolCalls))
	}
	for i, call := range r.message.Calls {
		var got, wanted any
		if err := json.Unmarshal(call.Arguments, &got); err != nil {
			return fmt.Errorf("the arguments of call %d are not JSON: %.300s", i, call.Arguments)
		}
		if err := json.Unmarshal([]byte(want.ToolCalls[i].Function.Arguments), &wanted); err != nil {
			return err
		}
		if call.Name != want.ToolCalls[i].Function.Name || !reflect.DeepEqual(got, wanted) {
			return fmt.Errorf("call %d is %s %.300s, and the second parser says %+v", i, call.Name, call.Arguments, want.ToolCalls[i].Function)
		}
	}
	return nil
}

// misfit returns what is wrong with the calls of an answer that is otherwise right. This is the fault of the model.
func (c *checker) misfit(r *result) error {
	if r.finish != "tool_calls" {
		return nil
	}
	for i, call := range r.message.Calls {
		if err := c.fits(call); err != nil {
			return fmt.Errorf("call %d: %w", i, err)
		}
	}
	return nil
}

type schema struct {
	Type       string            `json:"type"`
	Properties map[string]schema `json:"properties"`
	Required   []string          `json:"required"`
}

// fits checks that a call has a tool, everything that this tool requires, and values of the right types.
func (c *checker) fits(call vllm.Call) error {
	parameters, found := c.tools[call.Name]
	if !found {
		return fmt.Errorf("there is no tool %q", call.Name)
	}
	var arguments map[string]any
	if err := json.Unmarshal(call.Arguments, &arguments); err != nil {
		return fmt.Errorf("the arguments are not a JSON object: %.300s", call.Arguments)
	}
	for _, name := range parameters.Required {
		if _, found := arguments[name]; !found {
			return fmt.Errorf("%s is missing in %.300s", name, call.Arguments)
		}
	}
	for name, value := range arguments {
		var ok bool
		switch parameters.Properties[name].Type {
		case "string":
			_, ok = value.(string)
		case "integer", "number":
			_, ok = value.(float64)
		case "boolean":
			_, ok = value.(bool)
		case "object":
			_, ok = value.(map[string]any)
		}
		if !ok {
			return fmt.Errorf("%s has the wrong type in %.300s", name, call.Arguments)
		}
	}
	return nil
}
