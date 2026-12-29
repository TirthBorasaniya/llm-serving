package relay

import (
	"errors"
	"fmt"
	"net/http"

	"github.com/TirthBorasaniya/llm-serving/internal/vllm"
)

// answer is what is known about an answer while it is on its way to the client. It has everything that another server
// needs to continue it.
type answer struct {
	request *request
	w       http.ResponseWriter
	begun   bool // the client has got something

	id      string
	created int64
	model   string

	prompt []int        // the tokens of the prompt
	tokens []int        // the tokens of the answer that have arrived
	sent   vllm.Message // what the client has made of them so far
	shown  int          // how many of the tokens the client has seen, if it wants to
	blind  bool         // text has arrived without its tokens

	finish   string // why the server has stopped, once it has
	mark     bool   // the last token only says that the answer is over
	finished int    // how many answers the client has completely
	counted  bool   // the client has the number of tokens
}

// errAborted means that a server has given up an answer, for example because it is shutting down.
var errAborted = errors.New("the server has aborted the answer")

// pass hands an event of a chat on to the client and remembers what is in it.
func (a *answer) pass(chunk *vllm.Chunk, event []byte) error {
	for _, choice := range chunk.Choices {
		if choice.FinishReason == "abort" {
			return errAborted
		}
	}
	if a.prompt == nil {
		a.id, a.created, a.model, a.prompt = chunk.ID, chunk.Created, chunk.Model, chunk.PromptTokenIDs
	}
	for _, choice := range chunk.Choices {
		a.blind = a.blind || len(choice.TokenIDs) == 0 && choice.Delta.Role == "" && !choice.Delta.Empty()
		a.tokens = append(a.tokens, choice.TokenIDs...)
		a.sent.Add(&choice.Delta)
		if choice.FinishReason != "" {
			a.finish = choice.FinishReason
			a.finished++
		}
	}
	a.shown = len(a.tokens)
	a.counted = a.counted || len(chunk.Choices) == 0
	visible, err := a.request.visible(event)
	if err != nil || visible == nil {
		return err
	}
	return a.send(visible)
}

// take remembers the tokens of an event that another server has sent. They still have to be parsed.
func (a *answer) take(chunk *vllm.Chunk) error {
	for _, choice := range chunk.Choices {
		if choice.FinishReason == "abort" {
			return errAborted
		}
		a.tokens = append(a.tokens, choice.TokenIDs...)
		if choice.FinishReason != "" {
			a.finish = choice.FinishReason
			_, word := choice.StopReason.(string)
			a.mark = a.finish == "stop" && !word && len(choice.TokenIDs) > 0
		}
	}
	return nil
}

// visibleTokens returns the tokens that have a text.
func (a *answer) visibleTokens() []int {
	if a.mark {
		return a.tokens[:len(a.tokens)-1]
	}
	return a.tokens
}

// add sends what the client lacks of a parsed answer.
func (a *answer) add(parsed *vllm.Choice) error {
	var all vllm.Message
	all.Add(&parsed.Delta)
	rest, behind, err := all.Beyond(&a.sent)
	if err == nil && behind && a.finish != "" {
		err = vllm.ErrContradiction
	}
	if err != nil {
		return err
	}
	var finish any
	if a.finish != "" {
		finish = a.finish
		if a.finish == "stop" {
			// The parser knows whether the answer has ended with a tool call. It also says so if the limit of tokens
			// was reached within a call, which then is incomplete, so any other reason is kept.
			finish = parsed.FinishReason
		}
	}
	var tokens []int
	if a.request.tokens {
		tokens = a.tokens[a.shown:]
	}
	if rest.Empty() && finish == nil && len(tokens) == 0 {
		return nil
	}
	a.sent.Add(&rest)
	a.shown = len(a.tokens)
	if finish != nil {
		a.finished++
	}
	chunk := a.chunk([]any{map[string]any{
		"index": 0, "delta": &rest, "logprobs": nil, "finish_reason": finish, "token_ids": tokens,
	}})
	if a.request.everyUsage {
		chunk["usage"] = a.usage()
	}
	return a.send(encode(chunk))
}

func (a *answer) chunk(choices []any) map[string]any {
	return map[string]any{
		"id": a.id, "object": "chat.completion.chunk", "created": a.created, "model": a.model, "choices": choices,
	}
}

func (a *answer) usage() map[string]int {
	return map[string]int{
		"prompt_tokens":     len(a.prompt),
		"completion_tokens": len(a.tokens),
		"total_tokens":      len(a.prompt) + len(a.tokens),
	}
}

// complete reports whether the client has the whole answer. Only the number of tokens can still be missing.
func (a *answer) complete() bool {
	return a.finished > 0 && a.finished >= a.request.answers
}

// close ends the stream after a complete answer.
func (a *answer) close() error {
	if a.request.usage && !a.counted {
		chunk := a.chunk([]any{})
		chunk["usage"] = a.usage()
		if err := a.send(encode(chunk)); err != nil {
			return err
		}
	}
	return a.send([]byte("[DONE]"))
}

// fail tells the client that there is no answer, or no rest of it.
func (a *answer) fail(reason error) error {
	if !a.begun {
		var refusal *vllm.Refusal
		if errors.As(reason, &refusal) {
			return reply(a.w, refusal.Status, refusal.Body)
		}
		return reply(a.w, http.StatusBadGateway, problem(http.StatusBadGateway, reason))
	}
	if err := a.send(problem(http.StatusBadGateway, reason)); err != nil {
		return err
	}
	return a.send([]byte("[DONE]"))
}

func (a *answer) send(event []byte) error {
	if !a.begun {
		a.w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		a.w.Header().Set("Cache-Control", "no-cache")
		a.begun = true
	}
	if _, err := fmt.Fprintf(a.w, "data: %s\n\n", event); err != nil {
		return err
	}
	return http.NewResponseController(a.w).Flush()
}

// problem describes an error the way vLLM does.
func problem(status int, reason error) []byte {
	return encode(map[string]any{"error": map[string]any{
		"message": reason.Error(), "type": http.StatusText(status), "param": nil, "code": status,
	}})
}

func reply(w http.ResponseWriter, status int, body []byte) error {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, err := w.Write(body)
	return err
}
