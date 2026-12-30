package relay

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"sync/atomic"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/vllm"
)

// answer is what is known about an answer while it is on its way to the client. It has everything that another server
// needs to continue it.
type answer struct {
	request *Request
	w       http.ResponseWriter
	begun   bool      // the client has got something
	first   time.Time // when it got the first word

	patience time.Duration // with the client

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
	whole    bool   // the client has got the answer in one piece
	counted  bool   // the client has the number of tokens

	usage   *vllm.Usage // what the server that began the answer has counted, if it came that far
	tried   bool        // a server has got the request
	refused bool        // and did not accept it
	moving  atomic.Bool // the server that has the answer now has sent something
}

// restart forgets everything but the request.
func (a *answer) restart() {
	a.id, a.created, a.model, a.prompt, a.tokens, a.sent, a.usage = "", 0, "", nil, nil, vllm.Message{}, nil
}

// stuck returns why no other server can continue the answer, or nil if one can.
func (a *answer) stuck() error {
	switch {
	case !a.begun:
		return nil
	case a.request.fixed != "":
		return fmt.Errorf("the server has died, and the answer cannot be continued, because %s", a.request.fixed)
	case a.blind || len(a.prompt) == 0:
		return errors.New("the server has died, and it did not say which tokens it has written")
	}
	return nil
}

// used returns the work that the answer has taken so far. What a second server had to read again is not in it.
func (a *answer) used() Used {
	u := Used{Prompt: len(a.prompt), Cached: -1, Written: len(a.tokens), Complete: a.complete(), First: a.first}
	if a.usage != nil {
		u.Prompt, u.Written = a.usage.PromptTokens, max(a.usage.CompletionTokens, len(a.tokens))
		if d := a.usage.Details; d != nil && d.CachedTokens != nil {
			u.Cached = *d.CachedTokens
		}
	}
	if u.Prompt == 0 && a.tried && !a.refused {
		u.Prompt = -1
	}
	return u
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
	ended, words := 0, false
	for _, choice := range chunk.Choices {
		words = words || choice.Delta.Content != "" || choice.Delta.Reasoning != "" || len(choice.Delta.ToolCalls) > 0
		a.blind = a.blind || len(choice.TokenIDs) == 0 && choice.Delta.Role == "" && !choice.Delta.Empty()
		a.tokens = append(a.tokens, choice.TokenIDs...)
		a.sent.Add(&choice.Delta)
		if choice.FinishReason != "" {
			a.finish = choice.FinishReason
			ended++
		}
	}
	a.shown = len(a.tokens)
	if chunk.Usage != nil {
		a.usage = chunk.Usage
	}
	if len(chunk.Choices) == 0 {
		if !a.request.usage {
			return nil
		}
		a.counted = true
	}
	visible, err := a.request.visible(event)
	if err != nil || visible == nil {
		return err
	}
	if err := a.send(visible); err != nil {
		return err
	}
	// Only now does the client have it.
	a.finished += ended
	if words && a.first.IsZero() {
		a.first = time.Now()
	}
	return nil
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
	chunk := a.chunk([]any{map[string]any{
		"index": 0, "delta": &rest, "logprobs": nil, "finish_reason": finish, "token_ids": tokens,
	}})
	if a.request.everyUsage {
		chunk["usage"] = a.total()
	}
	if err := a.send(encode(chunk)); err != nil {
		return err
	}
	if finish != nil {
		a.finished++
	}
	if !rest.Empty() && a.first.IsZero() {
		a.first = time.Now()
	}
	return nil
}

func (a *answer) chunk(choices []any) map[string]any {
	return map[string]any{
		"id": a.id, "object": "chat.completion.chunk", "created": a.created, "model": a.model, "choices": choices,
	}
}

func (a *answer) total() map[string]int {
	return map[string]int{
		"prompt_tokens":     len(a.prompt),
		"completion_tokens": len(a.tokens),
		"total_tokens":      len(a.prompt) + len(a.tokens),
	}
}

// complete reports whether the client has the whole answer. Only the number of tokens can still be missing.
func (a *answer) complete() bool {
	return a.whole || a.finished > 0 && a.finished >= a.request.answers
}

// close ends the stream after a complete answer.
func (a *answer) close() error {
	if a.whole {
		return nil
	}
	if a.request.usage && !a.counted {
		chunk := a.chunk([]any{})
		chunk["usage"] = a.total()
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
		var p *Problem
		if !errors.As(reason, &p) {
			p = &Problem{Status: http.StatusBadGateway, Message: reason.Error()}
		}
		return p.Write(a.w)
	}
	if err := a.send(problem(http.StatusBadGateway, reason)); err != nil {
		return err
	}
	return a.send([]byte("[DONE]"))
}

// beat shows the client that the connection is alive while nothing else comes. Clients skip comments.
func (a *answer) beat() error {
	if !a.begun {
		return nil
	}
	return a.write(": waiting\n\n")
}

func (a *answer) send(event []byte) error {
	if !a.begun {
		a.w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		a.w.Header().Set("Cache-Control", "no-cache")
		a.begun = true
	}
	return a.write("data: " + string(event) + "\n\n")
}

// write sends something to the client at once. If that fails, it is the client that has left, and not the server.
func (a *answer) write(text string) error {
	control := http.NewResponseController(a.w)
	if a.patience > 0 {
		// Where there is no such limit, there is no slow client either.
		_ = control.SetWriteDeadline(time.Now().Add(a.patience))
	}
	_, err := io.WriteString(a.w, text)
	if err == nil {
		err = control.Flush()
	}
	if err != nil {
		return final{fmt.Errorf("%w: %w", ErrLeft, err)}
	}
	return nil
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
