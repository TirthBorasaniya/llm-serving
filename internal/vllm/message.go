package vllm

import (
	"bytes"
	"errors"
)

// Delta is the part of an answer that one event adds.
type Delta struct {
	Role      string     `json:"role,omitempty"`
	Reasoning string     `json:"reasoning,omitempty"`
	Content   string     `json:"content,omitempty"`
	ToolCalls []ToolCall `json:"tool_calls,omitempty"`
}

// ToolCall is a tool call or a part of one. ID and name come once, the arguments in pieces.
type ToolCall struct {
	Index    int      `json:"index"`
	ID       string   `json:"id,omitempty"`
	Type     string   `json:"type,omitempty"`
	Function Function `json:"function"`
}

// Function is what a tool call runs.
type Function struct {
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
}

// Empty reports whether a delta adds nothing.
func (d *Delta) Empty() bool {
	return d.Role == "" && d.Reasoning == "" && d.Content == "" && len(d.ToolCalls) == 0
}

// Message is what a client has put together from deltas.
type Message struct {
	Reasoning []byte
	Content   []byte
	Calls     []Call
}

// Call is a tool call in a Message.
type Call struct {
	ID        string
	Name      string
	Arguments []byte
}

// Add appends a delta.
func (m *Message) Add(d *Delta) {
	m.Reasoning = append(m.Reasoning, d.Reasoning...)
	m.Content = append(m.Content, d.Content...)
	for _, part := range d.ToolCalls {
		for len(m.Calls) <= part.Index {
			m.Calls = append(m.Calls, Call{})
		}
		call := &m.Calls[part.Index]
		if part.ID != "" {
			call.ID = part.ID
		}
		if part.Function.Name != "" {
			call.Name = part.Function.Name
		}
		call.Arguments = append(call.Arguments, part.Function.Arguments...)
	}
}

// ErrContradiction means that two messages are not the beginning of the same answer.
var ErrContradiction = errors.New("the parsed answer contradicts what was sent")

// Beyond returns what m has and sent does not. A parser can hold something back that was sent already, such as a line
// break between two tool calls. Then m is behind there, and nothing is missing yet. The IDs of calls that were sent
// stay as they are, because a parser makes up new ones every time.
func (m *Message) Beyond(sent *Message) (rest Delta, behind bool, err error) {
	missing := func(all, have []byte) string {
		if bytes.HasPrefix(all, have) {
			return string(all[len(have):])
		}
		if bytes.HasPrefix(have, all) {
			behind = true
		} else {
			err = ErrContradiction
		}
		return ""
	}
	rest.Reasoning = missing(m.Reasoning, sent.Reasoning)
	rest.Content = missing(m.Content, sent.Content)
	behind = behind || len(m.Calls) < len(sent.Calls)
	for i, call := range m.Calls {
		part := ToolCall{Index: i}
		var have Call
		if i < len(sent.Calls) {
			have = sent.Calls[i]
		}
		if have.ID == "" {
			part.ID, part.Type = call.ID, "function"
		}
		part.Function.Name = missing([]byte(call.Name), []byte(have.Name))
		part.Function.Arguments = missing(call.Arguments, have.Arguments)
		if have.Name != "" && part.Function.Name != "" {
			// A name is sent in one piece, so a longer one is another name.
			err = ErrContradiction
		}
		if part.ID != "" || part.Function != (Function{}) {
			rest.ToolCalls = append(rest.ToolCalls, part)
		}
	}
	return rest, behind, err
}
