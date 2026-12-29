package vllm

import (
	"errors"
	"reflect"
	"testing"
)

func message(content string, calls ...Call) *Message {
	return &Message{Content: []byte(content), Calls: calls}
}

func TestBeyond(t *testing.T) {
	read := func(id, arguments string) Call { return Call{ID: id, Name: "read", Arguments: []byte(arguments)} }
	tests := []struct {
		name      string
		all, sent *Message
		want      Delta
		behind    bool
		err       error
	}{
		{"nothing new", message("a"), message("a"), Delta{}, false, nil},
		{"more text", message("ab"), message("a"), Delta{Content: "b"}, false, nil},
		{"a new call", message("a", read("x", "{}")), message("a"), Delta{ToolCalls: []ToolCall{
			{Index: 0, ID: "x", Type: "function", Function: Function{"read", "{}"}},
		}}, false, nil},
		{"a call goes on and keeps its ID", message("", read("new", `{"p":1}`)), message("", read("old", `{"p"`)), Delta{
			ToolCalls: []ToolCall{{Index: 0, Function: Function{Arguments: ":1}"}}},
		}, false, nil},
		{"the parser holds text back", message("a", read("x", "{}")), message("a\n", read("x", "")), Delta{
			ToolCalls: []ToolCall{{Index: 0, Function: Function{Arguments: "{}"}}},
		}, true, nil},
		{"a call is missing", message("a"), message("a", read("x", "{}")), Delta{}, true, nil},
		{"other text", message("b"), message("a"), Delta{}, false, ErrContradiction},
		{"other arguments", message("", read("x", "[]")), message("", read("x", "{")), Delta{}, false, ErrContradiction},
		{"another name", message("", Call{ID: "x", Name: "reader"}), message("", read("x", "")), Delta{}, false, ErrContradiction},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			rest, behind, err := test.all.Beyond(test.sent)
			if !errors.Is(err, test.err) {
				t.Fatalf("error %v, want %v", err, test.err)
			}
			if err != nil {
				return
			}
			if behind != test.behind || !reflect.DeepEqual(rest, test.want) {
				t.Errorf("got %+v, behind %v, want %+v, behind %v", rest, behind, test.want, test.behind)
			}
		})
	}
}

func TestAddPutsPiecesTogether(t *testing.T) {
	var m Message
	m.Add(&Delta{Role: "assistant"})
	m.Add(&Delta{Content: "a"})
	m.Add(&Delta{Content: "b", ToolCalls: []ToolCall{{Index: 1, ID: "x", Function: Function{Name: "read"}}}})
	m.Add(&Delta{ToolCalls: []ToolCall{{Index: 1, Function: Function{Arguments: "{"}}}})
	m.Add(&Delta{ToolCalls: []ToolCall{{Index: 1, Function: Function{Arguments: "}"}}}})
	want := message("ab", Call{}, Call{"x", "read", []byte("{}")})
	if !reflect.DeepEqual(&m, want) {
		t.Errorf("got %+v, want %+v", m, want)
	}
}
