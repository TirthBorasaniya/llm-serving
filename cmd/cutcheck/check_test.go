package main

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/TirthBorasaniya/llm-serving/internal/vllm"
)

func TestSpread(t *testing.T) {
	tests := []struct {
		first, last, most int
		want              []int
	}{
		{0, 3, 10, []int{0, 1, 2, 3}},
		{1, 9, 3, []int{1, 5, 9}},
		{1, 100, 1, []int{1}},
		{5, 5, 3, []int{5}},
		{6, 5, 3, nil},
	}
	for _, test := range tests {
		if got := spread(test.first, test.last, test.most); !slices.Equal(got, test.want) {
			t.Errorf("spread(%d, %d, %d) = %v, want %v", test.first, test.last, test.most, got, test.want)
		}
	}
}

func TestFits(t *testing.T) {
	c := &checker{}
	if _, err := c.questions("m", 10, "", `{"enable_thinking": false}`); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name, tool, arguments string
		ok                    bool
	}{
		{"complete", "read_file", `{"path": "a", "limit": 3}`, true},
		{"nested", "search", `{"query": "a", "options": {"globs": []}, "recursive": true}`, true},
		{"no such tool", "delete", `{}`, false},
		{"something is missing", "write_file", `{"path": "a"}`, false},
		{"a number as text", "read_file", `{"path": "a", "limit": "3"}`, false},
		{"an unknown argument", "read_file", `{"path": "a", "color": "red"}`, false},
		{"not complete", "read_file", `{"path": "a`, false},
	}
	for _, test := range tests {
		err := c.fits(vllm.Call{Name: test.tool, Arguments: []byte(test.arguments)})
		if (err == nil) != test.ok {
			t.Errorf("%s: %v", test.name, err)
		}
	}
}

func TestQuestions(t *testing.T) {
	c := &checker{}
	if _, err := c.questions("m", 10, "nothing", ""); err == nil {
		t.Error("an unknown name is accepted")
	}
	questions, err := c.questions("m", 10, "read,text", "")
	if err != nil || len(questions) != 2 {
		t.Fatalf("got %d questions, %v", len(questions), err)
	}
	var request struct {
		Tools    []any `json:"tools"`
		Messages []any `json:"messages"`
	}
	if err := json.Unmarshal(questions[0].body, &request); err != nil || len(request.Tools) != 5 || len(request.Messages) != 2 {
		t.Errorf("the request has %d tools and %d messages, %v", len(request.Tools), len(request.Messages), err)
	}
}
