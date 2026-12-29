package sse

import (
	"errors"
	"io"
	"slices"
	"strings"
	"testing"
)

func TestReader(t *testing.T) {
	tests := []struct {
		name   string
		stream string
		want   []string
		end    error
	}{
		{"events", "data: a\n\ndata: b\n\n", []string{"a", "b"}, io.EOF},
		{"nothing", "", nil, io.EOF},
		{"without a space", "data:a\n\n", []string{"a"}, io.EOF},
		{"only one space is not data", "data:  a\n\n", []string{" a"}, io.EOF},
		{"windows line ends", "data: a\r\n\r\n", []string{"a"}, io.EOF},
		{"several lines", "data: a\ndata: b\n\n", []string{"a\nb"}, io.EOF},
		{"empty data", "data:\n\n", []string{""}, io.EOF},
		{"comments and other fields", ": hi\n\nevent: x\nid: 1\ndata: a\n\n", []string{"a"}, io.EOF},
		{"cut in a line", "data: a\n\ndata: b", []string{"a"}, io.ErrUnexpectedEOF},
		{"cut after a line", "data: a\n\ndata: b\n", []string{"a"}, io.ErrUnexpectedEOF},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			r := NewReader(strings.NewReader(test.stream))
			var got []string
			for {
				data, err := r.Next()
				if err != nil {
					if !errors.Is(err, test.end) {
						t.Errorf("ended with %v, want %v", err, test.end)
					}
					break
				}
				got = append(got, string(data))
			}
			if !slices.Equal(got, test.want) {
				t.Errorf("got %q, want %q", got, test.want)
			}
		})
	}
}
