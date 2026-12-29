// Package sse reads server-sent events, the format in which model servers stream.
package sse

import (
	"bufio"
	"bytes"
	"errors"
	"io"
)

// Reader reads one event after the other.
type Reader struct {
	r *bufio.Reader
}

// NewReader returns a Reader for a stream of events.
func NewReader(r io.Reader) *Reader {
	return &Reader{bufio.NewReaderSize(r, 32<<10)}
}

// Next returns the data of the next event. Comments and all other fields are skipped. The error is io.EOF at the end
// of the stream, and io.ErrUnexpectedEOF if the stream ends within an event. What arrived of that event is dropped.
func (r *Reader) Next() ([]byte, error) {
	var data []byte
	begun := false
	for {
		line, err := r.r.ReadBytes('\n')
		if err != nil {
			if errors.Is(err, io.EOF) && (begun || len(line) > 0) {
				err = io.ErrUnexpectedEOF
			}
			return nil, err
		}
		line = bytes.TrimRight(line, "\r\n")
		if len(line) == 0 {
			if begun {
				return data, nil
			}
			continue
		}
		value, found := bytes.CutPrefix(line, []byte("data:"))
		if !found {
			continue
		}
		value = bytes.TrimPrefix(value, []byte(" "))
		if begun {
			data = append(append(data, '\n'), value...)
		} else {
			data, begun = value, true
		}
	}
}
