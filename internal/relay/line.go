package relay

import (
	"context"
	"errors"
	"net/http"
	"strconv"
	"time"
)

// Line is where an answer waits for its servers, one after the other.
type Line interface {
	// Next waits until a server can take the answer. It is called again if that server fails. The client gets to see the
	// error, with the right status if it is a Problem.
	Next(ctx context.Context) (Turn, error)
	// Leave gives the server back. failed means that it did not do its work.
	Leave(failed bool)
}

// Turn is a server that can take the answer now.
type Turn struct {
	URL string
	// Gone is closed if the server turns out to be dead. It can be nil.
	Gone <-chan struct{}
}

// Used is the work that an answer has taken.
type Used struct {
	Prompt   int  // tokens of the prompt, or -1 if a server has started to read it and did not say how many
	Cached   int  // how many of them the server still had, or -1 if it did not say
	Written  int  // tokens of the answer
	Complete bool // the client has the whole answer
	// First is when the client got the first word, or the first part of a call.
	First time.Time
}

// ErrLeft means that the client has left before it had the whole answer.
var ErrLeft = errors.New("the client has left")

// Problem is an error that belongs to an HTTP status.
type Problem struct {
	Status     int
	Message    string
	RetryAfter time.Duration
}

func (p *Problem) Error() string { return p.Message }

// Write sends the problem as the response to a request.
func (p *Problem) Write(w http.ResponseWriter) error {
	if p.RetryAfter > 0 {
		seconds := (p.RetryAfter + time.Second - 1) / time.Second
		w.Header().Set("Retry-After", strconv.Itoa(int(seconds)))
	}
	return reply(w, p.Status, problem(p.Status, p))
}

// list is a Line of servers that always have time.
type list struct{ servers []string }

func (l *list) Next(context.Context) (Turn, error) {
	if len(l.servers) == 0 {
		return Turn{}, errors.New("no server could complete the answer")
	}
	turn := Turn{URL: l.servers[0]}
	l.servers = l.servers[1:]
	return turn, nil
}

func (l *list) Leave(bool) {}
