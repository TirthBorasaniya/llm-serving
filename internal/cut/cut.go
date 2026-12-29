// Package cut stands in front of a model server and breaks its responses, in the ways in which a dying server does.
package cut

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/sse"
)

// Mode is a way to break a response.
type Mode string

const (
	Reset  Mode = "reset"  // the connection is reset, as if the process was killed
	Close  Mode = "close"  // the response ends properly, but too early
	Torn   Mode = "torn"   // the connection breaks within an event
	Error  Mode = "error"  // an error is the last event, as from a server whose engine has died
	Abort  Mode = "abort"  // the answer is aborted, as from a server that is shut down
	Silent Mode = "silent" // nothing arrives any more, as from a computer without power
)

// Modes has all of them.
var Modes = []Mode{Reset, Close, Torn, Error, Abort, Silent}

// The endpoints that can be broken.
const (
	Chat     = "/v1/chat/completions"
	Render   = "/v1/chat/completions/render"
	Generate = "/inference/v1/generate"
	Derender = "/v1/chat/completions/derender"
)

type key struct{}

// The default client keeps two connections to a server open, which is too few for many requests at once.
var client = &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 256, DisableCompression: true}}

// Server returns an HTTP server for Handler. The handler needs the connections, so it does not work in other servers.
func Server(target string) *http.Server {
	return &http.Server{
		Handler:     Handler(target),
		ConnContext: func(ctx context.Context, c net.Conn) context.Context { return context.WithValue(ctx, key{}, c) },
	}
}

// Path returns the path under which a Handler breaks the responses of one endpoint after a number of events.
// Requests to all other endpoints pass.
func Path(endpoint string, mode Mode, after int) string {
	return fmt.Sprintf("/cut/%s/%s/%d", strings.ReplaceAll(strings.Trim(endpoint, "/"), "/", "-"), mode, after)
}

// Handler passes requests on to the server at target. Path says how to break the response.
func Handler(target string) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/cut/{endpoint}/{mode}/{after}/{rest...}", func(w http.ResponseWriter, r *http.Request) {
		rest := "/" + r.PathValue("rest")
		after, err := strconv.Atoi(r.PathValue("after"))
		if err != nil {
			http.Error(w, err.Error(), http.StatusNotFound)
			return
		}
		request, err := http.NewRequestWithContext(r.Context(), r.Method, target+rest, r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		request.Header = r.Header.Clone()
		response, err := client.Do(request)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		defer response.Body.Close()
		w.Header().Set("Content-Type", response.Header.Get("Content-Type"))
		if Path(rest, Mode(r.PathValue("mode")), after) != strings.TrimSuffix(r.URL.Path, rest) {
			w.WriteHeader(response.StatusCode)
			_, _ = io.Copy(flushing{w}, response.Body)
			return
		}
		w.WriteHeader(response.StatusCode)
		if strings.HasPrefix(response.Header.Get("Content-Type"), "text/event-stream") {
			events := sse.NewReader(response.Body)
			for range after {
				event, err := events.Next()
				if err != nil {
					break
				}
				fmt.Fprintf(flushing{w}, "data: %s\n\n", event)
			}
		}
		end(w, r, Mode(r.PathValue("mode")))
	})
	return mux
}

func end(w http.ResponseWriter, r *http.Request, mode Mode) {
	switch mode {
	case Close:
	case Error:
		fmt.Fprint(flushing{w}, `data: {"error": {"message": "EngineCore encountered an issue.", "type": "InternalServerError", "param": null, "code": 500}}`+"\n\ndata: [DONE]\n\n")
	case Abort:
		fmt.Fprint(flushing{w}, `data: {"id": "x", "choices": [{"index": 0, "delta": {}, "finish_reason": "abort", "token_ids": []}]}`+"\n\ndata: [DONE]\n\n")
	case Silent:
		<-r.Context().Done()
	case Torn:
		fmt.Fprint(flushing{w}, `data: {"id": "x", "choices": [{"index": 0, "delta": {"content": "lost`)
		panic(http.ErrAbortHandler)
	default:
		// A reset that overtakes data can be ignored on the other side, which then waits as if nothing had happened.
		// That case is Silent, so everything has to arrive first.
		time.Sleep(5 * time.Millisecond)
		if c, ok := r.Context().Value(key{}).(*net.TCPConn); ok {
			// Without waiting for what is still on its way, the other side gets a reset.
			_ = c.SetLinger(0)
		}
		panic(http.ErrAbortHandler)
	}
}

type flushing struct{ http.ResponseWriter }

func (f flushing) Write(data []byte) (int, error) {
	n, err := f.ResponseWriter.Write(data)
	if err == nil {
		err = http.NewResponseController(f.ResponseWriter).Flush()
	}
	return n, err
}
