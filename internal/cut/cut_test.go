package cut

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/sse"
)

// serve starts a server that sends five events and then waits, and one that breaks its responses.
func serve(t *testing.T) string {
	t.Helper()
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == Render {
			fmt.Fprint(w, "{}")
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		for i := range 5 {
			fmt.Fprintf(w, "data: %d\n\n", i)
		}
		_ = http.NewResponseController(w).Flush()
		<-r.Context().Done()
	}))
	t.Cleanup(target.Close)
	broken := httptest.NewUnstartedServer(nil)
	broken.Config = Server(target.URL)
	broken.Start()
	t.Cleanup(broken.Close)
	return broken.URL
}

func TestModes(t *testing.T) {
	url := serve(t)
	tests := []struct {
		mode  Mode
		extra int // events after the ones that pass
		end   error
	}{
		{Reset, 0, syscall.ECONNRESET},
		{Close, 0, io.EOF},
		{Torn, 0, io.ErrUnexpectedEOF},
		{Error, 2, io.EOF},
		{Abort, 2, io.EOF},
		{Silent, 0, nil},
	}
	for _, test := range tests {
		for after := range 4 {
			t.Run(fmt.Sprintf("%s after %d", test.mode, after), func(t *testing.T) {
				t.Parallel()
				client := &http.Client{Timeout: 300 * time.Millisecond}
				response, err := client.Get(url + Path(Chat, test.mode, after) + Chat)
				var events []string
				if err == nil {
					defer response.Body.Close()
					for r := sse.NewReader(response.Body); err == nil; {
						var event []byte
						if event, err = r.Next(); err == nil {
							events = append(events, string(event))
						}
					}
				}
				if len(events) != after+test.extra {
					t.Errorf("got the events %q", events)
				}
				late := errors.Is(err, http.ErrHandlerTimeout) || strings.Contains(err.Error(), "Timeout") || strings.Contains(err.Error(), "deadline")
				if test.end == nil && !late || test.end != nil && !errors.Is(err, test.end) {
					t.Errorf("ended with %v, want %v", err, test.end)
				}
			})
		}
	}
}

func TestOtherEndpointsPass(t *testing.T) {
	url := serve(t)
	response, err := http.Get(url + Path(Chat, Reset, 0) + Render)
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	if data, err := io.ReadAll(response.Body); err != nil || string(data) != "{}" {
		t.Errorf("got %q, %v", data, err)
	}
}
