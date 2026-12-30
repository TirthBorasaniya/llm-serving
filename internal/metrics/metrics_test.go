package metrics

import (
	"net/http/httptest"
	"strings"
	"testing"
)

func TestFormat(t *testing.T) {
	s := &Set{}
	c := s.Counter("requests_total", "Requests,\nby result.", "team", "result")
	s.Gauge("up", "Works.", []string{"server"}, func(show func(float64, ...string)) {
		show(1, "b")
		show(0, "a")
	})
	h := s.Histogram("wait_seconds", "Waiting.", []float64{0.5, 1, 10}, "batch")
	plain := s.Histogram("size", "Without labels.", []float64{1})
	c.Add(1, "x", "ok")
	c.Add(2.5, "x", "ok")
	c.Add(1, "a \"b\"\\\n", "ok")
	for _, value := range []float64{0.1, 0.5, 0.7, 11} {
		h.Observe(value, "false")
	}
	plain.Observe(2)
	want := strings.TrimPrefix(`
# HELP requests_total Requests,\nby result.
# TYPE requests_total counter
requests_total{team="a \"b\"\\\n",result="ok"} 1
requests_total{team="x",result="ok"} 3.5
# HELP up Works.
# TYPE up gauge
up{server="b"} 1
up{server="a"} 0
# HELP wait_seconds Waiting.
# TYPE wait_seconds histogram
wait_seconds_bucket{batch="false",le="0.5"} 2
wait_seconds_bucket{batch="false",le="1"} 3
wait_seconds_bucket{batch="false",le="10"} 3
wait_seconds_bucket{batch="false",le="+Inf"} 4
wait_seconds_sum{batch="false"} 12.3
wait_seconds_count{batch="false"} 4
# HELP size Without labels.
# TYPE size histogram
size_bucket{le="1"} 0
size_bucket{le="+Inf"} 1
size_sum 2
size_count 1
`, "\n")
	w := httptest.NewRecorder()
	s.ServeHTTP(w, nil)
	if got := w.Body.String(); got != want {
		t.Errorf("got\n%s\nwant\n%s", got, want)
	}
}
