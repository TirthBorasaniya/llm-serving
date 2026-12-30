// Package metrics shows numbers in the text format of Prometheus.
package metrics

import (
	"fmt"
	"io"
	"maps"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
)

// Set is a group of metrics that are shown together, in the order in which they were made. It is an HTTP handler.
type Set struct {
	mu       sync.Mutex
	families []func(*strings.Builder)
}

func (s *Set) add(name, help, kind string, write func(*strings.Builder)) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.families = append(s.families, func(b *strings.Builder) {
		fmt.Fprintf(b, "# HELP %s %s\n# TYPE %s %s\n", name, strings.NewReplacer(`\`, `\\`, "\n", `\n`).Replace(help), name, kind)
		write(b)
	})
}

func (s *Set) ServeHTTP(w http.ResponseWriter, _ *http.Request) {
	s.mu.Lock()
	families := slices.Clone(s.families)
	s.mu.Unlock()
	var b strings.Builder
	for _, write := range families {
		write(&b)
	}
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	// If the reader has left, nobody is there to be told.
	_, _ = io.WriteString(w, b.String())
}

// Counter counts what only gets more, once for every combination of labels.
type Counter struct {
	mu     sync.Mutex
	values map[string]float64
	labels []string
}

// Counter makes a Counter with these labels.
func (s *Set) Counter(name, help string, labels ...string) *Counter {
	c := &Counter{values: map[string]float64{}, labels: labels}
	s.add(name, help, "counter", func(b *strings.Builder) {
		c.mu.Lock()
		defer c.mu.Unlock()
		for _, key := range slices.Sorted(maps.Keys(c.values)) {
			line(b, name, key, c.values[key])
		}
	})
	return c
}

// Add counts something. There has to be a value for every label.
func (c *Counter) Add(value float64, labels ...string) {
	key := pairs(c.labels, labels)
	c.mu.Lock()
	defer c.mu.Unlock()
	c.values[key] += value
}

// Gauge shows what read finds at the moment. read calls show for every combination of labels.
func (s *Set) Gauge(name, help string, labels []string, read func(show func(value float64, labels ...string))) {
	s.add(name, help, "gauge", func(b *strings.Builder) {
		read(func(value float64, values ...string) { line(b, name, pairs(labels, values), value) })
	})
}

// Histogram counts how large values are, once for every combination of labels.
type Histogram struct {
	mu     sync.Mutex
	limits []float64
	values map[string]*distribution
	labels []string
}

type distribution struct {
	counts []uint64 // for every limit, and one for what is above all of them
	sum    float64
}

// Histogram makes a Histogram. limits are the upper ends of its steps, from small to large.
func (s *Set) Histogram(name, help string, limits []float64, labels ...string) *Histogram {
	h := &Histogram{limits: limits, values: map[string]*distribution{}, labels: labels}
	s.add(name, help, "histogram", func(b *strings.Builder) {
		h.mu.Lock()
		defer h.mu.Unlock()
		for _, key := range slices.Sorted(maps.Keys(h.values)) {
			d, total := h.values[key], uint64(0)
			for i, limit := range append(slices.Clone(limits), math.Inf(1)) {
				total += d.counts[i]
				step := pairs([]string{"le"}, []string{number(limit)})
				if key != "" {
					step = key + "," + step
				}
				line(b, name+"_bucket", step, float64(total))
			}
			line(b, name+"_sum", key, d.sum)
			line(b, name+"_count", key, float64(total))
		}
	})
	return h
}

// Observe counts a value.
func (h *Histogram) Observe(value float64, labels ...string) {
	key := pairs(h.labels, labels)
	h.mu.Lock()
	defer h.mu.Unlock()
	d := h.values[key]
	if d == nil {
		d = &distribution{counts: make([]uint64, len(h.limits)+1)}
		h.values[key] = d
	}
	i, _ := slices.BinarySearch(h.limits, value)
	d.counts[i]++
	d.sum += value
}

func pairs(labels, values []string) string {
	if len(labels) != len(values) {
		panic(fmt.Sprintf("metrics: %d values for the labels %q", len(values), labels))
	}
	escape := strings.NewReplacer(`\`, `\\`, "\n", `\n`, `"`, `\"`)
	parts := make([]string, len(labels))
	for i, label := range labels {
		parts[i] = label + `="` + escape.Replace(values[i]) + `"`
	}
	return strings.Join(parts, ",")
}

func line(b *strings.Builder, name, labels string, value float64) {
	b.WriteString(name)
	if labels != "" {
		b.WriteString("{" + labels + "}")
	}
	b.WriteString(" " + number(value) + "\n")
}

func number(value float64) string {
	if math.IsInf(value, 1) {
		return "+Inf"
	}
	return strconv.FormatFloat(value, 'g', -1, 64)
}
