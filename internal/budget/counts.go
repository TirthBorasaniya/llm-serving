package budget

import (
	"context"
	"log/slog"
	"strconv"
	"sync"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/redis"
)

const (
	prefix = "llm-serving:budget:"
	// Long enough for the answers that begin before midnight, and for a look at yesterday.
	life = 48 * time.Hour
	// How long Redis is left alone after it did not answer. Otherwise every request would have to wait for it.
	pause = time.Second
)

// memory keeps the numbers of one gateway, as long as it runs.
type memory struct {
	mu     sync.Mutex
	counts map[string]float64
}

// Memory returns Counts that are lost when the gateway ends, and that no other gateway knows.
func Memory() Counts { return &memory{counts: map[string]float64{}} }

func (m *memory) Add(name string, change float64) float64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, found := m.counts[name]; !found {
		for other := range m.counts {
			if old(other) {
				delete(m.counts, other)
			}
		}
	}
	m.counts[name] += change
	return m.counts[name]
}

func (m *memory) Get(name string) float64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.counts[name]
}

// old reports whether a name belongs to a day before yesterday. Dates in names have the same order as days.
func old(name string) bool {
	return name < time.Now().UTC().Add(-life).Format(time.DateOnly)
}

// Shared keeps the numbers in Redis, where all gateways add to them.
type Shared struct {
	redis *redis.Client
	log   *slog.Logger

	mu     sync.Mutex
	counts map[string]*count
	down   bool
	retry  time.Time // Redis is left alone until then
}

type count struct {
	known  float64 // what Redis said last
	moving float64 // on the way to Redis
	owed   float64 // what Redis does not know yet, because it was down
}

func (c *count) sum() float64 { return c.known + c.moving + c.owed }

// InRedis returns Counts in Redis. While it is down, a gateway goes on with the numbers that it has, and adds what it has
// counted itself as soon as Redis is back. Run has to run for that.
func InRedis(client *redis.Client, log *slog.Logger) *Shared {
	return &Shared{redis: client, log: log, counts: map[string]*count{}}
}

// Add changes a number in Redis.
func (s *Shared) Add(name string, change float64) float64 {
	s.mu.Lock()
	c := s.counts[name]
	if c == nil {
		c = &count{}
		s.counts[name] = c
	}
	change += c.owed
	c.owed = 0
	c.moving += change
	ask := !time.Now().Before(s.retry)
	s.mu.Unlock()

	var total float64
	var err error
	if ask {
		total, err = s.send(name, change)
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	c.moving -= change
	switch {
	case ask && err == nil:
		if s.down {
			s.down = false
			s.log.Info("Redis is back, and gets what was counted without it")
		}
		c.known = total
		return total
	case ask:
		s.retry = time.Now().Add(pause)
		if !s.down {
			s.down = true
			s.log.Warn("Redis does not answer, so this gateway counts the budgets alone", "error", err)
		}
	}
	// If the answer of Redis was lost and not the question, this is counted twice. That is one answer in a rare case.
	c.owed += change
	return c.sum()
}

func (s *Shared) send(name string, change float64) (float64, error) {
	replies, err := s.redis.Do(
		[]string{"INCRBYFLOAT", prefix + name, strconv.FormatFloat(change, 'f', -1, 64)},
		[]string{"EXPIRE", prefix + name, strconv.Itoa(int(life.Seconds()))},
	)
	if err != nil {
		return 0, err
	}
	text, _ := replies[0].(string)
	return strconv.ParseFloat(text, 64)
}

// Get returns a number as this gateway knows it.
func (s *Shared) Get(name string) float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	if c := s.counts[name]; c != nil {
		return c.sum()
	}
	return 0
}

// Up reports whether Redis has answered the last time.
func (s *Shared) Up() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return !s.down
}

// Run brings to Redis what it has missed, until the context ends.
func (s *Shared) Run(ctx context.Context) {
	ticker := time.NewTicker(pause)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			s.Settle()
		}
	}
}

// Settle brings to Redis what it has missed, if it answers.
func (s *Shared) Settle() {
	s.mu.Lock()
	var names []string
	for name, c := range s.counts {
		switch {
		case c.owed != 0:
			names = append(names, name)
		case c.moving == 0 && old(name):
			delete(s.counts, name)
		}
	}
	s.mu.Unlock()
	for _, name := range names {
		s.Add(name, 0)
	}
}
