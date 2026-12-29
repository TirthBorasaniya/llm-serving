// Package budget limits how much work every team can have per day.
package budget

import (
	"fmt"
	"sync"
	"time"
)

// Budget counts the work of the teams. A day begins at midnight UTC. The counts are only in memory: they start again with
// the program, and several programs do not share them.
type Budget struct {
	mu     sync.Mutex
	limits map[string]float64
	day    time.Time
	used   map[string]float64 // by answers that have ended today
	open   map[string]float64 // set aside for answers that are on their way
}

// New returns a Budget. Teams that are not in limits have none.
func New(limits map[string]float64) *Budget {
	return &Budget{limits: limits, used: map[string]float64{}, open: map[string]float64{}}
}

// Exhausted means that a team has used up its budget.
type Exhausted struct {
	Limit float64
	Wait  time.Duration // until there is a new one
}

func (e *Exhausted) Error() string {
	return fmt.Sprintf("the budget of this team, %.0f tokens a day, is used up", e.Limit)
}

// Open sets work aside for an answer. It is allowed as long as anything is left, so the last answer of a day can go over
// the limit. An answer is never cut off for the budget.
func (b *Budget) Open(team string, work float64) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	now := time.Now().UTC()
	if day := now.Truncate(24 * time.Hour); !day.Equal(b.day) {
		b.day = day
		clear(b.used)
	}
	if limit, found := b.limits[team]; found && b.used[team]+b.open[team] >= limit {
		return &Exhausted{limit, b.day.Add(24 * time.Hour).Sub(now)}
	}
	b.open[team] += work
	return nil
}

// Close replaces what was set aside for an answer by what it has really taken.
func (b *Budget) Close(team string, open, work float64) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.open[team] -= open
	b.used[team] += work
}
