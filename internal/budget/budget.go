// Package budget limits how much work every team can have per day.
package budget

import (
	"fmt"
	"time"
)

// Budget counts the work of the teams. A day begins at midnight UTC.
type Budget struct {
	limits map[string]float64
	counts Counts
}

// Counts keeps numbers by name. A name begins with the day that it belongs to.
type Counts interface {
	// Add changes a number and returns what it is then, as far as anybody here knows. It never fails, because a request must
	// not depend on it.
	Add(name string, change float64) float64
	// Get returns a number as it was seen last.
	Get(name string) float64
}

// New returns a Budget. Teams that are not in limits have none, but their work is counted as well.
func New(limits map[string]float64, counts Counts) *Budget {
	return &Budget{limits, counts}
}

// Exhausted means that a team has used up its budget.
type Exhausted struct {
	Limit float64
	Wait  time.Duration // until there is a new one
}

func (e *Exhausted) Error() string {
	return fmt.Sprintf("the budget of this team, %.0f tokens a day, is used up", e.Limit)
}

// Entry is the work of one answer in the count of a day.
type Entry struct {
	name string
	work float64
}

// Open counts an answer before it is known what it takes. That is allowed as long as anything is left, so the last answer
// of a day can go over the limit. An answer is never cut off for the budget.
//
// The estimate counts at once, and Close corrects it. If a gateway dies in between, the estimate stays, which is better
// than nothing: the servers have worked for it.
func (b *Budget) Open(team string, work float64) (Entry, error) {
	now := time.Now().UTC()
	e := Entry{name(now, team), work}
	before := b.counts.Add(e.name, work) - work
	if limit, found := b.limits[team]; found && before >= limit {
		b.counts.Add(e.name, -work)
		return Entry{}, &Exhausted{limit, now.Truncate(24 * time.Hour).Add(24 * time.Hour).Sub(now)}
	}
	return e, nil
}

// Close replaces the estimate for an answer by what it has really taken. It counts for the day on which it began.
func (b *Budget) Close(e Entry, work float64) {
	if work != e.work {
		b.counts.Add(e.name, work-e.work)
	}
}

// Used returns what a team has used today, and its limit, or 0 if it has none.
func (b *Budget) Used(team string) (used, limit float64) {
	return b.counts.Get(name(time.Now().UTC(), team)), b.limits[team]
}

func name(day time.Time, team string) string { return day.Format(time.DateOnly) + ":" + team }
