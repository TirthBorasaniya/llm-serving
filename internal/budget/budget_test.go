package budget

import (
	"errors"
	"fmt"
	"log/slog"
	"math"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/redis"
	"github.com/TirthBorasaniya/llm-serving/internal/redis/redistest"
)

func TestBudget(t *testing.T) {
	// The clock of the test starts at midnight UTC.
	synctest.Test(t, func(t *testing.T) {
		b := New(map[string]float64{"x": 100}, Memory())
		open := func(team string, work float64) (Entry, bool) {
			e, err := b.Open(team, work)
			var exhausted *Exhausted
			if err != nil && (!errors.As(err, &exhausted) || exhausted.Wait > 24*time.Hour || exhausted.Wait <= 0) {
				t.Errorf("got the error %#v", err)
			}
			return e, err == nil
		}
		first, ok := open("x", 60)
		second, also := open("x", 60)
		if !ok || !also {
			t.Error("a request is refused although something is left")
		}
		if _, ok := open("x", 1); ok {
			t.Error("an estimate does not count")
		}
		b.Close(first, 10)
		third, ok := open("x", 20)
		if !ok {
			t.Error("what was estimated too much does not come back")
		}
		b.Close(second, 60)
		b.Close(third, 30)
		if used, limit := b.Used("x"); used != 100 || limit != 100 {
			t.Errorf("used %v of %v, want 100 of 100", used, limit)
		}
		if _, ok := open("x", 1); ok {
			t.Error("a request is accepted although nothing is left")
		}
		if used, _ := b.Used("x"); used != 100 {
			t.Errorf("a refused request counts: %v", used)
		}
		if _, ok := open("y", 1e12); !ok {
			t.Error("a team without a limit is refused")
		}
		time.Sleep(23 * time.Hour)
		if _, ok := open("x", 1); ok {
			t.Error("the budget came back too early")
		}
		late, _ := open("y", 5)
		time.Sleep(time.Hour)
		if _, ok := open("x", 1); !ok {
			t.Error("there is no new budget on the next day")
		}
		b.Close(late, 7)
		if used, _ := b.Used("y"); used != 0 {
			t.Errorf("an answer from yesterday counts for today: %v", used)
		}
		time.Sleep(72 * time.Hour)
		open("x", 1)
		if days := len(b.counts.(*memory).counts); days != 1 {
			t.Errorf("%d numbers are kept, want 1", days)
		}
	})
}

func shared(t *testing.T, s *redistest.Server) *Shared {
	t.Helper()
	client, err := redis.New(s.URL, s.Password, time.Second)
	if err != nil {
		t.Fatal(err)
	}
	return InRedis(client, slog.New(slog.DiscardHandler))
}

// team returns a name that no other test has used, also not in an earlier run.
func team(t *testing.T) string { return fmt.Sprintf("%s-%d", t.Name(), time.Now().UnixNano()) }

func near(a, b float64) bool { return math.Abs(a-b) < 1e-6 }

func TestSharedByGateways(t *testing.T) {
	s, x := redistest.Start(t), team(t)
	limits := map[string]float64{x: 1000}
	one, two := New(limits, shared(t, s)), New(limits, shared(t, s))
	first, err := one.Open(x, 700)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := two.Open(x, 400); err != nil {
		t.Errorf("the second gateway refuses although 300 are left: %v", err)
	}
	if _, err := one.Open(x, 1); err == nil {
		t.Error("the first gateway does not know what the second one has counted")
	}
	one.Close(first, 100.5)
	if _, err := two.Open(x, 1); err != nil {
		t.Errorf("the second gateway does not know of a correction: %v", err)
	}
	// A gateway that starts again has no memory of its own.
	three := New(limits, shared(t, s))
	if _, err := three.Open(x, 1000); err != nil {
		t.Fatal(err)
	}
	if used, _ := three.Used(x); !near(used, 100.5+400+1+1000) {
		t.Errorf("after a restart, the count is %v, want 1501.5", used)
	}
}

// Many answers at once, in two gateways. Nothing gets lost and nothing counts twice.
func TestSharedCountIsExact(t *testing.T) {
	s, x := redistest.Start(t), team(t)
	budgets := []*Budget{New(nil, shared(t, s)), New(nil, shared(t, s))}
	var group sync.WaitGroup
	for i := range 40 {
		group.Go(func() {
			for range 20 {
				e, err := budgets[i%2].Open(x, 10)
				if err != nil {
					t.Error(err)
				}
				budgets[i%2].Close(e, 3)
			}
		})
	}
	group.Wait()
	if got := shared(t, s).Add(name(time.Now().UTC(), x), 0); !near(got, 40*20*3) {
		t.Errorf("the count is %v, want 2400", got)
	}
}

// Redis stops while two gateways count, and starts again. The budgets still hold in the meantime, as far as each gateway
// knows, and in the end the count is complete.
func TestRedisStopsAndStarts(t *testing.T) {
	s, x := redistest.Start(t), team(t)
	limits := map[string]float64{x: 1000}
	counts := []*Shared{shared(t, s), shared(t, s)}
	one, two := New(limits, counts[0]), New(limits, counts[1])
	for _, b := range []*Budget{one, two} {
		if _, err := b.Open(x, 300); err != nil {
			t.Fatal(err)
		}
	}
	s.Down()
	begun := time.Now()
	for i := range 100 {
		if _, err := two.Open(x, 1); err != nil {
			t.Fatalf("without Redis, request %d is refused: %v", i, err)
		}
	}
	if took := time.Since(begun); took > 3*time.Second {
		t.Errorf("without Redis, 100 requests took %v", took)
	}
	if counts[1].Up() {
		t.Error("nobody has noticed that Redis is down")
	}
	if _, err := two.Open(x, 400); err != nil {
		t.Errorf("without Redis, a request is refused although 300 are left: %v", err)
	}
	if _, err := two.Open(x, 1); err == nil {
		t.Error("without Redis, there is no limit any more")
	}
	s.Up()
	for range 100 {
		if counts[1].Settle(); counts[1].Up() {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	// The first gateway gets to know what the second one has counted alone.
	if _, err := one.Open(x, 1); err == nil {
		t.Error("the first gateway does not know what was counted without Redis")
	}
	if used, _ := one.Used(x); !near(used, 300+300+100+400) {
		t.Errorf("the count is %v, want 1100", used)
	}
}
