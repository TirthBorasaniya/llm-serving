package budget

import (
	"errors"
	"testing"
	"testing/synctest"
	"time"
)

func TestBudget(t *testing.T) {
	// The clock of the test starts at midnight UTC.
	synctest.Test(t, func(t *testing.T) {
		b := New(map[string]float64{"x": 100})
		open := func(team string, work float64) bool {
			err := b.Open(team, work)
			var exhausted *Exhausted
			if err != nil && (!errors.As(err, &exhausted) || exhausted.Wait > 24*time.Hour || exhausted.Wait <= 0) {
				t.Errorf("got the error %#v", err)
			}
			return err == nil
		}
		if !open("x", 60) || !open("x", 60) {
			t.Error("a request is refused although something is left")
		}
		if open("x", 1) {
			t.Error("what is set aside does not count")
		}
		b.Close("x", 60, 10)
		if !open("x", 20) {
			t.Error("what was set aside too much does not come back")
		}
		b.Close("x", 60, 60)
		b.Close("x", 20, 30)
		if open("x", 1) {
			t.Error("a request is accepted although nothing is left")
		}
		if !open("y", 1e12) {
			t.Error("a team without a limit is refused")
		}
		time.Sleep(23 * time.Hour)
		if open("x", 1) {
			t.Error("the budget came back too early")
		}
		time.Sleep(time.Hour)
		if !open("x", 1) {
			t.Error("there is no new budget on the next day")
		}
	})
}
