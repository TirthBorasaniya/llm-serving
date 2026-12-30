package dispatch

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"net/http"
	"slices"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/relay"
)

// All tests run on a clock of their own, on which waiting takes no time.

var settings = Settings{
	Answers: 1, Tokens: 100_000, Speed: 1000, Cached: 0, Written: 0, MaxWait: time.Hour, BatchWait: 10 * time.Hour, MaxWaiting: 1000, MaxServers: 3,
}

func start(s Settings, servers []string, weights map[string]float64) *Dispatcher {
	d := New(s, servers, weights, func(string) {})
	for _, url := range servers {
		d.Check(url, true)
	}
	return d
}

// journal is a list that many can write.
type journal struct {
	mu    sync.Mutex
	lines []string
}

func (j *journal) add(line string) {
	j.mu.Lock()
	defer j.mu.Unlock()
	j.lines = append(j.lines, line)
}

func (j *journal) all() []string {
	j.mu.Lock()
	defer j.mu.Unlock()
	return slices.Clone(j.lines)
}

// answer takes a request through one server, which needs a time for it. The size is in tokens.
func answer(t *testing.T, d *Dispatcher, team, session string, size int, takes time.Duration) string {
	t.Helper()
	ticket := d.Enter(team, session, 4*size, false)
	turn, err := ticket.Next(t.Context())
	if err != nil {
		t.Errorf("%s: %v", team, err)
		return ""
	}
	time.Sleep(takes)
	ticket.Leave(false)
	ticket.Close(relay.Used{Prompt: size, Cached: -1, Complete: true})
	return turn.URL
}

func TestTeamsShareByWeightAndWork(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		d := start(settings, []string{"a"}, map[string]float64{"large": 2, "small": 1, "long": 1})
		done := map[string]int{}
		var mu sync.Mutex
		for team, size := range map[string]int{"large": 100, "small": 100, "long": 300} {
			for i := range 200 {
				go func() {
					// The time for an answer is its size, as on a GPU.
					answer(t, d, team, fmt.Sprint(team, i), size, time.Duration(size)*time.Millisecond)
					mu.Lock()
					done[team] += size
					mu.Unlock()
				}()
			}
		}
		time.Sleep(40 * time.Second)
		mu.Lock()
		// Three times the size gives a third of the requests, but the same work.
		for team, want := range map[string]int{"large": 20_000, "small": 10_000, "long": 10_000} {
			if got := done[team]; got < want-600 || got > want+600 {
				t.Errorf("team %s got %d tokens of 40,000, want about %d", team, got, want)
			}
		}
		mu.Unlock()
		time.Sleep(time.Hour)
	})
}

func TestPeopleGoBeforeBatchJobs(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := settings
		s.MaxWaiting = 50
		d := start(s, []string{"a"}, map[string]float64{"x": 1, "y": 1})
		var order journal
		run := func(team string, count int, job bool) {
			for i := range count {
				go func() {
					name := team + map[bool]string{false: " people", true: " batch"}[job]
					ticket := d.Enter(team, fmt.Sprint(name, i), 400, job)
					if _, err := ticket.Next(t.Context()); err != nil {
						order.add(name + " refused")
						return
					}
					time.Sleep(time.Second)
					ticket.Leave(false)
					ticket.Close(relay.Used{Prompt: 100, Cached: -1, Complete: true})
					order.add(name)
				}()
			}
			synctest.Wait()
		}
		count := func(lines []string, name string) int {
			n := 0
			for _, line := range lines {
				if line == name {
					n++
				}
			}
			return n
		}
		// A batch job fills everything, up to its own limit.
		run("x", 60, true)
		if got := count(order.all(), "x batch refused"); got != 9 {
			t.Errorf("%d requests of the batch job were refused, want 9", got)
		}
		time.Sleep(20*time.Second + 500*time.Millisecond)
		// People come. They only wait for the answer that runs already, and share the server fairly, although the batch job
		// of one team has had a lot.
		run("x", 10, false)
		run("y", 10, false)
		time.Sleep(21 * time.Second)
		after := order.all()[29:]
		if len(after) != 21 || after[0] != "x batch" || count(after, "x batch") != 1 {
			t.Errorf("people had to wait for the batch job: %q", after)
		}
		if x, y := count(after[1:11], "x people"), count(after[1:11], "y people"); x != 5 || y != 5 {
			t.Errorf("of the first 10 turns, the teams got %d and %d", x, y)
		}
		// Then the batch job goes on, and nothing of it is lost.
		time.Sleep(time.Minute)
		if got := count(order.all(), "x batch"); got != 51 {
			t.Errorf("%d answers of the batch job are complete, want 51", got)
		}
	})
}

func TestIdleRoomIsLent(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		d := start(settings, []string{"a"}, map[string]float64{"early": 1, "late": 1})
		var order journal
		run := func(team string, count int) {
			for i := range count {
				go func() {
					answer(t, d, team, fmt.Sprint(team, i), 100, time.Second)
					order.add(team)
				}()
			}
		}
		run("early", 100)
		time.Sleep(50*time.Second + 500*time.Millisecond)
		if got := len(order.all()); got != 50 {
			t.Errorf("one team alone got %d of 50 turns", got)
		}
		// The other team neither waits for the first one to finish, nor gets everything until it has caught up.
		run("late", 20)
		time.Sleep(20 * time.Second)
		late := 0
		for _, team := range order.all()[50:] {
			if team == "late" {
				late++
			}
		}
		if late < 9 || late > 11 {
			t.Errorf("the second team got %d of 20 turns, want about 10", late)
		}
		time.Sleep(time.Hour)
	})
}

func TestSessionStays(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := settings
		s.Answers = 10
		servers := []string{"a", "b", "c", "d"}
		d := start(s, servers, map[string]float64{"x": 1})
		first := map[string]string{}
		used := map[string]int{}
		for turn := range 3 {
			for i := range 40 {
				session := fmt.Sprint(i)
				url := answer(t, d, "x", session, 1000, time.Second)
				if turn == 0 {
					first[session] = url
					used[url]++
				} else if url != first[session] {
					t.Errorf("session %s moved from %s to %s", session, first[session], url)
				}
			}
		}
		if len(used) != 4 {
			t.Errorf("the sessions use only %v", used)
		}
		// Only the sessions of a dead server move, and a new dispatcher makes the same choice.
		d.Check(first["0"], false)
		d.Check(first["0"], false)
		d.Check(first["0"], false)
		again := start(s, servers, map[string]float64{"x": 1})
		for i := range 40 {
			session := fmt.Sprint(i)
			url := answer(t, d, "x", session, 1000, time.Second)
			if (url != first[session]) != (first[session] == first["0"]) {
				t.Errorf("session %s went from %s to %s after %s died", session, first[session], url, first["0"])
			}
			if url := answer(t, again, "x", session, 1000, time.Second); url != first[session] {
				t.Errorf("session %s went to %s before a restart and to %s after it", session, first[session], url)
			}
		}
	})
}

func TestSessionMovesIfItsServerIsBusy(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		d := start(settings, []string{"a", "b"}, map[string]float64{"x": 1})
		home := answer(t, d, "x", "s", 5000, time.Second)
		for _, test := range []struct {
			busy, wait time.Duration
			stays      bool
		}{
			{3 * time.Second, 3 * time.Second, true},
			// Reading 5,000 tokens again takes 5 seconds.
			{time.Minute, 5 * time.Second, false},
		} {
			go func() {
				// A session for this server keeps it busy.
				ticket := d.Enter("x", "s", 4, false)
				if turn, err := ticket.Next(t.Context()); err != nil || turn.URL != home {
					t.Errorf("the busy server is %v, %v, want %s", turn.URL, err, home)
				}
				time.Sleep(test.busy)
				ticket.Leave(false)
			}()
			synctest.Wait()
			begun := time.Now()
			ticket := d.Enter("x", "s", 4*5000, false)
			turn, err := ticket.Next(t.Context())
			if err != nil || time.Since(begun) != test.wait || (turn.URL == home) != test.stays {
				t.Errorf("busy for %v: got %s after %v, %v", test.busy, turn.URL, time.Since(begun), err)
			}
			ticket.Leave(false)
			time.Sleep(time.Hour)
		}
	})
}

// What happens to running and waiting requests when a server dies.
func TestServerDies(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := settings
		s.Answers = 2
		var doubts, events journal
		d := New(s, []string{"a", "b"}, map[string]float64{"x": 1, "y": 1}, doubts.add)
		d.Check("a", true)
		d.Check("b", true)
		lost := make(chan struct{})
		run := func(name, team string) {
			ticket := d.Enter(team, name, 4*100, false)
			for again := ""; ; again = " again" {
				turn, err := ticket.Next(t.Context())
				if err != nil {
					t.Errorf("%s: %v", name, err)
					return
				}
				events.add(name + again + " on " + turn.URL)
				if turn.URL == "a" {
					<-lost
					ticket.Leave(true)
					continue
				}
				time.Sleep(10 * time.Second)
				ticket.Leave(false)
				ticket.Close(relay.Used{Prompt: 100, Cached: -1, Complete: true})
				return
			}
		}
		// Four answers run, and two requests of each team wait.
		for i, name := range []string{"x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"} {
			go run(name, name[:1])
			synctest.Wait()
			if got, want := len(events.all()), min(i+1, 4); got != want {
				t.Fatalf("%d answers run, want %d", got, want)
			}
		}
		var cut, running []string
		log := events.all()
		for _, line := range log {
			if name := line[:2]; line == name+" on a" {
				cut = append(cut, name)
			} else {
				running = append(running, name)
			}
		}
		if len(cut) != 2 || len(running) != 2 {
			t.Fatalf("the answers are not spread over the servers: %q", log)
		}
		time.Sleep(5 * time.Second)
		close(lost)
		synctest.Wait()
		if got := doubts.all(); !slices.Equal(got, []string{"a"}) {
			t.Errorf("checks were wanted for %q, want one for the lost server", got)
		}
		d.Check("a", false)
		time.Sleep(time.Minute)
		log = events.all()
		if len(log) != 10 {
			t.Fatalf("not everything got a server: %q", log)
		}
		// In the queue of a team, its lost answer comes before its waiting requests. No team has to wait for the lost
		// answers of the other.
		place := func(line string) int { return slices.Index(log, line) }
		for _, name := range cut {
			back := place(name + " again on b")
			for _, other := range []string{"3", "4"} {
				if waiting := place(name[:1] + other + " on b"); back < 0 || waiting < back {
					t.Errorf("%s got a server after a request that came later: %q", name, log)
				}
			}
		}
		for _, line := range log[4:] {
			if line[len(line)-1] != 'b' {
				t.Errorf("the dead server got something: %q", line)
			}
		}
		// It is used again as soon as it is well.
		d.Check("a", true)
		lost = make(chan struct{})
		for _, name := range []string{"x5", "y5", "x6"} {
			go run(name, name[:1])
		}
		synctest.Wait()
		if got := events.all()[10:]; len(got) != 3 {
			t.Errorf("only %q run, although both servers are well", got)
		}
		close(lost)
		time.Sleep(time.Hour)
	})
}

func TestServerInDoubtGetsNothing(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		d := start(settings, []string{"a"}, map[string]float64{"x": 1})
		fail := func() {
			ticket := d.Enter("x", "s", 4, false)
			if _, err := ticket.Next(t.Context()); err != nil {
				t.Fatal(err)
			}
			ticket.Leave(true)
			ticket.Close(relay.Used{Prompt: 1, Cached: -1})
		}
		hold := func() time.Duration {
			begun := time.Now()
			for d.Up() == 0 {
				time.Sleep(100 * time.Millisecond)
				d.Check("a", true)
			}
			return time.Since(begun).Round(time.Second)
		}
		// It passes every check, but no answer. So it gets a longer break every time.
		for _, want := range []time.Duration{0, 4 * time.Second, 8 * time.Second, 16 * time.Second, 32 * time.Second, time.Minute, time.Minute} {
			fail()
			if d.Up() != 0 {
				t.Error("the server is used without a check")
			}
			if got := hold(); got != want {
				t.Errorf("the break took %v, want %v", got, want)
			}
		}
		// One good answer is enough to trust it again.
		answer(t, d, "x", "s", 1, time.Second)
		fail()
		if got := hold(); got != 0 {
			t.Errorf("the break took %v after a good answer", got)
		}
		// A busy server can miss a check.
		d.Check("a", false)
		d.Check("a", false)
		if d.Up() != 1 {
			t.Error("two missed checks are taken for a death")
		}
		d.Check("a", false)
		if d.Up() != 0 {
			t.Error("three missed checks are not taken for a death")
		}
	})
}

func TestLargeRequestGetsItsTurn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := settings
		// Tokens from the cache take up room, so they have to count something. Otherwise it would be free to fill a server.
		s.Answers, s.Cached, s.Written = 100, 0.05, 7.5
		d := start(s, []string{"a"}, map[string]float64{"x": 1, "y": 1})
		stop := make(chan struct{})
		for i := range 20 {
			go func() {
				// Small answers fill the server all the time.
				for time.Sleep(time.Duration(i) * 50 * time.Millisecond); ; {
					select {
					case <-stop:
						return
					default:
						answer(t, d, "x", fmt.Sprint(i), 10_000, time.Second)
					}
				}
			}()
		}
		time.Sleep(20 * time.Second)
		begun := time.Now()
		answer(t, d, "y", "large", 95_000, time.Second)
		// It waits until the small ones that run already are over, and then takes a second itself.
		if took := time.Since(begun); took > 3*time.Second {
			t.Errorf("the large request took %v", took)
		}
		begun = time.Now()
		answer(t, d, "y", "too large", 150_000, time.Second)
		if took := time.Since(begun); took > 30*time.Second {
			t.Errorf("the request that is larger than the server took %v", took)
		}
		close(stop)
		time.Sleep(time.Hour)
	})
}

func TestWaitingEnds(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := settings
		s.MaxWait, s.MaxWaiting = time.Minute, 2
		d := start(s, []string{"a"}, map[string]float64{"x": 1, "y": 1})
		running := d.Enter("x", "running", 4, false)
		if _, err := running.Next(t.Context()); err != nil {
			t.Fatal(err)
		}
		next := func(ctx context.Context, team string) (time.Duration, error) {
			begun := time.Now()
			ticket := d.Enter(team, "s", 4, false)
			_, err := ticket.Next(ctx)
			if ticket.Close(relay.Used{}) != 0 {
				t.Error("a request that got no server has cost something")
			}
			return time.Since(begun), err
		}
		status := func(err error) int {
			if p, ok := errors.AsType[*relay.Problem](err); ok {
				return p.Status
			}
			return 0
		}
		ctx, leave := context.WithTimeout(t.Context(), 10*time.Second)
		defer leave()
		go func() {
			if took, err := next(ctx, "x"); took != 10*time.Second || !errors.Is(err, context.DeadlineExceeded) {
				t.Errorf("the client left, and the request ended after %v with %v", took, err)
			}
		}()
		go func() {
			if took, err := next(t.Context(), "x"); took != time.Minute || status(err) != http.StatusServiceUnavailable {
				t.Errorf("without room, the request ended after %v with %v", took, err)
			}
		}()
		synctest.Wait()
		if took, err := next(t.Context(), "x"); took != 0 || status(err) != http.StatusTooManyRequests {
			t.Errorf("the third request of a team ended after %v with %v", took, err)
		}
		go func() {
			if took, _ := next(t.Context(), "y"); took != time.Minute {
				t.Errorf("the request of another team ended after %v", took)
			}
		}()
		time.Sleep(2 * time.Minute)
		running.Leave(false)
	})
}

// An answer of a batch job that loses its server goes before the rest of the job, but not before people.
func TestBatchJobLosesItsServer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		d := start(settings, []string{"a"}, map[string]float64{"x": 1, "y": 1})
		var order journal
		lost := d.Enter("x", "lost", 4, true)
		if _, err := lost.Next(t.Context()); err != nil {
			t.Fatal(err)
		}
		run := func(name string, ticket *Ticket) {
			if _, err := ticket.Next(t.Context()); err != nil {
				t.Errorf("%s: %v", name, err)
				return
			}
			order.add(name)
			time.Sleep(time.Second)
			ticket.Leave(false)
			ticket.Close(relay.Used{Prompt: 1, Cached: -1, Complete: true})
		}
		go run("job", d.Enter("x", "job", 4, true))
		go run("person", d.Enter("y", "person", 4, false))
		synctest.Wait()
		lost.Leave(true)
		go run("lost", lost)
		synctest.Wait()
		d.Check("a", true)
		time.Sleep(time.Minute)
		if got := order.all(); !slices.Equal(got, []string{"person", "lost", "job"}) {
			t.Errorf("the order is %q, want person, lost, job", got)
		}
	})
}

func TestBatchJobsWaitLonger(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		d := New(settings, []string{"a"}, map[string]float64{"x": 1}, func(string) {})
		for job, want := range map[bool]time.Duration{false: time.Hour, true: 10 * time.Hour} {
			begun := time.Now()
			if _, err := d.Enter("x", "s", 4, job).Next(t.Context()); err == nil || time.Since(begun) != want {
				t.Errorf("batch %v: the request ended after %v with %v, want %v", job, time.Since(begun), err, want)
			}
		}
	})
}

func TestAnswerThatKillsServers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		servers := []string{"a", "b", "c", "d", "e"}
		d := start(settings, servers, map[string]float64{"x": 1})
		ticket := d.Enter("x", "s", 4, false)
		for range 3 {
			turn, err := ticket.Next(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			ticket.Leave(true)
			d.Check(turn.URL, false)
		}
		if _, err := ticket.Next(t.Context()); err == nil || d.Up() != 2 {
			t.Errorf("the request got a fourth server, error %v, %d servers are left", err, d.Up())
		}
	})
}

func TestCloseGivesTheServerBack(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		d := start(settings, []string{"a"}, map[string]float64{"x": 1})
		for range 3 {
			ticket := d.Enter("x", "s", 4, false)
			if _, err := ticket.Next(t.Context()); err != nil {
				t.Fatal(err)
			}
			ticket.Close(relay.Used{})
		}
	})
}

func TestWork(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := settings
		s.Cached, s.Written = 0.1, 8
		d := start(s, []string{"a", "b"}, map[string]float64{"x": 1})
		run := func(used relay.Used, failed bool) float64 {
			ticket := d.Enter("x", "s", 40_000, false)
			if _, err := ticket.Next(t.Context()); err != nil {
				t.Fatal(err)
			}
			if failed {
				ticket.Leave(true)
				if _, err := ticket.Next(t.Context()); err != nil {
					t.Fatal(err)
				}
			}
			ticket.Leave(false)
			return ticket.Close(used)
		}
		tests := []struct {
			name   string
			used   relay.Used
			failed bool
			want   float64
		}{
			{"all is new", relay.Used{Prompt: 10_000, Cached: 0, Written: 100, Complete: true}, false, 10_000 + 800},
			{"the server says what it had", relay.Used{Prompt: 10_000, Cached: 9000, Written: 100, Complete: true}, false, 1000 + 900 + 800},
			// The last answer of the session left 10,100 tokens in the server.
			{"the server does not say it", relay.Used{Prompt: 10_000, Cached: -1, Written: 100, Complete: true}, false, 1000 + 800},
			{"the client left early", relay.Used{Prompt: -1, Cached: -1}, false, 1000},
			{"a server died", relay.Used{Prompt: 10_000, Cached: -1, Written: 100, Complete: true}, true, 1000 + 800},
		}
		for _, test := range tests {
			if got := run(test.used, test.failed); got != test.want {
				t.Errorf("%s: it counts %v, want %v", test.name, got, test.want)
			}
			d.Check("a", true)
			d.Check("b", true)
		}
	})
}

// Servers come and go while hundreds of requests are on their way. No server gets too much, and nothing is lost.
func TestNothingIsLost(t *testing.T) {
	for seed := range uint64(20) {
		synctest.Test(t, func(t *testing.T) {
			random := rand.New(rand.NewPCG(1, seed))
			s := settings
			s.Answers, s.MaxServers = 4, 1000
			servers := []string{"a", "b", "c"}
			d := start(s, servers, map[string]float64{"x": 1, "y": 3, "z": 1})
			alive := map[string]chan struct{}{}
			for _, url := range servers {
				alive[url] = make(chan struct{})
			}
			var group sync.WaitGroup
			for i := range 300 {
				team, session, size := []string{"x", "y", "z"}[random.IntN(3)], fmt.Sprint(random.IntN(40)), 1+random.IntN(60_000)
				begin, takes := time.Duration(random.IntN(100))*time.Second, time.Duration(1+random.IntN(20))*time.Second
				group.Go(func() {
					time.Sleep(begin)
					ticket := d.Enter(team, session, 4*size, false)
					for {
						turn, err := ticket.Next(t.Context())
						if err != nil {
							t.Errorf("request %d: %v", i, err)
							return
						}
						d.mu.Lock()
						for _, s := range d.servers {
							if s.answers > d.Answers || s.answers > 1 && s.tokens > d.Tokens {
								t.Errorf("server %s has %d answers with %d tokens", s.url, s.answers, s.tokens)
							}
						}
						dead := alive[turn.URL]
						d.mu.Unlock()
						select {
						case <-time.After(takes):
							ticket.Leave(false)
							ticket.Close(relay.Used{Prompt: size, Cached: -1, Written: 100, Complete: true})
							return
						case <-dead:
							ticket.Leave(true)
						}
					}
				})
			}
			for range 15 {
				time.Sleep(time.Duration(random.IntN(20)) * time.Second)
				url := servers[random.IntN(3)]
				d.mu.Lock()
				close(alive[url])
				alive[url] = make(chan struct{})
				d.mu.Unlock()
				synctest.Wait()
				d.Check(url, false)
				time.Sleep(time.Duration(random.IntN(10)) * time.Second)
				d.Check(url, true)
				time.Sleep(time.Minute)
				d.Check(url, true)
			}
			group.Wait()
			for _, s := range d.servers {
				if s.answers != 0 || s.tokens != 0 {
					t.Errorf("server %s still has %d answers with %d tokens", s.url, s.answers, s.tokens)
				}
			}
			for _, team := range d.teams {
				if len(team.waiting) != 0 {
					t.Errorf("%d requests of %s still wait", len(team.waiting), team.name)
				}
			}
			d.Forget(time.Now().Add(time.Second))
			if len(d.sessions) != 0 {
				t.Errorf("%d sessions are not forgotten", len(d.sessions))
			}
		})
	}
}
