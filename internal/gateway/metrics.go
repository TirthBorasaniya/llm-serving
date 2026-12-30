package gateway

import (
	"errors"
	"net/http"
	"strconv"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/dispatch"
	"github.com/TirthBorasaniya/llm-serving/internal/metrics"
	"github.com/TirthBorasaniya/llm-serving/internal/relay"
	"github.com/TirthBorasaniya/llm-serving/internal/vllm"
)

// numbers are the metrics that are counted. The others are read when somebody asks for them.
type numbers struct {
	set              *metrics.Set
	requests, broken *metrics.Counter
	tokens, work     *metrics.Counter
	waits, firsts    *metrics.Histogram
}

func (g *Gateway) measure(c *Config) *numbers {
	seconds := []float64{0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 300, 600}
	set := &metrics.Set{}
	n := &numbers{
		set: set,
		requests: set.Counter("gateway_requests_total",
			"Requests by how they ended: complete, failed, left (by the client), invalid, key, budget, too_many, or no_server.", "team", "batch", "result"),
		broken: set.Counter("gateway_broken_answers_total", "Answers that have lost a server, by how they ended.", "result"),
		tokens: set.Counter("gateway_tokens_total", "Tokens of answers: read, cached, or written.", "team", "kind"),
		work:   set.Counter("gateway_work_total", "Work that counts for turns and budgets, in tokens that had to be read.", "team", "batch"),
		waits:  set.Histogram("gateway_wait_seconds", "How long requests have waited for servers.", seconds, "batch"),
		firsts: set.Histogram("gateway_first_word_seconds", "Time from a request to the first word of its answer.", seconds, "batch"),
	}
	server := []string{"server"}
	servers := func(value func(s dispatch.ServerStatus) float64) func(func(float64, ...string)) {
		return func(show func(float64, ...string)) {
			for _, s := range g.dispatch.Status().Servers {
				show(value(s), s.URL)
			}
		}
	}
	set.Gauge("gateway_server_up", "Whether a server can get requests.", server, servers(func(s dispatch.ServerStatus) float64 { return truth(s.Up) }))
	set.Gauge("gateway_running_answers", "Answers that a server writes for this gateway.", server, servers(func(s dispatch.ServerStatus) float64 { return float64(s.Answers) }))
	set.Gauge("gateway_running_tokens", "Tokens that these answers can take.", server, servers(func(s dispatch.ServerStatus) float64 { return float64(s.Tokens) }))
	set.Gauge("gateway_server_room_tokens", "Tokens of a server that this gateway can use.", nil, func(show func(float64, ...string)) {
		show(float64(c.Server.Tokens / c.Gateways))
	})
	waiting := func(value func(w dispatch.WaitingStatus) int) func(func(float64, ...string)) {
		return func(show func(float64, ...string)) {
			for _, w := range g.dispatch.Status().Waiting {
				show(float64(value(w)), w.Team, strconv.FormatBool(w.Batch))
			}
		}
	}
	team := []string{"team", "batch"}
	set.Gauge("gateway_waiting_requests", "Requests that wait for a server.", team, waiting(func(w dispatch.WaitingStatus) int { return w.Requests }))
	set.Gauge("gateway_waiting_tokens", "Tokens that these requests will take.", team, waiting(func(w dispatch.WaitingStatus) int { return w.Tokens }))
	budgets := func(value func(used, limit float64) (float64, bool)) func(func(float64, ...string)) {
		return func(show func(float64, ...string)) {
			for _, team := range c.Teams {
				if v, ok := value(g.budget.Used(team.Name)); ok {
					show(v, team.Name)
				}
			}
		}
	}
	set.Gauge("gateway_budget_used", "Work of a team today, as this gateway knows it.", []string{"team"}, budgets(func(used, _ float64) (float64, bool) { return used, true }))
	set.Gauge("gateway_budget_limit", "Work that a team can have per day.", []string{"team"}, budgets(func(_, limit float64) (float64, bool) { return limit, limit > 0 }))
	if g.shared != nil {
		set.Gauge("gateway_redis_up", "Whether Redis has answered the last time.", nil, func(show func(float64, ...string)) { show(truth(g.shared.Up())) })
	}
	return n
}

// Metrics returns a handler for GET /metrics. It shows what all teams do, so it belongs on an address that they do not
// reach.
func (g *Gateway) Metrics() http.Handler {
	mux := http.NewServeMux()
	mux.Handle("GET /metrics", g.numbers.set)
	return mux
}

// refused counts a request that has got no answer from this gateway.
func (n *numbers) refused(team Team, batch bool, result string) {
	n.requests.Add(1, team.Name, strconv.FormatBool(batch), result)
}

// ended counts a request whose answer has begun, or has at least waited for a server.
func (n *numbers) ended(team Team, batch bool, result string, begun time.Time, used relay.Used, ticket *dispatch.Ticket, work float64) {
	kind := strconv.FormatBool(batch)
	n.requests.Add(1, team.Name, kind, result)
	n.waits.Observe(ticket.Waited().Seconds(), kind)
	n.work.Add(work, team.Name, kind)
	if !used.First.IsZero() {
		n.firsts.Observe(used.First.Sub(begun).Seconds(), kind)
	}
	if ticket.Lost() > 0 {
		n.broken.Add(1, result)
	}
	if used.Prompt > 0 {
		// A server that does not say what it had in its cache counts as if it had nothing.
		cached := max(used.Cached, 0)
		n.tokens.Add(float64(used.Prompt-cached), team.Name, "read")
		n.tokens.Add(float64(cached), team.Name, "cached")
		n.tokens.Add(float64(used.Written), team.Name, "written")
	}
}

// outcome names how an answer has ended.
func outcome(err error) string {
	var p *relay.Problem
	var refusal *vllm.Refusal
	switch {
	case err == nil:
		return "complete"
	case errors.Is(err, relay.ErrLeft):
		return "left"
	case errors.As(err, &p) && p.Status == http.StatusTooManyRequests:
		return "too_many"
	case errors.As(err, &p) && p.Status == http.StatusServiceUnavailable:
		return "no_server"
	case errors.As(err, &refusal) && refusal.Status < http.StatusInternalServerError:
		return "invalid"
	}
	return "failed"
}

func truth(is bool) float64 {
	if is {
		return 1
	}
	return 0
}
