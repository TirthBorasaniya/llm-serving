// Package gateway stands between coding agents and the vLLM servers of a company.
//
// Every request goes the same way: the key says which team it is from, the budget of the team has to have something
// left, the request waits for its turn and for a server, and the relay passes the answer on. If a server dies, the
// answer waits for the next one. Then the budget gets to know what the answer has really taken.
package gateway

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/budget"
	"github.com/TirthBorasaniya/llm-serving/internal/dispatch"
	"github.com/TirthBorasaniya/llm-serving/internal/redis"
	"github.com/TirthBorasaniya/llm-serving/internal/relay"
	"github.com/TirthBorasaniya/llm-serving/internal/vllm"
)

const (
	checkEvery = 2 * time.Second
	checkLimit = 2 * time.Second
	// Every request waits for Redis twice, so it must not take long.
	redisLimit = 250 * time.Millisecond
	// A server has forgotten a session after this time, because others have filled its cache.
	sessionLife = time.Hour
)

// checks opens a new connection every time, because an old one says nothing about whether a server takes new ones.
var checks = &http.Client{Transport: &http.Transport{DisableKeepAlives: true}}

// Gateway is the HTTP handler.
type Gateway struct {
	log      *slog.Logger
	servers  []string
	teams    map[string]Team // by the hash of the key
	budget   *budget.Budget
	shared   *budget.Shared // the counts of the budgets, if they are in Redis
	dispatch *dispatch.Dispatcher
	relay    *relay.Relay
	mux      *http.ServeMux
	numbers  *numbers
	doubts   map[string]chan struct{} // a server that should be checked at once
	every    time.Duration            // between two checks
}

// New returns a Gateway. It accepts requests at once, but they wait until Run has found a server that works.
func New(c *Config, log *slog.Logger) (*Gateway, error) {
	g := &Gateway{log: log, servers: c.Servers, teams: map[string]Team{}, mux: http.NewServeMux(), doubts: map[string]chan struct{}{}, every: checkEvery}
	weights, limits := map[string]float64{}, map[string]float64{}
	for _, team := range c.Teams {
		g.teams[strings.ToLower(team.KeySHA256)] = team
		weights[team.Name] = team.Weight
		if team.DailyTokens > 0 {
			limits[team.Name] = team.DailyTokens
		}
	}
	for _, server := range c.Servers {
		g.doubts[server] = make(chan struct{}, 1)
	}
	counts := budget.Memory()
	if c.Redis != "" {
		client, err := redis.New(c.Redis, c.RedisPassword, redisLimit)
		if err != nil {
			return nil, err
		}
		// If Redis is not there yet, the gateway starts without it. If it refuses the password, it always will.
		var refusal redis.Error
		if _, err := client.Do([]string{"PING"}); errors.As(err, &refusal) {
			return nil, refusal
		}
		g.shared = budget.InRedis(client, log)
		counts = g.shared
	}
	g.budget = budget.New(limits, counts)
	g.dispatch = dispatch.New(dispatch.Settings{
		Answers: max(c.Server.Answers/c.Gateways, 1), Tokens: max(c.Server.Tokens/c.Gateways, 1), Speed: c.Server.Speed,
		Cached: c.Count.Cached, Written: c.Count.Written,
		MaxWait: c.Limits.Wait.Duration(), BatchWait: c.Limits.BatchWait.Duration(),
		MaxWaiting: c.Limits.Waiting, MaxServers: c.Limits.Servers,
	}, c.Servers, weights, g.doubt)
	g.relay = relay.New(vllm.NewClient(c.Limits.Start.Duration(), c.Limits.Quiet.Duration()), log)
	g.numbers = g.measure(c)
	g.mux.HandleFunc("POST /v1/chat/completions", g.chat)
	g.mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	g.mux.HandleFunc("GET /ready", func(w http.ResponseWriter, _ *http.Request) {
		if g.dispatch.Up() == 0 {
			w.WriteHeader(http.StatusServiceUnavailable)
		}
	})
	return g, nil
}

func (g *Gateway) ServeHTTP(w http.ResponseWriter, r *http.Request) { g.mux.ServeHTTP(w, r) }

func (g *Gateway) chat(w http.ResponseWriter, r *http.Request) {
	begun := time.Now()
	team, found := g.team(r)
	if !found {
		g.numbers.refused(team, false, "key")
		w.Header().Set("WWW-Authenticate", "Bearer")
		refuse(w, &relay.Problem{Status: http.StatusUnauthorized, Message: "this key belongs to no team"})
		return
	}
	q, err := relay.ReadRequest(w, r)
	if err != nil {
		g.numbers.refused(team, team.Batch, "invalid")
		refuse(w, err)
		return
	}
	session, batch := session(r, q), batch(team, q)
	ticket := g.dispatch.Enter(team.Name, team.Name+"/"+session, len(q.Field("messages"))+len(q.Field("tools")), batch)
	entry, err := g.budget.Open(team.Name, ticket.Work())
	if err != nil {
		var exhausted *budget.Exhausted
		errors.As(err, &exhausted)
		g.log.Info("a request was refused", "team", team.Name, "error", err)
		g.numbers.refused(team, batch, "budget")
		refuse(w, &relay.Problem{Status: http.StatusTooManyRequests, Message: err.Error(), RetryAfter: exhausted.Wait})
		return
	}
	// Whatever happens, the estimate is replaced.
	var used relay.Used
	failure := errors.New("the gateway has failed")
	defer func() {
		work := ticket.Close(used)
		g.budget.Close(entry, work)
		result := outcome(failure)
		g.numbers.ended(team, batch, result, begun, used, ticket, work)
		g.log.Info("an answer has ended", "team", team.Name, "batch", batch, "session", session[:12], "result", result,
			"prompt", used.Prompt, "cached", used.Cached, "written", used.Written, "counts", int(work), "servers_lost", ticket.Lost(),
			"waited_ms", ticket.Waited().Milliseconds(), "took_ms", time.Since(begun).Milliseconds())
	}()
	used, failure = g.relay.Answer(r.Context(), w, q, ticket)
}

func refuse(w http.ResponseWriter, err error) {
	var p *relay.Problem
	if !errors.As(err, &p) {
		p = &relay.Problem{Status: http.StatusInternalServerError, Message: err.Error()}
	}
	// If the client has left, nobody is there to be told.
	_ = p.Write(w)
}

func (g *Gateway) team(r *http.Request) (Team, bool) {
	key, found := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
	if !found {
		return Team{}, false
	}
	team, found := g.teams[hash([]byte(key))]
	return team, found
}

// batch reports whether a request belongs to a batch job. A request can say so itself with the service tier that OpenAI
// has for work without a hurry.
func batch(team Team, q *relay.Request) bool {
	var tier string
	return team.Batch || json.Unmarshal(q.Field("service_tier"), &tier) == nil && tier == "flex"
}

// session returns a name for the conversation that a request belongs to. If the client does not give one, it is the
// beginning of the conversation, because only its end changes.
func session(r *http.Request, q *relay.Request) string {
	if id := r.Header.Get("X-Session-ID"); id != "" {
		return hash([]byte(id))
	}
	for _, name := range []string{"session_id", "prompt_cache_key"} {
		var id string
		if json.Unmarshal(q.Field(name), &id) == nil && id != "" {
			return hash([]byte(id))
		}
	}
	parts := [][]byte{q.Field("tools")}
	var messages []json.RawMessage
	// If these are no messages, the server will say so.
	_ = json.Unmarshal(q.Field("messages"), &messages)
	for _, message := range messages {
		parts = append(parts, message)
		var from struct{ Role string }
		if json.Unmarshal(message, &from) == nil && from.Role == "user" {
			break
		}
	}
	return hash(parts...)
}

func hash(parts ...[]byte) string {
	h := sha256.New()
	for _, part := range parts {
		h.Write(part)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// Run checks the servers and keeps the budgets in Redis complete, until the context ends.
func (g *Gateway) Run(ctx context.Context) {
	var group sync.WaitGroup
	if g.shared != nil {
		group.Go(func() {
			g.shared.Run(ctx)
			g.shared.Settle()
		})
	}
	for _, server := range g.servers {
		group.Go(func() { g.watch(ctx, server) })
	}
	group.Go(func() {
		for sleep(ctx, sessionLife/10, nil) {
			g.dispatch.Forget(time.Now().Add(-sessionLife))
		}
	})
	group.Wait()
}

func (g *Gateway) watch(ctx context.Context, server string) {
	for before := false; ; {
		healthy := g.healthy(ctx, server)
		if ctx.Err() != nil {
			return
		}
		if healthy != before {
			g.log.Info("the state of a server has changed", "server", server, "healthy", healthy)
		}
		before = healthy
		g.dispatch.Check(server, healthy)
		if !sleep(ctx, g.every, g.doubts[server]) {
			return
		}
	}
}

func (g *Gateway) healthy(ctx context.Context, server string) bool {
	ctx, cancel := context.WithTimeout(ctx, checkLimit)
	defer cancel()
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, server+"/health", nil)
	if err != nil {
		return false
	}
	response, err := checks.Do(request)
	if err != nil {
		return false
	}
	response.Body.Close()
	return response.StatusCode == http.StatusOK
}

// doubt asks for a check of a server at once.
func (g *Gateway) doubt(server string) {
	select {
	case g.doubts[server] <- struct{}{}:
	default:
	}
}

// sleep waits for a time or until somebody wakes it. It returns false if the context has ended.
func sleep(ctx context.Context, d time.Duration, wake <-chan struct{}) bool {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-timer.C:
	case <-wake:
	}
	return true
}
