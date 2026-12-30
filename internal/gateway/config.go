package gateway

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/redis"
)

// Config is the configuration of a gateway.
type Config struct {
	Listen  string   `json:"listen"`
	Metrics string   `json:"metrics_listen"` // no metrics if it is missing
	Servers []string `json:"servers"`        // base URLs
	Teams   []Team   `json:"teams"`
	// Gateways is how many gateways share the servers. Each one uses its part of the room, because it does not know what
	// the others do.
	Gateways int `json:"gateways"`
	// Redis has the budgets, such as redis://redis:6379/0. Without it, they are in memory. The password comes separately.
	Redis         string `json:"redis"`
	RedisPassword string `json:"-"`
	// Server is what one vLLM server can do. All of them are the same.
	Server struct {
		Answers int     `json:"answers"`                // that it writes at the same time
		Tokens  int     `json:"tokens"`                 // that fit into its cache
		Speed   float64 `json:"read_tokens_per_second"` // of a prompt
	} `json:"server"`
	// Count is what a token counts, compared with a token of a prompt that has to be read.
	Count struct {
		Cached  float64 `json:"cached"`
		Written float64 `json:"written"`
	} `json:"count"`
	Limits struct {
		Wait      Seconds `json:"wait_seconds"`       // for a server
		BatchWait Seconds `json:"batch_wait_seconds"` // the same for batch jobs
		Waiting   int     `json:"waiting_per_team"`   // new requests at the same time, and as many of batch jobs
		Servers   int     `json:"servers_per_answer"` // that can fail
		Start     Seconds `json:"start_seconds"`      // until a server has begun to answer
		Quiet     Seconds `json:"quiet_seconds"`      // of a server within an answer
		Stop      Seconds `json:"stop_seconds"`       // for running answers when the gateway ends
	} `json:"limits"`
}

// Team is who sends requests. The configuration has only the hash of its key.
type Team struct {
	Name        string  `json:"name"`
	KeySHA256   string  `json:"key_sha256"`
	Weight      float64 `json:"weight"`       // of its share, 1 if it is missing
	DailyTokens float64 `json:"daily_tokens"` // no limit if it is missing
	Batch       bool    `json:"batch"`        // all of its requests belong to batch jobs
}

// Seconds is a time in a configuration.
type Seconds float64

// Duration returns the time.
func (s Seconds) Duration() time.Duration { return time.Duration(float64(s) * float64(time.Second)) }

// Load reads a configuration. What is missing gets a usual value.
func Load(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	c, err := parse(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return c, nil
}

func parse(data []byte) (*Config, error) {
	c := &Config{Listen: ":8080", Gateways: 1}
	// An H200 with a model of 30 GB has room for about a million tokens. How fast it reads and writes was measured with
	// another model of that size, or published by others, so these numbers should be replaced by measured ones.
	c.Server.Answers, c.Server.Tokens, c.Server.Speed = 32, 1_000_000, 28_000
	c.Count.Cached, c.Count.Written = 0.05, 7.5
	c.Limits.Wait, c.Limits.BatchWait, c.Limits.Waiting, c.Limits.Servers = 60, 600, 200, 3
	c.Limits.Start, c.Limits.Quiet, c.Limits.Stop = 120, 15, 120
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(c); err != nil {
		return nil, err
	}
	return c, c.check()
}

func (c *Config) check() error {
	var problems []error
	require := func(ok bool, format string, values ...any) {
		if !ok {
			problems = append(problems, fmt.Errorf(format, values...))
		}
	}
	require(len(c.Servers) > 0, "there are no servers")
	seen := map[string]bool{}
	for i, server := range c.Servers {
		c.Servers[i] = strings.TrimRight(server, "/")
		u, err := url.Parse(server)
		require(err == nil && (u.Scheme == "http" || u.Scheme == "https") && u.Host != "", "%q is not the URL of a server", server)
		require(!seen[c.Servers[i]], "the server %s is there twice", c.Servers[i])
		seen[c.Servers[i]] = true
	}
	require(c.Gateways > 0, "gateways has to be positive")
	require(c.Gateways == 1 || c.Redis != "", "several gateways need redis, because they share the budgets")
	if c.Redis != "" {
		_, err := redis.New(c.Redis, "", redisLimit)
		require(err == nil, "%v", err)
	}
	require(len(c.Teams) > 0, "there are no teams")
	for i := range c.Teams {
		team := &c.Teams[i]
		if team.Weight == 0 {
			team.Weight = 1
		}
		hash, err := hex.DecodeString(team.KeySHA256)
		require(err == nil && len(hash) == 32, "team %q needs a key_sha256 with 64 hexadecimal digits", team.Name)
		require(team.Name != "" && !seen[team.Name] && !seen[team.KeySHA256], "team %q needs a name and a key of its own", team.Name)
		require(team.Weight > 0 && team.DailyTokens >= 0, "the numbers of team %q have to be positive", team.Name)
		seen[team.Name], seen[team.KeySHA256] = true, true
	}
	for name, value := range map[string]float64{
		"answers": float64(c.Server.Answers), "tokens": float64(c.Server.Tokens), "read_tokens_per_second": c.Server.Speed,
		"wait_seconds": float64(c.Limits.Wait), "batch_wait_seconds": float64(c.Limits.BatchWait), "waiting_per_team": float64(c.Limits.Waiting), "servers_per_answer": float64(c.Limits.Servers),
		"start_seconds": float64(c.Limits.Start), "quiet_seconds": float64(c.Limits.Quiet), "stop_seconds": float64(c.Limits.Stop),
	} {
		require(value > 0, "%s has to be positive", name)
	}
	// Without a price for them, tokens in the cache could fill a server for free.
	require(c.Count.Cached > 0 && c.Count.Written > 0, "cached and written tokens have to count something")
	return errors.Join(problems...)
}
