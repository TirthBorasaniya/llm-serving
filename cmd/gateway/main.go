// Command gateway stands between coding agents and the vLLM servers of a company.
//
//	gateway -config gateway.json
//	gateway -new-key
//
// The password of Redis, if it has one, comes from the environment variable REDIS_PASSWORD.
package main

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"sync"
	"syscall"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/gateway"
)

func main() {
	config := flag.String("config", "gateway.json", "file with the configuration")
	newKey := flag.Bool("new-key", false, "print a new key for a team, and the hash of it for the configuration")
	flag.Parse()
	if *newKey {
		key := "sk-" + rand.Text() + rand.Text()
		fmt.Printf("key         %s\nkey_sha256  %x\n", key, sha256.Sum256([]byte(key)))
		return
	}
	log := slog.New(slog.NewJSONHandler(os.Stderr, nil))
	if err := run(*config, log); err != nil {
		log.Error("the gateway has ended", "error", err)
		os.Exit(1)
	}
}

func run(path string, log *slog.Logger) error {
	config, err := gateway.Load(path)
	if err != nil {
		return err
	}
	config.RedisPassword = os.Getenv("REDIS_PASSWORD")
	g, err := gateway.New(config, log)
	if err != nil {
		return err
	}
	// The checks go on until the last answer has ended.
	background, stopBackground := context.WithCancel(context.Background())
	var group sync.WaitGroup
	group.Go(func() { g.Run(background) })
	defer func() {
		stopBackground()
		group.Wait()
	}()

	server := &http.Server{Addr: config.Listen, Handler: g, ReadHeaderTimeout: 10 * time.Second}
	stopped, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	ended := make(chan error, 2)
	go func() { ended <- server.ListenAndServe() }()
	if config.Metrics != "" {
		numbers := &http.Server{Addr: config.Metrics, Handler: g.Metrics(), ReadHeaderTimeout: 10 * time.Second}
		go func() { ended <- numbers.ListenAndServe() }()
		defer numbers.Close()
	}
	log.Info("the gateway is ready", "listen", config.Listen, "servers", config.Servers)
	select {
	case err := <-ended:
		return err
	case <-stopped.Done():
	}
	// Running and waiting requests still get their answers.
	log.Info("the gateway takes no new requests")
	limit, cancel := context.WithTimeout(context.Background(), config.Limits.Stop.Duration())
	defer cancel()
	if err := server.Shutdown(limit); err != nil {
		return errors.Join(errors.New("some answers were not complete in time"), err, server.Close())
	}
	return nil
}
