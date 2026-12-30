// Package redistest gives tests a Redis server that can stop and start again.
//
// Usually that is a fake in this process, which knows a few commands. If TEST_REDIS has the address of a real server,
// the tests use that one. Its container is in TEST_REDIS_CONTAINER, and its password in TEST_REDIS_PASSWORD.
package redistest

import (
	"bufio"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

// Server is a Redis server.
type Server struct {
	URL      string
	Password string
	t        testing.TB
	docker   string // the container of a real one

	address  string
	mu       sync.Mutex
	listener net.Listener
	open     map[net.Conn]bool
	data     map[string]string
	expires  map[string]time.Time
}

// Start returns a server that ends with the test. It can have data of other tests.
func Start(t testing.TB) *Server {
	t.Helper()
	if address := os.Getenv("TEST_REDIS"); address != "" {
		return &Server{
			URL: "redis://" + address, Password: os.Getenv("TEST_REDIS_PASSWORD"),
			t: t, docker: os.Getenv("TEST_REDIS_CONTAINER"), address: address,
		}
	}
	s := &Server{Password: "secret", t: t, address: "127.0.0.1:0", open: map[net.Conn]bool{}, data: map[string]string{}, expires: map[string]time.Time{}}
	s.Up()
	s.URL = "redis://" + s.address
	t.Cleanup(s.Down)
	return s
}

// Down stops the server. It keeps its data, as a real one does with --appendonly yes.
func (s *Server) Down() {
	if s.docker != "" {
		s.command("stop")
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.listener == nil {
		return
	}
	s.listener.Close()
	s.listener = nil
	for c := range s.open {
		c.Close()
	}
}

// Up starts the server again, at the same address.
func (s *Server) Up() {
	if s.docker != "" {
		s.command("start")
		for range 200 {
			if c, err := net.DialTimeout("tcp", s.address, time.Second); err == nil {
				// Docker accepts connections before Redis does.
				_ = c.SetDeadline(time.Now().Add(time.Second))
				fmt.Fprint(c, "PING\r\n")
				reply, _ := bufio.NewReader(c).ReadString('\n')
				c.Close()
				if strings.HasPrefix(reply, "+PONG") || strings.HasPrefix(reply, "-NOAUTH") {
					return
				}
			}
			time.Sleep(50 * time.Millisecond)
		}
		s.t.Fatal("the container does not answer")
	}
	listener, err := net.Listen("tcp", s.address)
	if err != nil {
		s.t.Fatal(err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.listener, s.address = listener, listener.Addr().String()
	go func() {
		for {
			c, err := listener.Accept()
			if err != nil {
				return
			}
			s.mu.Lock()
			s.open[c] = true
			s.mu.Unlock()
			go s.serve(c)
		}
	}()
}

func (s *Server) command(what string) {
	s.t.Helper()
	if out, err := exec.Command("docker", what, s.docker).CombinedOutput(); err != nil {
		s.t.Fatalf("docker %s: %v\n%s", what, err, out)
	}
}

func (s *Server) serve(c net.Conn) {
	defer func() {
		c.Close()
		s.mu.Lock()
		delete(s.open, c)
		s.mu.Unlock()
	}()
	r, known := bufio.NewReader(c), false
	for {
		words, err := read(r)
		if err != nil {
			return
		}
		reply := "-NOAUTH Authentication required."
		switch command := strings.ToUpper(words[0]); {
		case command == "AUTH":
			reply = "-WRONGPASS invalid username-password pair or user is disabled."
			if words[len(words)-1] == s.Password {
				reply, known = "+OK", true
			}
		case known:
			reply = s.run(command, words[1:])
		}
		if _, err := io.WriteString(c, reply+"\r\n"); err != nil {
			return
		}
	}
}

func (s *Server) run(command string, words []string) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	switch {
	case command == "PING":
		return "+PONG"
	case command == "SELECT" && len(words) == 1:
		return "+OK"
	case command == "GET" && len(words) == 1:
		value, found := s.data[words[0]]
		if !found {
			return "$-1"
		}
		return fmt.Sprintf("$%d\r\n%s", len(value), value)
	case command == "INCRBYFLOAT" && len(words) == 2:
		before := 0.0
		if value, found := s.data[words[0]]; found {
			var err error
			if before, err = strconv.ParseFloat(value, 64); err != nil {
				return "-ERR value is not a valid float"
			}
		}
		change, err := strconv.ParseFloat(words[1], 64)
		if err != nil {
			return "-ERR value is not a valid float"
		}
		value := strconv.FormatFloat(before+change, 'f', -1, 64)
		s.data[words[0]] = value
		return fmt.Sprintf("$%d\r\n%s", len(value), value)
	case command == "EXPIRE" && len(words) == 2:
		seconds, err := strconv.Atoi(words[1])
		if err != nil {
			return "-ERR value is not an integer or out of range"
		}
		s.expires[words[0]] = time.Now().Add(time.Duration(seconds) * time.Second)
		return ":1"
	case command == "TTL" && len(words) == 1:
		return fmt.Sprintf(":%d", int(time.Until(s.expires[words[0]]).Seconds()+0.5))
	}
	return fmt.Sprintf("-ERR unknown command '%s' or wrong number of arguments", command)
}

func read(r *bufio.Reader) ([]string, error) {
	number := func(kind byte) (int, error) {
		line, err := r.ReadString('\n')
		if err != nil {
			return 0, err
		}
		if line[0] != kind {
			return 0, fmt.Errorf("got %q", line)
		}
		return strconv.Atoi(strings.TrimSpace(line[1:]))
	}
	count, err := number('*')
	if err != nil {
		return nil, err
	}
	words := make([]string, count)
	for i := range words {
		size, err := number('$')
		if err != nil {
			return nil, err
		}
		word := make([]byte, size+2)
		if _, err := io.ReadFull(r, word); err != nil {
			return nil, err
		}
		words[i] = string(word[:size])
	}
	return words, nil
}
