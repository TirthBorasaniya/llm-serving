package redis_test

import (
	"fmt"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/TirthBorasaniya/llm-serving/internal/redis"
	"github.com/TirthBorasaniya/llm-serving/internal/redis/redistest"
)

func client(t *testing.T, s *redistest.Server) *redis.Client {
	t.Helper()
	c, err := redis.New(s.URL+"/0", s.Password, 2*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// name returns a key that no other test has used, also not in an earlier run.
func name(t *testing.T) string { return fmt.Sprintf("test:%s:%d", t.Name(), time.Now().UnixNano()) }

func TestCommands(t *testing.T) {
	s := redistest.Start(t)
	c, key := client(t, s), name(t)
	got, err := c.Do([]string{"PING"}, []string{"GET", key}, []string{"INCRBYFLOAT", key, "2.5"}, []string{"INCRBYFLOAT", key, "-1"}, []string{"EXPIRE", key, "100"}, []string{"GET", key}, []string{"TTL", key})
	want := []any{"PONG", nil, "2.5", "1.5", int64(1), "1.5", int64(100)}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("got %#v, %v, want %#v", got, err, want)
	}
	// An error of one command is no reason to give the connection up.
	if _, err := c.Do([]string{"INCRBYFLOAT", key, "much"}); err == nil || !strings.Contains(err.Error(), "not a valid float") {
		t.Errorf("got the error %v", err)
	}
	if got, err := c.Do([]string{"GET", key}); err != nil || got[0] != "1.5" {
		t.Errorf("after an error, got %v, %v", got, err)
	}
}

func TestWrongPassword(t *testing.T) {
	s := redistest.Start(t)
	for password, want := range map[string]string{"": "NOAUTH", "wrong": "WRONGPASS"} {
		c, err := redis.New(s.URL, password, 2*time.Second)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := c.Do([]string{"PING"}); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("with the password %q, got the error %v", password, err)
		}
	}
}

func TestAddresses(t *testing.T) {
	for address, ok := range map[string]bool{
		"redis://localhost": true, "redis://localhost:1/3": true, "redis://user@host": true,
		"localhost:6379": false, "http://localhost": false, "redis://": false, "redis://host/x": false, "redis://:geheim@host": false,
	} {
		_, err := redis.New(address, "", time.Second)
		if (err == nil) != ok {
			t.Errorf("%s: %v", address, err)
		}
		if err != nil && strings.Contains(err.Error(), "geheim") {
			t.Errorf("the error shows the password: %v", err)
		}
	}
}

func TestManyAtOnce(t *testing.T) {
	s := redistest.Start(t)
	c, key := client(t, s), name(t)
	var group sync.WaitGroup
	for range 40 {
		group.Go(func() {
			for range 25 {
				if _, err := c.Do([]string{"INCRBYFLOAT", key, "1"}, []string{"EXPIRE", key, "60"}); err != nil {
					t.Error(err)
				}
			}
		})
	}
	group.Wait()
	if got, err := c.Do([]string{"GET", key}); err != nil || got[0] != "1000" {
		t.Errorf("got %v, %v, want 1000", got, err)
	}
}

func TestServerStopsAndStarts(t *testing.T) {
	s := redistest.Start(t)
	c, key := client(t, s), name(t)
	if _, err := c.Do([]string{"INCRBYFLOAT", key, "7"}); err != nil {
		t.Fatal(err)
	}
	s.Down()
	if _, err := c.Do([]string{"GET", key}); err == nil {
		t.Error("there is no error although the server is down")
	}
	s.Up()
	// The connection from before is dead, and the client has to notice that before it uses it.
	time.Sleep(1100 * time.Millisecond)
	if got, err := c.Do([]string{"GET", key}); err != nil || got[0] != "7" {
		t.Errorf("after a restart, got %v, %v, want 7", got, err)
	}
}
