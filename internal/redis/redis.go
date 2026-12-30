// Package redis is a client for the few commands of Redis that the budgets need.
package redis

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"net"
	"net/url"
	"strconv"
	"strings"
	"time"
)

// connections is how many of them a Client opens at most. They are used for a moment only, so a few are enough for many.
const connections = 16

// Client sends commands to a Redis server. Many can use it at once.
type Client struct {
	address, user, password, database string
	timeout                           time.Duration
	pool                              chan *conn // nil is a connection that is not open
}

// Error is an error that Redis has reported.
type Error string

func (e Error) Error() string { return "redis: " + string(e) }

// New returns a Client for an address such as redis://localhost:6379/0. The password is not part of the address, because
// addresses end up in configurations and logs. timeout is for everything that one call of Do takes.
func New(address, password string, timeout time.Duration) (*Client, error) {
	u, err := url.Parse(address)
	if err != nil {
		// The error of Parse repeats the address, which can have a password in it after all.
		return nil, errors.New("the address of Redis is not a URL")
	}
	if u.Scheme != "redis" || u.Hostname() == "" {
		return nil, errors.New("the address of Redis has to look like redis://host:6379/0")
	}
	if _, found := u.User.Password(); found {
		return nil, errors.New("the address of Redis must not have a password in it")
	}
	c := &Client{address: u.Host, user: u.User.Username(), password: password, timeout: timeout, pool: make(chan *conn, connections)}
	for range connections {
		c.pool <- nil
	}
	if u.Port() == "" {
		c.address = net.JoinHostPort(u.Hostname(), "6379")
	}
	if c.database = strings.Trim(u.Path, "/"); c.database != "" {
		if _, err := strconv.Atoi(c.database); err != nil {
			return nil, errors.New("the database of Redis has to be a number")
		}
	}
	return c, nil
}

// Do sends commands in one go and returns their replies: strings, int64 numbers, or nil. If it fails, nobody knows which
// of the commands have been carried out.
func (c *Client) Do(commands ...[]string) ([]any, error) {
	deadline := time.Now().Add(c.timeout)
	var conn *conn
	select {
	case conn = <-c.pool:
	case <-time.After(c.timeout):
		return nil, errors.New("redis: all connections are busy")
	}
	conn, err := c.check(conn, deadline)
	if err != nil {
		c.pool <- nil
		return nil, err
	}
	replies, err := conn.do(deadline, commands...)
	if err != nil {
		conn.Close()
		c.pool <- nil
		return nil, err
	}
	c.pool <- conn
	for _, reply := range replies {
		if problem, bad := reply.(Error); bad {
			return nil, problem
		}
	}
	return replies, nil
}

// check returns a connection that works, either this one or a new one.
func (c *Client) check(conn *conn, deadline time.Time) (*conn, error) {
	if conn == nil {
		return c.dial(deadline)
	}
	if time.Since(conn.used) < time.Second {
		return conn, nil
	}
	// The server may have closed it in the meantime. A command that is sent then could be lost or not, so a harmless one
	// goes first.
	if _, err := conn.do(deadline, []string{"PING"}); err == nil {
		return conn, nil
	}
	conn.Close()
	return c.dial(deadline)
}

func (c *Client) dial(deadline time.Time) (*conn, error) {
	raw, err := (&net.Dialer{Deadline: deadline}).Dial("tcp", c.address)
	if err != nil {
		return nil, err
	}
	conn := &conn{Conn: raw, r: bufio.NewReader(raw)}
	var hello [][]string
	switch {
	case c.password != "" && c.user != "":
		hello = append(hello, []string{"AUTH", c.user, c.password})
	case c.password != "":
		hello = append(hello, []string{"AUTH", c.password})
	}
	if c.database != "" && c.database != "0" {
		hello = append(hello, []string{"SELECT", c.database})
	}
	if len(hello) == 0 {
		return conn, nil
	}
	replies, err := conn.do(deadline, hello...)
	for _, reply := range replies {
		if problem, bad := reply.(Error); bad {
			err = problem
		}
	}
	if err != nil {
		conn.Close()
		return nil, err
	}
	return conn, nil
}

type conn struct {
	net.Conn
	r    *bufio.Reader
	used time.Time
}

func (c *conn) do(deadline time.Time, commands ...[]string) ([]any, error) {
	if err := c.SetDeadline(deadline); err != nil {
		return nil, err
	}
	var b strings.Builder
	for _, command := range commands {
		fmt.Fprintf(&b, "*%d\r\n", len(command))
		for _, word := range command {
			fmt.Fprintf(&b, "$%d\r\n%s\r\n", len(word), word)
		}
	}
	if _, err := io.WriteString(c, b.String()); err != nil {
		return nil, err
	}
	replies := make([]any, 0, len(commands))
	for range commands {
		reply, err := c.read()
		if err != nil {
			return replies, err
		}
		replies = append(replies, reply)
	}
	c.used = time.Now()
	return replies, nil
}

func (c *conn) read() (any, error) {
	line, err := c.r.ReadString('\n')
	if err != nil {
		return nil, err
	}
	line = strings.TrimSuffix(line, "\r\n")
	if line == "" {
		return nil, errors.New("redis: an empty reply")
	}
	switch kind, rest := line[0], line[1:]; kind {
	case '+':
		return rest, nil
	case '-':
		return Error(rest), nil
	case ':':
		return strconv.ParseInt(rest, 10, 64)
	case '$':
		size, err := strconv.Atoi(rest)
		if err != nil || size > 1<<20 {
			return nil, fmt.Errorf("redis: a reply of the size %q", rest)
		}
		if size < 0 {
			return nil, nil
		}
		text := make([]byte, size+2)
		if _, err := io.ReadFull(c.r, text); err != nil {
			return nil, err
		}
		return string(text[:size]), nil
	}
	return nil, fmt.Errorf("redis: a reply that begins with %q", line[0])
}
