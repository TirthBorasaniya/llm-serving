package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// server is a model server that this program has started.
type server struct {
	url  string
	log  string
	cmd  *exec.Cmd
	exit chan struct{} // closed when the process has ended
}

// start runs a command in a process group of its own, so that everything it starts can be killed at once. The server gets
// a port that nobody else uses, because another one would answer in its place.
func start(command, name, folder string) (*server, error) {
	free, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, err
	}
	port := free.Addr().(*net.TCPAddr).Port
	free.Close()
	s := &server{
		url:  fmt.Sprintf("http://127.0.0.1:%d", port),
		log:  filepath.Join(folder, name+".log"),
		exit: make(chan struct{}),
	}
	output, err := os.Create(s.log)
	if err != nil {
		return nil, err
	}
	defer output.Close()
	words := append(strings.Fields(command), "--port", strconv.Itoa(port))
	s.cmd = exec.Command(words[0], words[1:]...)
	s.cmd.Stdout, s.cmd.Stderr = output, output
	s.cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := s.cmd.Start(); err != nil {
		return nil, err
	}
	go func() {
		// How it ended does not matter. Nobody has asked it to end, or it was killed.
		_ = s.cmd.Wait()
		close(s.exit)
	}()
	return s, nil
}

// ready waits until the server answers.
func (s *server) ready(ctx context.Context) error {
	begun := time.Now()
	for tick := 0; ; tick++ {
		response, err := http.Get(s.url + "/health")
		if err == nil {
			response.Body.Close()
			if response.StatusCode == http.StatusOK {
				log.Printf("%s is ready after %.0f seconds", s.url, time.Since(begun).Seconds())
				return nil
			}
		}
		if tick%60 == 59 {
			log.Printf("waiting for %s: %s", s.url, s.lastLines(1))
		}
		select {
		case <-s.exit:
			return fmt.Errorf("%s has ended:\n%s", s.url, s.lastLines(40))
		case <-ctx.Done():
			return fmt.Errorf("%s is not ready: %w\n%s", s.url, context.Cause(ctx), s.lastLines(40))
		case <-time.After(time.Second):
		}
	}
}

func (s *server) lastLines(count int) string {
	data, err := os.ReadFile(s.log)
	if err != nil {
		return err.Error()
	}
	lines := bytes.Split(bytes.TrimSpace(data), []byte("\n"))
	return string(bytes.Join(lines[max(len(lines)-count, 0):], []byte("\n")))
}

// kill ends all processes of the server at once, without a chance to finish anything.
func (s *server) kill() error {
	return syscall.Kill(-s.cmd.Process.Pid, syscall.SIGKILL)
}

// stop asks the server to end, and kills it if it does not.
func (s *server) stop() {
	if err := syscall.Kill(-s.cmd.Process.Pid, syscall.SIGTERM); errors.Is(err, syscall.ESRCH) {
		return
	}
	select {
	case <-s.exit:
	case <-time.After(15 * time.Second):
	}
	// Processes that are left have lost their parent. If there are none, this fails, as it should.
	_ = s.kill()
}
