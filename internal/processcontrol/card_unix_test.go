//go:build linux

package processcontrol

import (
	"fmt"
	"os"
	"strconv"
	"sync"
	"syscall"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

type signalWriter struct {
	once sync.Once
	ch   chan struct{}
}

func newSignalWriter() *signalWriter {
	return &signalWriter{ch: make(chan struct{})}
}

func (w *signalWriter) Write(p []byte) (int, error) {
	w.once.Do(func() { close(w.ch) })
	return len(p), nil
}

// TestCardWaiterWakesAfterKilledHolder verifies SQA-604: when a holder's part
// flocks are released by the kernel without writing any wake file (as when a
// holder dies or is killed with SIGKILL), a waiter blocked in holdCardParts
// acquires the parts promptly instead of blocking forever.
func TestCardWaiterWakesAfterKilledHolder(t *testing.T) {
	t.Parallel()
	card := fmt.Sprintf("test-card-dead-holder-%d-%d", os.Getpid(), time.Now().UnixNano())

	// Lock 5 parts directly via flock (simulating a holder that dies without calling giveBack).
	held := make([]*os.File, 5)
	for i := range held {
		path := testcheck.Must(unixLockPath(card, ".part."+strconv.Itoa(i)))(t)
		f := testcheck.Must(openFlockFile(path))(t)
		testcheck.NoError(t, flockRetry(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB))
		held[i] = f
	}
	t.Cleanup(func() {
		for _, f := range held {
			if f != nil {
				_ = f.Close()
			}
		}
	})

	waiting := newSignalWriter()
	acquired := make(chan error, 1)
	go func() {
		parts, err := holdCardParts(card, cardUnits, waiting)
		if err == nil {
			err = parts.release()
		}
		acquired <- err
	}()

	// Wait until the waiter announces it entered its wait loop, then close the
	// raw fds directly (no wake file written) and confirm it acquires all parts.
	<-waiting.ch
	for i, f := range held {
		testcheck.NoError(t, f.Close())
		held[i] = nil
	}
	testcheck.NoError(t, <-acquired)
}

// TestTwoCardWaitersDoNotDeadlock verifies SQA-604: waiters do not retain
// partial part locks while waiting, so two waiters whose combined demand
// exceeds free parts cannot deadlock each other.
func TestTwoCardWaitersDoNotDeadlock(t *testing.T) {
	t.Parallel()
	card := fmt.Sprintf("test-card-two-waiters-%d-%d", os.Getpid(), time.Now().UnixNano())

	// Hold 20 parts so only 28 are free; two waiters each want 30 (30+30 > 28).
	initial := testcheck.Must(holdCardParts(card, 20, newSignalWriter()))(t)
	waits := []*signalWriter{newSignalWriter(), newSignalWriter()}
	done := make(chan error, 2)
	for i := range 2 {
		go func(w *signalWriter) {
			parts, err := holdCardParts(card, 30, w)
			if err != nil {
				done <- err
				return
			}
			done <- parts.release()
		}(waits[i])
	}

	<-waits[0].ch
	<-waits[1].ch
	testcheck.NoError(t, initial.release())
	for range 2 {
		testcheck.NoError(t, <-done)
	}
}
