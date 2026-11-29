//go:build linux

package processcontrol

import (
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"
	"sync"
	"syscall"
)

const (
	unixCardSharedSuffix = ".shared"
	unixCardSharedMark   = "shared"
	unixCardFileMode     = 0o600
	unixCardWakeSuffix   = ".part.wake"
)

// CardShared reports whether the machine marks the card named as shared between runs (ShareCard).
func CardShared(name string) (bool, error) {
	path, err := unixLockPath(name, unixCardSharedSuffix)
	if err != nil {
		return false, err
	}
	held, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	return err == nil && string(held) == unixCardSharedMark, err
}

// ShareCard marks the card named as shared between runs that state a claim, or as one run's at a time.
func ShareCard(name string, shared bool) error {
	path, err := unixLockPath(name, unixCardSharedSuffix)
	if err != nil {
		return err
	}
	mark := ""
	if shared {
		mark = unixCardSharedMark
	}
	return os.WriteFile(path, []byte(mark), unixCardFileMode)
}

func unixRefusalPath(name string, holder uint32) (string, error) {
	return unixLockPath(name, ".refused."+strconv.FormatUint(uint64(holder), 10))
}

func openRefusals(name string) (refused func() (bool, error), closed func() error, err error) {
	path, err := unixRefusalPath(name, uint32(os.Getpid()))
	if err != nil {
		return nil, nil, err
	}
	_ = os.Remove(path)
	refused = func() (bool, error) {
		err := os.Remove(path)
		if errors.Is(err, os.ErrNotExist) {
			return false, nil
		}
		if err != nil {
			return false, fmt.Errorf("processcontrol: read the refusals of the card %q: %w", name, err)
		}
		return true, nil
	}
	closed = func() error {
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		return nil
	}
	return refused, closed, nil
}

func sayRefused(name string, holder uint32) {
	path, err := unixRefusalPath(name, holder)
	if err != nil {
		return
	}
	_ = os.WriteFile(path, []byte("1"), unixCardFileMode)
}

type unixPartsHolder struct {
	name  string
	files []*os.File
	count int
}

func (h *unixPartsHolder) takeFree(want int) error {
	for part := range cardUnits {
		if h.count >= want {
			return nil
		}
		if h.files[part] != nil {
			continue
		}
		path, err := unixLockPath(h.name, ".part."+strconv.Itoa(part))
		if err != nil {
			return err
		}
		f, err := openFlockFile(path)
		if err != nil {
			return fmt.Errorf("processcontrol: open part %d of card %q: %w", part, h.name, err)
		}
		if err := flockRetry(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
			_ = f.Close()
			if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
				continue
			}
			return fmt.Errorf("processcontrol: lock part %d of card %q: %w", part, h.name, err)
		}
		h.files[part] = f
		h.count++
	}
	return nil
}

func (h *unixPartsHolder) wakeWaiters() {
	if path, err := unixLockPath(h.name, unixCardWakeSuffix); err == nil {
		_ = os.WriteFile(path, []byte("1"), 0o666)
	}
}

func (h *unixPartsHolder) giveBack(kept []bool) error {
	var failed error
	released := false
	for part, f := range h.files {
		if f == nil || (kept != nil && kept[part]) {
			continue
		}
		failed = errors.Join(failed, syscall.Flock(int(f.Fd()), syscall.LOCK_UN), f.Close())
		h.files[part] = nil
		h.count--
		released = true
	}
	if released {
		h.wakeWaiters()
	}
	return failed
}

func (h *unixPartsHolder) take(need int, output io.Writer) error {
	if err := h.takeFree(need); err != nil {
		return err
	}
	if h.count >= need {
		return nil
	}
	unmark, err := markTurnWaiter(h.name)
	if err != nil {
		return err
	}
	defer func() { _ = unmark() }()
	fmt.Fprintf(output, "%s waits for %d of the %d parts of the card %s, of which %d are free: runs that share it hold the rest\n",
		processLabel(uint32(os.Getpid())), need, cardUnits, h.name, h.count)
	wakePath, err := unixLockPath(h.name, unixCardWakeSuffix)
	if err != nil {
		return err
	}
	if wakeFile, openErr := openFlockFile(wakePath); openErr != nil {
		return fmt.Errorf("processcontrol: open wake file of card %q: %w", h.name, openErr)
	} else {
		_ = wakeFile.Close()
	}
	fd, err := syscall.InotifyInit1(syscall.IN_CLOEXEC)
	if err != nil {
		return fmt.Errorf("processcontrol: watch parts of card %q: %w", h.name, err)
	}
	defer syscall.Close(fd)
	if _, err := syscall.InotifyAddWatch(fd, wakePath, syscall.IN_MODIFY|syscall.IN_ATTRIB); err != nil {
		return fmt.Errorf("processcontrol: watch parts of card %q: %w", h.name, err)
	}
	buf := make([]byte, 4096)
	for {
		if err := h.takeFree(need); err != nil {
			return err
		}
		if h.count >= need {
			return nil
		}
		if _, readErr := syscall.Read(fd, buf); readErr != nil && !errors.Is(readErr, syscall.EINTR) {
			return fmt.Errorf("processcontrol: wait for parts of card %q: %w", h.name, readErr)
		}
	}
}

func holdCardParts(name string, need int, output io.Writer) (*cardParts, error) {
	parts := &cardParts{asks: make(chan cardAsk), leaving: make(chan struct{})}
	entered, left := make(chan error, 1), make(chan error, 1)
	go func() {
		holder := &unixPartsHolder{name: name, files: make([]*os.File, cardUnits)}
		if err := holder.take(need, output); err != nil {
			entered <- errors.Join(err, holder.giveBack(nil))
			return
		}
		entered <- nil
		for {
			select {
			case ask := <-parts.asks:
				before := make([]bool, cardUnits)
				for i, f := range holder.files {
					before[i] = f != nil
				}
				err := holder.takeFree(ask.want)
				if err == nil && holder.count < ask.want {
					err = holder.giveBack(slices.Clone(before))
				}
				ask.answer <- cardAnswer{held: holder.count, err: err}
			case <-parts.leaving:
				left <- holder.giveBack(nil)
				return
			}
		}
	}()
	if err := <-entered; err != nil {
		return nil, err
	}
	parts.release = sync.OnceValue(func() error { close(parts.leaving); return <-left })
	return parts, nil
}
