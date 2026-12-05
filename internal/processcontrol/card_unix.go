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

const unixCardFileMode = 0o600

func unixRefusalPath(name string, holder uint32) (string, error) {
	return unixLockPath(name, unixRefusedToken+strconv.FormatUint(uint64(holder), 10))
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

func (h *unixPartsHolder) takeFree(want int) (busy int, err error) {
	busy = -1
	for part := range cardUnits {
		if h.count >= want {
			return -1, nil
		}
		if h.files[part] != nil {
			continue
		}
		path, err := unixLockPath(h.name, unixPartToken+strconv.Itoa(part))
		if err != nil {
			return -1, err
		}
		f, err := openFlockFile(path)
		if err != nil {
			return -1, fmt.Errorf("processcontrol: open part %d of card %q: %w", part, h.name, err)
		}
		if err := flockRetry(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
			_ = f.Close()
			if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
				if busy < 0 {
					busy = part
				}
				continue
			}
			return -1, fmt.Errorf("processcontrol: lock part %d of card %q: %w", part, h.name, err)
		}
		h.files[part] = f
		h.count++
	}
	return busy, nil
}

func (h *unixPartsHolder) giveBack(kept []bool) error {
	var failed error
	for part, f := range h.files {
		if f == nil || (kept != nil && kept[part]) {
			continue
		}
		failed = errors.Join(failed, syscall.Flock(int(f.Fd()), syscall.LOCK_UN), f.Close())
		h.files[part] = nil
		h.count--
	}
	return failed
}

func (h *unixPartsHolder) take(need int, output io.Writer) error {
	busy, err := h.takeFree(need)
	if err != nil {
		return err
	}
	if h.count >= need {
		return nil
	}
	free := h.count
	if err := h.giveBack(nil); err != nil {
		return err
	}
	unmark, err := markTurnWaiter(h.name)
	if err != nil {
		return err
	}
	defer func() { _ = unmark() }()
	fmt.Fprintf(output, "%s waits for %d of the %d parts of the card %s, of which %d are free: runs that share it hold the rest\n",
		processLabel(uint32(os.Getpid())), need, cardUnits, h.name, free)
	for {
		if busy < 0 {
			busy = 0
		}
		path, err := unixLockPath(h.name, unixPartToken+strconv.Itoa(busy))
		if err != nil {
			return err
		}
		f, err := openFlockFile(path)
		if err != nil {
			return fmt.Errorf("processcontrol: open part %d of card %q: %w", busy, h.name, err)
		}
		if err := flockRetry(int(f.Fd()), syscall.LOCK_EX); err != nil {
			_ = f.Close()
			return fmt.Errorf("processcontrol: wait for part %d of card %q: %w", busy, h.name, err)
		}
		h.files[busy] = f
		h.count = 1
		busy, err = h.takeFree(need)
		if err != nil {
			return err
		}
		if h.count >= need {
			return nil
		}
		if err := h.giveBack(nil); err != nil {
			return err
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
				_, err := holder.takeFree(ask.want)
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
