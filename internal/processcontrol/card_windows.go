//go:build windows

package processcontrol

import (
	"errors"
	"fmt"
	"io"
	"os"
	"runtime"
	"slices"
	"strconv"
	"sync"
	"syscall"
	"unsafe"
)

var procWaitResourceMutexes = kernel32.NewProc("WaitForMultipleObjects")

// Win32 WAIT_ABANDONED_0 and WAIT_FAILED of a wait on several objects.
const (
	cardWaitAbandoned = 0x80
	cardWaitFailed    = 0xFFFFFFFF
)

// A card's file beside its turn's own that says whether the machine shares the card, what it holds where it does,
// and the mode it is written with.
const (
	cardSharedFile     = ".shared"
	cardSharedMark     = "shared"
	cardSharedFileMode = 0o600
)

// CardShared says whether the machine marks the card named as shared between runs (ShareCard). Every program reads
// the one mark alike, from no setting of its own, so no two of them take the card at odds: where it is absent a claim
// counts for nothing and every taker holds the whole card.
func CardShared(name string) (bool, error) {
	path, err := turnFile(name, cardSharedFile)
	if err != nil {
		return false, err
	}
	held, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	return err == nil && string(held) == cardSharedMark, err
}

// ShareCard marks the card named as shared between runs that state a claim, or as one run's at a time. It is set once
// every program that takes the card holds the code that shares it: one from before holds the card's turn and no part,
// and would run beside a share believing it had the card alone.
func ShareCard(name string, shared bool) error {
	path, err := turnFile(name, cardSharedFile)
	if err != nil {
		return err
	}
	mark := ""
	if shared {
		mark = cardSharedMark
	}
	return os.WriteFile(path, []byte(mark), cardSharedFileMode)
}

var (
	procCreateCardEvent = kernel32.NewProc("CreateEventW")
	procOpenCardEvent   = kernel32.NewProc("OpenEventW")
	procSetCardEvent    = kernel32.NewProc("SetEvent")
	procResetCardEvent  = kernel32.NewProc("ResetEvent")
)

// cardEventModify is the right to set an event of the system's (EVENT_MODIFY_STATE).
const cardEventModify = 0x0002

// refusalEvent names the event by which a process refused memory under the share of the card that holder holds says
// so to the holder.
func refusalEvent(name string, holder uint32) (*uint16, error) {
	return syscall.UTF16PtrFromString("Global\\" + resourceObjectName(name) + ".Refused." + strconv.FormatUint(uint64(holder), 10))
}

// openRefusals makes the event a share's holder reads its refusals from, unset: refused says whether a process under
// the share was refused memory since it was last asked, and closed gives the event up. The event is the system's, as
// the card's parts are, so it leaves nothing behind its holder.
func openRefusals(name string) (refused func() (bool, error), closed func() error, err error) {
	encoded, err := refusalEvent(name, uint32(os.Getpid()))
	if err != nil {
		return nil, nil, err
	}
	// An event that stays set until its reader unsets it, so a refusal said before the holder asks is read.
	handle, _, callErr := procCreateCardEvent.Call(0, 1, 0, uintptr(unsafe.Pointer(encoded)))
	if handle == 0 {
		return nil, nil, fmt.Errorf("processcontrol: open the refusals of the card %q: %w", name, callErr)
	}
	refused = func() (bool, error) {
		switch result, _, callErr := procWaitResourceMutex.Call(handle, 0); result {
		case 0:
			if ok, _, resetErr := procResetCardEvent.Call(handle); ok == 0 {
				return true, fmt.Errorf("processcontrol: unset the refusals of the card %q: %w", name, resetErr)
			}
			return true, nil
		case resourceWaitTimeout:
			return false, nil
		default:
			return false, fmt.Errorf("processcontrol: read the refusals of the card %q: %w", name, callErr)
		}
	}
	return refused, func() error { return syscall.CloseHandle(syscall.Handle(handle)) }, nil
}

// sayRefused says to the holder of a share of the card named that a process under it was refused memory. A holder
// that has gone reads nothing, and nothing is said to it.
func sayRefused(name string, holder uint32) {
	encoded, err := refusalEvent(name, holder)
	if err != nil {
		return
	}
	handle, _, _ := procOpenCardEvent.Call(cardEventModify, 0, uintptr(unsafe.Pointer(encoded)))
	if handle == 0 {
		return
	}
	_, _, _ = procSetCardEvent.Call(handle)
	_ = syscall.CloseHandle(syscall.Handle(handle))
}

// partsThread is the thread that holds a process's parts of a card: each part is a lock of the system's that only
// the thread that took it gives back, and that its holder's end gives back for it.
type partsThread struct {
	name    string
	handles []uintptr
	held    []bool
	count   int
}

// open opens every part of the card.
func (thread *partsThread) open() error {
	thread.held = make([]bool, cardUnits)
	for part := range cardUnits {
		encoded, err := syscall.UTF16PtrFromString("Global\\" + resourceObjectName(thread.name) + ".Part" + strconv.Itoa(part))
		if err != nil {
			return err
		}
		handle, _, callErr := procCreateResourceMutex.Call(0, 0, uintptr(unsafe.Pointer(encoded)))
		if handle == 0 {
			return fmt.Errorf("processcontrol: create a part of the card %q: %w", thread.name, callErr)
		}
		thread.handles = append(thread.handles, handle)
	}
	return nil
}

// close closes the parts the thread opened.
func (thread *partsThread) close() {
	for _, handle := range thread.handles {
		_ = syscall.CloseHandle(syscall.Handle(handle))
	}
}

// takeFree takes parts that are free, with no wait, until the thread holds want of them or no other is free.
func (thread *partsThread) takeFree(want int) error {
	for part, handle := range thread.handles {
		if thread.count >= want {
			return nil
		}
		if thread.held[part] {
			continue
		}
		switch result, _, callErr := procWaitResourceMutex.Call(handle, 0); result {
		case 0, resourceWaitAbandoned:
			thread.held[part] = true
			thread.count++
		case resourceWaitTimeout:
		default:
			return fmt.Errorf("processcontrol: take a part of the card %q: %w", thread.name, callErr)
		}
	}
	return nil
}

// awaitOne waits, with no clock, for any part the thread does not hold to be given back, and takes it.
func (thread *partsThread) awaitOne() error {
	var others []uintptr
	var parts []int
	for part, handle := range thread.handles {
		if !thread.held[part] {
			others, parts = append(others, handle), append(parts, part)
		}
	}
	result, _, callErr := procWaitResourceMutexes.Call(uintptr(len(others)), uintptr(unsafe.Pointer(&others[0])), 0, resourceInfiniteWait)
	if result == cardWaitFailed {
		return fmt.Errorf("processcontrol: wait for a part of the card %q: %w", thread.name, callErr)
	}
	if result >= cardWaitAbandoned {
		result -= cardWaitAbandoned
	}
	if int(result) >= len(parts) {
		return fmt.Errorf("processcontrol: wait for a part of the card %q answered %d", thread.name, result)
	}
	thread.held[parts[result]] = true
	thread.count++
	return nil
}

// take holds need parts, waiting for those other runs hold: it takes every part that is free, and where those are too
// few says so once and waits for any other to be given back until it holds need. While it waits the taker is marked
// as the turn's waiters are, so a holder of a share that can give its parts up, an idle served model's, reads that a
// run waits for them (TurnWaited).
func (thread *partsThread) take(need int, output io.Writer) error {
	unmark := func() error { return nil }
	for said := false; ; said = true {
		if err := thread.takeFree(need); err != nil {
			return errors.Join(err, unmark())
		}
		if thread.count >= need {
			return unmark()
		}
		if !said {
			marked, err := markTurnWaiter(thread.name)
			if err != nil {
				return err
			}
			unmark = marked
			fmt.Fprintf(output, "%s waits for %d of the %d parts of the card %s, of which %d are free: runs that share it hold the rest\n",
				processLabel(uint32(os.Getpid())), need, cardUnits, thread.name, thread.count)
		}
		if err := thread.awaitOne(); err != nil {
			return errors.Join(err, unmark())
		}
	}
}

// giveBack gives back the parts the thread holds but those kept, which are none where kept is nil.
func (thread *partsThread) giveBack(kept []bool) error {
	var failed error
	for part, holds := range thread.held {
		if !holds || kept != nil && kept[part] {
			continue
		}
		if ok, _, releaseErr := procReleaseResourceMutex.Call(thread.handles[part]); ok == 0 {
			failed = errors.Join(failed, fmt.Errorf("processcontrol: give back a part of the card %q: %w", thread.name, releaseErr))
		}
		thread.held[part] = false
		thread.count--
	}
	return failed
}

// holdCardParts holds need of the parts of the card whose turn is named, on a thread of its own, until they are
// released, waiting for those that other runs hold (partsThread.take); a need of none holds none and waits for
// nothing. Its caller holds the card's turn while it waits (TakeCard), so no other taker waits for parts beside it.
// The parts it answers take free parts for the process's memory as it grows, with no wait (cardParts.hold).
func holdCardParts(name string, need int, output io.Writer) (*cardParts, error) {
	parts := &cardParts{asks: make(chan cardAsk), leaving: make(chan struct{})}
	entered, left := make(chan error, 1), make(chan error, 1)
	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		thread := &partsThread{name: name}
		defer thread.close()
		if err := thread.open(); err != nil {
			entered <- err
			return
		}
		if err := thread.take(need, output); err != nil {
			entered <- errors.Join(err, thread.giveBack(nil))
			return
		}
		entered <- nil
		for {
			select {
			case ask := <-parts.asks:
				// All it lacks or none: parts taken toward a count the free ones do not reach go back at once.
				before := slices.Clone(thread.held)
				err := thread.takeFree(ask.want)
				if err == nil && thread.count < ask.want {
					err = thread.giveBack(before)
				}
				ask.answer <- cardAnswer{held: thread.count, err: err}
			case <-parts.leaving:
				left <- thread.giveBack(nil)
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
