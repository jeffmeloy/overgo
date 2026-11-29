//go:build windows

package processcontrol

import (
	"errors"
	"fmt"
	"io"
	"os"
	"runtime"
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

// holdCardParts holds need of the parts of the card whose turn is named until release runs, on a thread of its own:
// each part is a lock of the system's, so its holder's end gives it back. It takes every part that is free, and where
// those are too few says so once and waits for any other to be given back, with no clock, until it holds need. Its
// caller holds the card's turn meanwhile (TakeCard), so no other taker takes parts beside it and what it waits for is
// only given back.
func holdCardParts(name string, need int, output io.Writer) (release func() error, err error) {
	entered, leaving, left := make(chan error, 1), make(chan struct{}), make(chan error, 1)
	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		handles := make([]uintptr, 0, cardUnits)
		defer func() {
			for _, handle := range handles {
				_ = syscall.CloseHandle(syscall.Handle(handle))
			}
		}()
		for part := range cardUnits {
			encoded, err := syscall.UTF16PtrFromString("Global\\" + resourceObjectName(name) + ".Part" + strconv.Itoa(part))
			if err != nil {
				entered <- err
				return
			}
			handle, _, callErr := procCreateResourceMutex.Call(0, 0, uintptr(unsafe.Pointer(encoded)))
			if handle == 0 {
				entered <- fmt.Errorf("processcontrol: create a part of the card %q: %w", name, callErr)
				return
			}
			handles = append(handles, handle)
		}
		held := make([]bool, cardUnits)
		giveBack := func() error {
			var failed error
			for part, holds := range held {
				if !holds {
					continue
				}
				if ok, _, releaseErr := procReleaseResourceMutex.Call(handles[part]); ok == 0 {
					failed = errors.Join(failed, fmt.Errorf("processcontrol: give back a part of the card %q: %w", name, releaseErr))
				}
				held[part] = false
			}
			return failed
		}
		// While it waits for parts the taker is marked as the turn's waiters are, so a holder of a share that can give
		// its parts up, an idle served model's, reads that a run waits for them (TurnWaited).
		count, said, unmark := 0, false, func() error { return nil }
		defer func() { _ = unmark() }()
		for count < need {
			for part, handle := range handles {
				if held[part] || count == need {
					continue
				}
				switch result, _, callErr := procWaitResourceMutex.Call(handle, 0); result {
				case 0, resourceWaitAbandoned:
					held[part] = true
					count++
				case resourceWaitTimeout:
				default:
					entered <- errors.Join(fmt.Errorf("processcontrol: take a part of the card %q: %w", name, callErr), giveBack())
					return
				}
			}
			if count == need {
				break
			}
			if !said {
				said = true
				marked, err := markTurnWaiter(name)
				if err != nil {
					entered <- errors.Join(err, giveBack())
					return
				}
				unmark = marked
				fmt.Fprintf(output, "%s waits for %d of the %d parts of the card %s, of which %d are free: runs that share it hold the rest\n",
					processLabel(uint32(os.Getpid())), need, cardUnits, name, count)
			}
			var others []uintptr
			var parts []int
			for part, handle := range handles {
				if !held[part] {
					others, parts = append(others, handle), append(parts, part)
				}
			}
			result, _, callErr := procWaitResourceMutexes.Call(uintptr(len(others)), uintptr(unsafe.Pointer(&others[0])), 0, resourceInfiniteWait)
			if result == cardWaitFailed {
				entered <- errors.Join(fmt.Errorf("processcontrol: wait for a part of the card %q: %w", name, callErr), giveBack())
				return
			}
			if result >= cardWaitAbandoned {
				result -= cardWaitAbandoned
			}
			if int(result) >= len(parts) {
				entered <- errors.Join(fmt.Errorf("processcontrol: wait for a part of the card %q answered %d", name, result), giveBack())
				return
			}
			held[parts[result]] = true
			count++
		}
		if err := unmark(); err != nil {
			entered <- errors.Join(err, giveBack())
			return
		}
		entered <- nil
		<-leaving
		left <- giveBack()
	}()
	if err := <-entered; err != nil {
		return nil, err
	}
	return sync.OnceValue(func() error { close(leaving); return <-left }), nil
}
