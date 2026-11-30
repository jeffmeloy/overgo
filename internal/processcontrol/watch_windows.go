//go:build windows

package processcontrol

import (
	"errors"
	"fmt"
	"path/filepath"
	"syscall"
	"unsafe"
)

var (
	watchFirstChangeCall = kernel32.NewProc("FindFirstChangeNotificationW")
	watchNextChangeCall  = kernel32.NewProc("FindNextChangeNotification")
	watchCloseChangeCall = kernel32.NewProc("FindCloseChangeNotification")
)

const (
	// watchChangeFilter is FILE_NOTIFY_CHANGE_FILE_NAME | DIR_NAME | SIZE.
	watchChangeFilter = 0x1 | 0x2 | 0x8
	watchWaitFailed   = 0xFFFFFFFF
)

// WatchChanges calls changed each time the volume that holds directory reports a change under its root, until stop is
// called; stop waits for the watch to end.
func WatchChanges(directory string, changed func()) (stop func() error, err error) {
	root, err := syscall.UTF16PtrFromString(filepath.VolumeName(directory) + `\`)
	if err != nil {
		return nil, err
	}
	change, _, failure := watchFirstChangeCall.Call(uintptr(unsafe.Pointer(root)), 1, watchChangeFilter)
	if syscall.Handle(change) == syscall.InvalidHandle {
		return nil, fmt.Errorf("watch the changes of the volume of %s: %w", directory, failure)
	}
	ended, _, failure := procCreateEventW.Call(0, 1, 0, 0)
	if ended == 0 {
		_, _, _ = watchCloseChangeCall.Call(change)
		return nil, fmt.Errorf("make the event that ends the watch of %s: %w", directory, failure)
	}
	handles := [2]uintptr{change, ended}
	done := make(chan error, 1)
	go func() {
		var watched error
		for {
			woke, _, failure := procWaitForMultipleObjects.Call(2, uintptr(unsafe.Pointer(&handles[0])), 0, resourceInfiniteWait)
			if woke != 0 {
				if woke == watchWaitFailed {
					watched = fmt.Errorf("wait for the changes of the volume of %s: %w", directory, failure)
				}
				break
			}
			changed()
			if next, _, failure := watchNextChangeCall.Call(change); next == 0 {
				watched = fmt.Errorf("watch the next change of the volume of %s: %w", directory, failure)
				break
			}
		}
		_, _, _ = watchCloseChangeCall.Call(change)
		done <- watched
	}()
	return func() error {
		if set, _, failure := procSetEvent.Call(ended); set == 0 {
			return fmt.Errorf("end the watch of %s: %w", directory, failure)
		}
		watched := <-done
		return errors.Join(watched, syscall.CloseHandle(syscall.Handle(ended)))
	}, nil
}
