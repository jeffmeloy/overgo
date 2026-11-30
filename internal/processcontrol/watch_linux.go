//go:build linux

package processcontrol

import (
	"errors"
	"fmt"
	"os"
	"syscall"
)

// WatchChanges calls changed each time directory reports a write, creation, move, or removal through Linux inotify,
// waking immediately on events or stop via select with no timer; stop waits for the watch to end.
func WatchChanges(directory string, changed func()) (stop func() error, err error) {
	fd, err := syscall.InotifyInit1(syscall.IN_NONBLOCK | syscall.IN_CLOEXEC)
	if err != nil {
		return nil, fmt.Errorf("watch the changes of %s: %w", directory, err)
	}
	const mask = syscall.IN_CREATE | syscall.IN_DELETE | syscall.IN_MODIFY | syscall.IN_MOVED_TO | syscall.IN_MOVED_FROM | syscall.IN_CLOSE_WRITE
	if _, err := syscall.InotifyAddWatch(fd, directory, mask); err != nil {
		return nil, errors.Join(fmt.Errorf("watch the changes of %s: %w", directory, err), syscall.Close(fd))
	}
	stopRead, stopWrite, err := os.Pipe()
	if err != nil {
		return nil, errors.Join(fmt.Errorf("make the pipe that ends the watch of %s: %w", directory, err), syscall.Close(fd))
	}
	done := make(chan error, 1)
	go func() {
		buf := make([]byte, 4096)
		stopFD := int(stopRead.Fd())
		nfds := max(fd, stopFD) + 1
		var watched error
		for {
			var readSet syscall.FdSet
			fdSet(&readSet, fd)
			fdSet(&readSet, stopFD)
			if _, selectErr := syscall.Select(nfds, &readSet, nil, nil, nil); selectErr != nil {
				if errors.Is(selectErr, syscall.EINTR) {
					continue
				}
				watched = fmt.Errorf("wait for the changes of %s: %w", directory, selectErr)
				break
			}
			if fdIsSet(&readSet, stopFD) {
				break
			}
			if !fdIsSet(&readSet, fd) {
				continue
			}
			for {
				n, readErr := syscall.Read(fd, buf)
				if n > 0 {
					changed()
					continue
				}
				if readErr != nil && !errors.Is(readErr, syscall.EAGAIN) && !errors.Is(readErr, syscall.EINTR) {
					watched = fmt.Errorf("read the changes of %s: %w", directory, readErr)
				}
				break
			}
			if watched != nil {
				break
			}
		}
		done <- errors.Join(watched, syscall.Close(fd), stopRead.Close())
	}()
	return func() error {
		closeErr := stopWrite.Close()
		return errors.Join(<-done, closeErr)
	}, nil
}

// fdSet sets bit fd in a Linux syscall.FdSet.
func fdSet(set *syscall.FdSet, fd int) { set.Bits[fd/64] |= 1 << (uint(fd) % 64) }

// fdIsSet reports whether bit fd is set in a Linux syscall.FdSet.
func fdIsSet(set *syscall.FdSet, fd int) bool { return set.Bits[fd/64]&(1<<(uint(fd)%64)) != 0 }
