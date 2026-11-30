//go:build linux

package processcontrol

import (
	"errors"
	"os"
	"sync"
	"syscall"
)

func watchTurn(name string, onChange func(turnRecord)) (func(), error) {
	dir, err := unixResourceDir()
	if err != nil {
		return nil, err
	}
	fd, err := syscall.InotifyInit1(syscall.IN_NONBLOCK | syscall.IN_CLOEXEC)
	if err != nil {
		return nil, err
	}
	const mask = syscall.IN_MOVED_TO | syscall.IN_DELETE
	if _, err := syscall.InotifyAddWatch(fd, dir, mask); err != nil {
		_ = syscall.Close(fd)
		return nil, err
	}
	stopRead, stopWrite, err := os.Pipe()
	if err != nil {
		_ = syscall.Close(fd)
		return nil, err
	}
	var last turnRecord
	if rec, held, err := turnHolder(name); err == nil && held {
		last = rec
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		defer func() {
			_ = syscall.Close(fd)
			_ = stopRead.Close()
		}()
		buf := make([]byte, 4096)
		stopFD := int(stopRead.Fd())
		nfds := max(fd, stopFD) + 1
		for {
			var readSet syscall.FdSet
			readSet.Bits[fd/64] |= 1 << (uint(fd) % 64)
			readSet.Bits[stopFD/64] |= 1 << (uint(stopFD) % 64)
			if _, selectErr := syscall.Select(nfds, &readSet, nil, nil, nil); selectErr != nil {
				if errors.Is(selectErr, syscall.EINTR) {
					continue
				}
				return
			}
			if readSet.Bits[stopFD/64]&(1<<(uint(stopFD)%64)) != 0 {
				return
			}
			for {
				n, readErr := syscall.Read(fd, buf)
				if n <= 0 {
					if readErr != nil && !errors.Is(readErr, syscall.EAGAIN) && !errors.Is(readErr, syscall.EINTR) {
						return
					}
					break
				}
			}
			if rec, held, err := turnHolder(name); err == nil && held && rec != last {
				last = rec
				onChange(rec)
			}
		}
	}()
	return sync.OnceFunc(func() {
		_ = stopWrite.Close()
		<-done
	}), nil
}

// waitProcessExit waits until pid exits or done closes, using Linux pidfd_open
// so any process can be watched without reaping child processes or polling.
func waitProcessExit(pid uint32, done <-chan struct{}) {
	const sysPidfdOpen = 434
	fd, _, errno := syscall.Syscall(sysPidfdOpen, uintptr(pid), 0, 0)
	if errno != 0 {
		return
	}
	defer syscall.Close(int(fd))
	stopRead, stopWrite, err := os.Pipe()
	if err != nil {
		return
	}
	defer stopRead.Close()
	go func() {
		<-done
		_ = stopWrite.Close()
	}()
	pidFD, stopFD := int(fd), int(stopRead.Fd())
	nfds := max(pidFD, stopFD) + 1
	for {
		var readSet syscall.FdSet
		readSet.Bits[pidFD/64] |= 1 << (uint(pidFD) % 64)
		readSet.Bits[stopFD/64] |= 1 << (uint(stopFD) % 64)
		if _, err := syscall.Select(nfds, &readSet, nil, nil, nil); err != nil {
			if errors.Is(err, syscall.EINTR) {
				continue
			}
			return
		}
		return
	}
}
