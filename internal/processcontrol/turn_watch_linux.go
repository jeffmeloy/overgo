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
	const mask = syscall.IN_CREATE | syscall.IN_MOVED_TO | syscall.IN_MODIFY | syscall.IN_CLOSE_WRITE | syscall.IN_DELETE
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
