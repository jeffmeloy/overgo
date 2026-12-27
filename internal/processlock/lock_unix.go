package processlock

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"syscall"

	"overgo/internal/envsetting"
)

// Lock is a file lock, exclusive (Acquire) or shared (AcquireShared), released by Close or process exit.
type Lock struct {
	file *os.File
}

// Acquire takes an exclusive non-blocking lock on path.
func Acquire(path string, mode fs.FileMode) (*Lock, error) {
	file, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, mode)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(file.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		// It was opened only for the lock it did not get.
		_ = file.Close()
		if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
			err = errors.Join(ErrBusy, err)
		}
		return nil, &os.PathError{Op: "lock", Path: path, Err: err}
	}
	return &Lock{file: file}, nil
}

// AcquireFresh takes an exclusive lock on a lock file that appears at path already held: the file is made and locked
// under a name of its own beside path, then linked to path, so no other process finds it at path unheld before this one
// holds it, as one that takes every unheld lock it finds for proof that nothing uses what it guards would. A file at
// path already is the error (fs.ErrExist).
func AcquireFresh(path string, mode fs.FileMode) (*Lock, error) {
	staged, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".*")
	if err != nil {
		return nil, err
	}
	// The staged name goes once the file stands at path, or with the file where it never does.
	defer os.Remove(staged.Name())
	for _, step := range []func() error{
		func() error { return staged.Chmod(mode) },
		func() error { return syscall.Flock(int(staged.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) },
		func() error { return os.Link(staged.Name(), path) },
	} {
		if err := step(); err != nil {
			return nil, errors.Join(&os.PathError{Op: "lock", Path: path, Err: err}, staged.Close())
		}
	}
	return &Lock{file: staged}, nil
}

// PassedEnvironment is the setting that tells a process the descriptor of the lock its starter passed it (Lock.Pass,
// TakePassed).
const PassedEnvironment = "OVERGO_PASSED_LOCK"

// Pass hands the lock to the process start starts: the lock's file is left open across start, which puts setting,
// PassedEnvironment naming the descriptor, in that process's environment, so the process holds the lock from its first
// instruction for as long as it, or a process it lets inherit the file, keeps it open; this process then lets its own
// handle go without unlocking. Where start fails, the lock stays this process's, to Close. A process this one starts
// beside start may inherit the file too, and holds the lock while it lives.
func (lock *Lock) Pass(start func(setting string) error) error {
	descriptor := lock.file.Fd()
	if _, _, errno := syscall.Syscall(syscall.SYS_FCNTL, descriptor, syscall.F_SETFD, 0); errno != 0 {
		return os.NewSyscallError("fcntl", errno)
	}
	started := start(PassedEnvironment + "=" + strconv.FormatUint(uint64(descriptor), 10))
	syscall.CloseOnExec(int(descriptor))
	if started != nil {
		return started
	}
	// Unlocking would unlock the started process's descriptor too: they share one open file.
	closed := lock.file.Close()
	lock.file = nil
	return closed
}

// TakePassed keeps the lock this process's starter passed it (Lock.Pass) for this process alone: the descriptor
// PassedEnvironment names stays open, holding the lock until this process ends, and the processes it starts inherit
// neither the descriptor nor the setting. A process passed none takes nothing.
func TakePassed() error {
	setting, passed := envsetting.NeutralLookup(PassedEnvironment, "identifies the inherited lock descriptor for process coordination without changing any computed result")
	if !passed {
		return nil
	}
	descriptor, err := strconv.Atoi(setting)
	if err != nil {
		return fmt.Errorf("process lock: the lock passed in %s: %w", PassedEnvironment, err)
	}
	syscall.CloseOnExec(descriptor)
	return os.Unsetenv(PassedEnvironment)
}

// AcquireShared takes a shared lock on path, waiting while an exclusive one is held: any number of processes hold it
// shared at once, and while one does, an exclusive Acquire is busy.
func AcquireShared(path string, mode fs.FileMode) (*Lock, error) {
	file, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, mode)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(file.Fd()), syscall.LOCK_SH); err != nil {
		// It was opened only for the lock it did not get.
		_ = file.Close()
		return nil, &os.PathError{Op: "lock", Path: path, Err: err}
	}
	return &Lock{file: file}, nil
}

// Close releases the lock and closes its file. Repeated calls are safe.
func (lock *Lock) Close() error {
	if lock == nil || lock.file == nil {
		return nil
	}
	unlockErr := syscall.Flock(int(lock.file.Fd()), syscall.LOCK_UN)
	closeErr := lock.file.Close()
	lock.file = nil
	if unlockErr != nil {
		return fmt.Errorf("unlock: %w", unlockErr)
	}
	return closeErr
}

// AcquireContext waits for exclusive access until ctx ends: a busy lock is
// waited for with a blocking flock on its own thread, and a wait the caller
// abandons releases the lock the moment it is finally granted.
func AcquireContext(ctx context.Context, path string, mode fs.FileMode) (*Lock, error) {
	if err := context.Cause(ctx); err != nil {
		return nil, contendedCause(err, path, mode)
	}
	lock, err := Acquire(path, mode)
	if !errors.Is(err, ErrBusy) {
		return lock, err
	}
	file, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, mode)
	if err != nil {
		return nil, err
	}
	type outcome struct {
		lock *Lock
		err  error
	}
	granted := make(chan outcome, 1)
	go func() {
		if err := syscall.Flock(int(file.Fd()), syscall.LOCK_EX); err != nil {
			_ = file.Close()
			granted <- outcome{err: &os.PathError{Op: "lock", Path: path, Err: err}}
			return
		}
		granted <- outcome{lock: &Lock{file: file}}
	}()
	select {
	case result := <-granted:
		return result.lock, result.err
	case <-ctx.Done():
		go func() {
			if result := <-granted; result.lock != nil {
				_ = result.lock.Close()
			}
		}()
		return nil, errors.Join(context.Cause(ctx), ErrBusy)
	}
}
