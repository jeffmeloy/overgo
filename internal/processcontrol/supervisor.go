// Package processcontrol is the one owner of external process
// lifecycle: bounded start, cooperative interrupt, process-tree
// termination, output drain, and a termination receipt. Windows
// contains descendants with a job object; Unix uses process groups.
// Cancellation never reports success until the tree and both pipes
// reach a terminal state.
package processcontrol

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"slices"
	"strings"
	"sync"

	"overgo/internal/processmeasure"
)

// Command describes one supervised external process.
type Command struct {
	Path string
	Args []string
	Dir  string
	Env  []string
	// Stdin feeds the process; nil means no input. A caller streaming
	// input over the process lifetime passes the read side of a pipe.
	Stdin io.Reader
	// Stdout and Stderr receive drained output; nil discards.
	Stdout io.Writer
	Stderr io.Writer
	// bounded reads the tree's bound in boundOf's place, so a test bounds one tree without bounding another.
	bounded func(*exec.Cmd) (jobBound, error)
	// allowOfflineReferencePython is set only by RunOfflineReferencePython for
	// explicit offline reference fixture generators.
	allowOfflineReferencePython bool
}

// Receipt is the terminal evidence of one supervised execution: how it
// ended, whether the tree had to be terminated, how much output each
// pipe drained, the measured wall time, the tree's memory limit
// (jobBound), zero where it had none, and whether it reached it, and
// the top process's peak resident memory.
type Receipt struct {
	ExitCode       int
	Interrupted    bool
	TreeTerminated bool
	StdoutBytes    int64
	StderrBytes    int64
	WallNS         int64
	MemoryLimit    uint64
	MemoryLimited  bool
	// PeakResidentBytes is the most memory the top process held resident at once, as the kernel counted it for its
	// exit: a measured child's peak, which a test reads off its receipt.
	PeakResidentBytes uint64
	// UserNS and SystemNS are the processor time the top process spent in user and kernel mode, as the kernel counted
	// it for its exit: what a measured child cost beside its wall.
	UserNS, SystemNS int64
}

// Supervised is one running process tree under supervision.
type Supervised struct {
	command *exec.Cmd
	tree    processTree
	clock   processmeasure.Stopwatch

	drain       sync.WaitGroup
	stdoutBytes int64
	stderrBytes int64

	// exited closes when the process and both pipes are terminal;
	// waitErr carries the raw wait result for Wait to interpret.
	exited  chan struct{}
	waitErr error
	// limited says a commit of the tree would have passed its bound, read as the tree ended.
	limited bool
	// covered says the process is one of the module's code that writes its counters to a covered run's folder
	// (commandFor), which it does only as it exits (Terminate).
	covered bool

	mu         sync.Mutex
	terminated bool
	// interrupted says the tree was asked to end (interrupt).
	interrupted bool
	finished    bool
	receipt     Receipt
	receiptErr  error
}

// Start launches the command under tree containment and begins
// draining both pipes. A command that cannot start, or whose context ends
// before its process is made, returns before any process exists. The tree
// commits no more than the machine's commit limit as it starts (jobBound).
func Start(ctx context.Context, command Command) (*Supervised, error) {
	if ctx == nil || command.Path == "" {
		return nil, errors.New("processcontrol: nil context or empty command path")
	}
	if !command.allowOfflineReferencePython {
		if err := validateNoPython(command.Path, command.Args); err != nil {
			return nil, err
		}
	}
	if err := inheritedResources(); err != nil {
		return nil, fmt.Errorf("processcontrol: inherited physical resources: %w", err)
	}
	run, folder, err := commandFor(ctx, command.Path, command.Dir, command.Env, command.Args, true)
	if err != nil {
		return nil, err
	}
	run.Dir = command.Dir
	run.Env = command.Env
	run.Stdin = command.Stdin
	configureSysProc(run)
	sharedStream := command.Stdout != nil && command.Stdout == command.Stderr
	var stdout, stderr io.ReadCloser
	var sharedWrite *os.File
	if sharedStream {
		readPipe, writePipe, pipeErr := os.Pipe()
		if pipeErr != nil {
			return nil, fmt.Errorf("processcontrol: shared output pipe: %w", pipeErr)
		}
		run.Stdout, run.Stderr = writePipe, writePipe
		stdout, sharedWrite = readPipe, writePipe
	} else {
		var pipeErr error
		if stdout, pipeErr = run.StdoutPipe(); pipeErr != nil {
			return nil, fmt.Errorf("processcontrol: stdout pipe: %w", pipeErr)
		}
		if stderr, pipeErr = run.StderrPipe(); pipeErr != nil {
			return nil, fmt.Errorf("processcontrol: stderr pipe: %w", pipeErr)
		}
	}
	closeShared := func() {
		if sharedWrite != nil {
			_ = sharedWrite.Close()
		}
		if sharedStream && stdout != nil {
			_ = stdout.Close()
		}
	}
	bounded := command.bounded
	if bounded == nil {
		bounded = boundOf
	}
	bound, err := bounded(run)
	if err != nil {
		closeShared()
		return nil, err
	}
	resourceMu.Lock()
	defer resourceMu.Unlock()
	if err := ctx.Err(); err != nil {
		closeShared()
		return nil, fmt.Errorf("processcontrol: start %s: %w", command.Path, err)
	}
	run.Env = resourceEnvironment(run.Environ())
	if folder != "" {
		coveredChild(run, folder)
	}
	if err := run.Start(); err != nil {
		closeShared()
		return nil, fmt.Errorf("processcontrol: start %s: %w", command.Path, err)
	}
	if folder != "" {
		if err := nameStarted(folder, run.Process.Pid); err != nil {
			fmt.Fprintf(cmp.Or(command.Stderr, io.Writer(os.Stderr)), "processcontrol: the started process %d is not named in its coverage folder, so the run's processes' code is read as not known: %v\n", run.Process.Pid, err)
		}
	}
	if sharedWrite != nil {
		// The child holds its own end of the pipe.
		_ = sharedWrite.Close()
	}
	supervised := &Supervised{command: run, clock: processmeasure.NewStopwatch(), covered: folder != ""}
	tree, err := newProcessTree(run, bound)
	if err != nil {
		if sharedStream {
			// The process is ended uncontained, so nothing it wrote is read.
			_ = stdout.Close()
		}
		// How it ends is the kill's doing: the failure to contain it is what is told.
		_ = run.Process.Kill()
		_ = run.Wait()
		return nil, fmt.Errorf("processcontrol: contain %s: %w", command.Path, err)
	}
	supervised.tree = tree
	supervised.exited = make(chan struct{})
	if sharedStream {
		supervised.drain.Add(1)
		go func() {
			defer stdout.Close()
			supervised.drainPipe(stdout, command.Stdout, &supervised.stdoutBytes)
		}()
	} else {
		supervised.drain.Add(2)
		go supervised.drainPipe(stdout, command.Stdout, &supervised.stdoutBytes)
		go supervised.drainPipe(stderr, command.Stderr, &supervised.stderrBytes)
	}
	go func() {
		limited, treeErr := supervised.tree.wait()
		supervised.limited = limited
		supervised.drain.Wait()
		supervised.waitErr = run.Wait()
		if treeErr != nil {
			supervised.waitErr = treeErr
		}
		close(supervised.exited)
	}()
	return supervised, nil
}

// Running says whether the process of pid that started at start (ProcessStart) still runs: a running process with the
// id that started at another time is another process, and the one asked about has ended. On 2026-11-12 the 307th
// process started after one with id 13696 had exited was given 13696, and ProcessAlive said the first ran; a landing's
// test stage starts hundreds. A start of zero, a record written before starts were kept, asks about the id alone.
func Running(pid int, start int64) bool {
	if !ProcessAlive(pid) {
		return false
	}
	if start == 0 {
		return true
	}
	now, read := ProcessStart(pid)
	return read && now == start
}

func (s *Supervised) drainPipe(pipe io.Reader, sink io.Writer, counter *int64) {
	defer s.drain.Done()
	if sink == nil {
		sink = io.Discard
	}
	copied, _ := io.Copy(sink, pipe)
	s.mu.Lock()
	*counter = copied
	s.mu.Unlock()
}

// Terminate kills the entire process tree, descendants included. A covered child (commandFor) is asked to end first and
// waited for, then whatever of its tree is left is killed: a process writes its counters as it exits, a kill leaves
// none, and its run is then read as one whose processes' code is not known (plan's coveredChildren); a served model
// journey ended its server so at every run. A process of the module's code that does not take the request dies of it,
// as a Go program does by default.
func (s *Supervised) Terminate() error {
	if s.covered {
		if err := s.interrupt(); err != nil {
			return err
		}
		<-s.exited
	}
	return s.end(&s.terminated, s.tree.terminate)
}

// interrupt asks the process tree to end (a run ended by a signal, Wait), its receipt saying so.
func (s *Supervised) interrupt() error { return s.end(&s.interrupted, s.tree.interrupt) }

// end ends the tree as how does, marking it so (ended), unless it has finished.
func (s *Supervised) end(ended *bool, how func() error) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.finished {
		return nil
	}
	*ended = true
	return how()
}

// Wait blocks until the whole tree and both pipes reach a terminal
// state, then returns the termination receipt exactly once. A context
// deadline terminates the tree and still waits for the terminal state:
// success is never reported while anything is running.
func (s *Supervised) Wait(ctx context.Context) (Receipt, error) {
	if ctx == nil {
		return Receipt{}, errors.New("processcontrol: nil wait context")
	}
	s.mu.Lock()
	if s.finished {
		receipt := s.receipt
		err := s.receiptErr
		s.mu.Unlock()
		return receipt, err
	}
	s.mu.Unlock()

	select {
	case <-s.exited:
	case <-ctx.Done():
		// A run a signal ended (SignalContext) asks its tree to end and waits for it, so a child keeps what it did as
		// it ends, as validate flushes the results its run has buffered; any other end of the context kills the tree.
		// Read from the context's cause, no caller can start a child that a signal kills: validate's cells, the
		// training command and train's measurement had, each started without the flag that asked (SQA-723, SQA-731).
		// Nothing ends the wait on a clock; a tree that will not end is killed by hand.
		if errors.As(context.Cause(ctx), new(SignalError)) {
			// A tree that has ended cannot be asked to: the wait below says how it ended.
			_ = s.interrupt()
		} else {
			// A tree that has ended cannot be ended again: the wait below says how it ended.
			_ = s.Terminate()
		}
		<-s.exited
	}
	waitErr := s.waitErr

	s.mu.Lock()
	defer s.mu.Unlock()
	if s.finished {
		return s.receipt, s.receiptErr
	}
	// The receipt says how the run ended: what held its tree together has nothing left to hold.
	_ = s.tree.close()
	s.finished = true
	wall, wallErr := s.clock.Elapsed()
	s.receipt = Receipt{
		ExitCode:       s.command.ProcessState.ExitCode(),
		Interrupted:    s.interrupted,
		TreeTerminated: s.terminated,
		StdoutBytes:    s.stdoutBytes,
		StderrBytes:    s.stderrBytes,
		WallNS:         int64(wall),
		MemoryLimit:    s.tree.bound.limit,
		MemoryLimited:  s.limited,

		PeakResidentBytes: processmeasure.PeakWorkingSet(s.command.ProcessState),
		UserNS:            int64(s.command.ProcessState.UserTime()),
		SystemNS:          int64(s.command.ProcessState.SystemTime()),
	}
	if wallErr != nil {
		s.receiptErr = fmt.Errorf("processcontrol: wall: %w", wallErr)
	}
	// A process that exited failing says so by its exit code (Receipt.ExitCode); any other wait's failure is the receipt's.
	if waitErr != nil {
		if _, exited := errors.AsType[*exec.ExitError](waitErr); !exited {
			s.receiptErr = errors.Join(s.receiptErr, fmt.Errorf("processcontrol: wait: %w", waitErr))
		}
	}
	if ctx.Err() != nil {
		s.receiptErr = errors.Join(s.receiptErr, fmt.Errorf("processcontrol: cancellation terminated the tree: %w", ctx.Err()))
	}
	if s.limited {
		s.receiptErr = errors.Join(s.receiptErr, s.tree.bound.reached())
	}
	return s.receipt, s.receiptErr
}

// Done closes when the process tree and its pipes reach a terminal state.
func (s *Supervised) Done() <-chan struct{} { return s.exited }

// Run supervises one command to completion: start, wait for the tree
// and pipes, and return the receipt. The context deadline terminates
// the whole tree.
func Run(ctx context.Context, command Command) (Receipt, error) {
	supervised, err := Start(ctx, command)
	if err != nil {
		return Receipt{}, err
	}
	return supervised.Wait(ctx)
}

// detachedEnvironment is environment, this process's where it is none, as a process that outlives its starter takes it:
// without what says its starter holds a turn or the quiet machine for it (an OVERGO_..._HELD setting:
// envsetting.TurnEnvironment, quietmachine's), since the starter's hold ends before such a process does (SQA-682: three
// generations of re-test runners rode a commit attempt's turn from a process 14 hours dead, so none yielded to a commit
// attempt).
func detachedEnvironment(environment []string) []string {
	if environment == nil {
		environment = os.Environ()
	}
	return slices.DeleteFunc(slices.Clone(environment), func(setting string) bool {
		name, _, _ := strings.Cut(setting, "=")
		return strings.HasPrefix(name, "OVERGO_") && strings.HasSuffix(name, "_HELD")
	})
}

// StartDetached starts command as a process that outlives this one, which nothing here contains or waits on: a run that
// goes on once its starter has ended, as the cycle's lanes a closing landing starts (lanes-on-close). It leaves the tree
// this process runs in (detach), so the tree's end does not end it; a tree that admits no leaving refuses the start. It
// reads no input, and its output goes to the files Stdout and Stderr name, or nowhere, since no process is left here to
// drain a pipe. It returns the process's id.
func StartDetached(command Command) (int, error) {
	if err := validateNoPython(command.Path, command.Args); err != nil {
		return 0, err
	}
	if command.Stdin != nil {
		return 0, errors.New("processcontrol: a detached process reads no input")
	}
	for _, output := range []io.Writer{command.Stdout, command.Stderr} {
		if _, file := output.(*os.File); output != nil && !file {
			return 0, errors.New("processcontrol: a detached process writes to files alone")
		}
	}
	// A detached process is started by another (detach), whose id is not the process's, and may outlive the run: it is
	// named in no coverage folder, and one of the module's code is moduleChild, which its starter's coverage names.
	child, _, err := commandFor(context.Background(), command.Path, command.Dir, command.Env, command.Args, false)
	if err != nil {
		return 0, err
	}
	child.Dir, child.Env, child.Stdout, child.Stderr = command.Dir, detachedEnvironment(command.Env), command.Stdout, command.Stderr
	if err := detach(child); err != nil {
		return 0, err
	}
	return child.Process.Pid, nil
}
