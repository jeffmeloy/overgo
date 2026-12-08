package main

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
)

// lanesRunFile keeps the run of the lanes going or last ended: its commit, the runner's process and how the run ended,
// which status and the next runner read, so a run that dies shows instead of hiding behind an older verdict (SQA-646:
// four runners in a row ended without a line, three of them paused by hand).
const lanesRunFile = "lanes_run.json"

// How a run of the lanes ended, as its record says: it passed, it did not pass (with what failed), it yielded to a later
// commit before it finished, or it reached no verdict, a signal ending it or its process gone. A run that passed or did
// not pass completed its commit, which no runner runs again (lanesRecords).
const (
	lanesPassed         = "ended without a failure"
	lanesFailed         = "did not pass: "
	lanesYielded        = "stopped incomplete (yielded): "
	endedWithoutVerdict = "ended without a verdict"
)

// lanesRun is one run of the lanes: the commit it ran at, the runner's process by its id and start
// (processcontrol.Running), when it began, and, once it ended, when and how.
type lanesRun struct {
	Commit  string    `json:"commit"`
	Runner  string    `json:"runner"`
	Process int       `json:"process"`
	Start   int64     `json:"process_start,omitempty"`
	Began   time.Time `json:"began"`
	Ended   time.Time `json:"ended,omitzero"`
	How     string    `json:"how,omitempty"`
}

// beginLanesRun records a run at commit as begun by this process, and until stop is called records a signal that ends
// it before it ends itself, then lets the signal end it as it would have.
func beginLanesRun(root, commit, runner string, began time.Time) (end func(how string) error, stop func(), err error) {
	path := filepath.Join(root, processlock.StateDirectory, lanesRunFile)
	run := lanesRun{Commit: commit, Runner: runner, Process: os.Getpid(), Began: began}
	run.Start, _ = processcontrol.ProcessStart(run.Process)
	if err := jsonfile.Write(path, run, clioptions.PrivateFileMode); err != nil {
		return nil, nil, err
	}
	end = func(how string) error {
		run.Ended, run.How = time.Now(), how
		return jsonfile.Write(path, run, clioptions.PrivateFileMode)
	}
	signals, done := make(chan os.Signal, 1), make(chan struct{})
	signal.Notify(signals, os.Interrupt, syscall.SIGTERM)
	go func() {
		select {
		case received := <-signals:
			_ = end(fmt.Sprintf("%s: %s", endedWithoutVerdict, received))
			signal.Reset(received)
			if self, err := os.FindProcess(os.Getpid()); err != nil || self.Signal(received) != nil {
				os.Exit(1)
			}
		case <-done:
		}
	}()
	return end, func() { signal.Stop(signals); close(done) }, nil
}

// lastLanesRun reads the run of the lanes last begun at root, saying how a run whose process is gone without its end
// recorded ended; none where no run began.
func lastLanesRun(root string) (lanesRun, bool, error) {
	var run lanesRun
	err := jsonfile.Decode(filepath.Join(root, processlock.StateDirectory, lanesRunFile), &run)
	if errors.Is(err, fs.ErrNotExist) {
		return lanesRun{}, false, nil
	}
	if err != nil {
		return lanesRun{}, false, err
	}
	if run.Ended.IsZero() && !processcontrol.Running(run.Process, run.Start) {
		run.How = endedWithoutVerdict + ": its process is gone (killed, or the machine stopped)"
	}
	return run, true, nil
}

// completed says the run reached a verdict at its commit: it passed or did not pass, neither yielding nor ending without
// one.
func (run lanesRun) completed() bool {
	return !run.Ended.IsZero() && (run.How == lanesPassed || strings.HasPrefix(run.How, lanesFailed))
}

// passed says the run completed passing.
func (run lanesRun) passed() bool { return run.completed() && run.How == lanesPassed }

// String says a run that reached no verdict, for the next runner's output and status; empty for one that did or runs.
func (run lanesRun) String() string {
	if !strings.HasPrefix(run.How, endedWithoutVerdict) {
		return ""
	}
	return fmt.Sprintf("the lanes at %.12s, begun %s by process %d under the runner built at %s, %s; %.12s stays due",
		run.Commit, run.Began.Format(time.DateTime), run.Process, run.Runner, run.How, run.Commit)
}

// sayLastLanesRun says on output how the last run ended where it reached no verdict.
func sayLastLanesRun(root string, output io.Writer) {
	if run, found, err := lastLanesRun(root); err == nil && found && run.String() != "" {
		fmt.Fprintf(output, "loop: %s\n", run)
	}
}

// sweepGateTemp empties the gate's folder of what work that runs no more left there, where no process but this one
// runs with it as its temporary folder (landing.EmptyGateTemp), and says what it did; a landing and a lanes runner do
// it as they start, so nothing a stopped test or killed landing left there piles up (working-folders-in-data-root).
func sweepGateTemp(output io.Writer) {
	dir, err := landing.GateTempDir(nil)
	if err == nil {
		var removed int
		if removed, err = landing.EmptyGateTemp(dir, os.Getpid(), landing.GateTempUsers); removed > 0 {
			fmt.Fprintf(output, "loop: emptied %d entries no running process uses from %s\n", removed, dir)
		}
	}
	if err != nil {
		fmt.Fprintf(output, "loop: the gate's folder was not emptied: %v\n", err)
	}
}
