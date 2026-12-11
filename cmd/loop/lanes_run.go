package main

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"strings"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
)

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

// beginLanesRun records a run at commit as begun by this process, in the record of the run going or last ended
// (processlock.LanesRun), which status and the next runner read so a run that dies shows instead of hiding behind an
// older verdict (SQA-646: four runners in a row ended without a line, three of them paused by hand). A signal ends the
// run through its context (processcontrol.SignalContext), once validate has kept what it ran, and end records it
// (lanesHow).
func beginLanesRun(root, commit, runner string, began time.Time) (end func(how string) error, err error) {
	path, err := processlock.LanesRun.Place(root)
	if err != nil {
		return nil, err
	}
	run := lanesRun{Commit: commit, Runner: runner, Process: os.Getpid(), Began: began}
	run.Start, _ = processcontrol.ProcessStart(run.Process)
	if err := jsonfile.Write(path, run, clioptions.PrivateFileMode); err != nil {
		return nil, err
	}
	end = func(how string) error {
		run.Ended, run.How = time.Now(), how
		return jsonfile.Write(path, run, clioptions.PrivateFileMode)
	}
	return end, nil
}

// lastLanesRun reads the run of the lanes last begun at root, saying how a run whose process is gone without its end
// recorded ended; none where no run began.
func lastLanesRun(root string) (lanesRun, bool, error) {
	var run lanesRun
	err := jsonfile.Decode(processlock.LanesRun.Path(root), &run)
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

// said is the run as status and the tools say it, in one line by how it stands (SQA-754: a re-test of 6h26m running,
// and one that yielded, were said by nothing): running, while its process runs, with its process and how long it has
// run; ended without a verdict (String); or ended with a verdict or a yield, by the first line its record keeps
// (howSaid), which names the failed tests or what it yielded to.
func (run lanesRun) said(now time.Time) string {
	switch {
	case run.running():
		return fmt.Sprintf("re-test running at %.12s since %s (pid %d, %s)", run.Commit, run.Began.Format(time.DateTime), run.Process, now.Sub(run.Began).Round(time.Second))
	case run.String() != "":
		return "re-test run: " + run.String()
	}
	return fmt.Sprintf("re-test at %.12s: %s", run.Commit, howSaid(run.How))
}

// running says the run has not ended and its process runs (processcontrol.Running).
func (run lanesRun) running() bool {
	return run.Ended.IsZero() && processcontrol.Running(run.Process, run.Start)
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
