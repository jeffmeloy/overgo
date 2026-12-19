// Package lanerunner builds the validator and tracks changes to the running verification code.
package lanerunner

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/gosource"
	"overgo/internal/inferencesurface"
	"overgo/internal/landing"
	"overgo/internal/quietmachine"
)

// Changed reports which files change the runner of a pinned sweep.
// The shared lane implementation owns scheduling, reach, turns and evidence.
// Protect the two command entry packages' orchestration too (commandSurface),
// without following imports used only by other modes of those commands, and
// without their other modes' own files.
func Changed(ctx context.Context, root string) (func(string) bool, error) {
	runner, err := gosource.ListGraph(ctx, root, true, "./internal/lanerunner")
	if err != nil {
		return nil, err
	}
	entries := []string{"./cmd/loop", "./cmd/validate"}
	commands, err := gosource.ListGraph(ctx, root, false, entries...)
	if err != nil {
		return nil, err
	}
	if len(runner) == 0 || len(commands) != len(entries) {
		return nil, fmt.Errorf("incomplete runner graph at %s", root)
	}
	for _, cmd := range commands {
		if cmd.Error != nil || len(cmd.DepsErrors) != 0 || !slices.Contains(cmd.Imports, runner[len(runner)-1].ImportPath) {
			return nil, fmt.Errorf("cannot bind the lane runner in %s", cmd.ImportPath)
		}
	}
	files := gosource.BuildFiles(root, runner)
	for _, cmd := range commands {
		surface, err := commandSurface(root, cmd)
		if err != nil {
			return nil, err
		}
		// A file of the command that is no Go file of its build, or whose directory alone names it (one deleted or
		// added since), counts as before.
		cmd.GoFiles = slices.DeleteFunc(slices.Clone(cmd.GoFiles), func(name string) bool { return !surface[name] })
		maps.Copy(files, gosource.BuildFiles(root, []gosource.Package{cmd}))
	}
	return func(file string) bool { return gosource.TouchesBuild(root, file, files) }, nil
}

// Builds keeps one validator per checkout and commit for a measurement run or a re-test, in a
// folder of the run's own in the gate's temporary folder (gosource.Binaries), and started directly for every validate
// of the run there, the cycle's dry run, its phases and its fill. Each had counted the checkout's identities and built
// and linked validate again, six times a cycle (SQA-756).
type Builds struct {
	// Source is the checkout validate is built from where the run measures an older commit, whose own validate cannot
	// read what was published after it; empty, each checkout builds its own.
	Source   string
	binaries gosource.Binaries
	// built is the binary of each checkout at its commit.
	built map[string]string
	// gateTemp is the gate's folder the binaries are kept in, held from the run's first validate until Remove: between
	// two phases the run starts no process that names the folder, and the sweep of a runner the cycle of 2026-12-11
	// started as it let the lanes go emptied it between publication and fill, so the fill found no validate (SQA-788).
	gateTemp landing.GateTemp
}

// Hold returns env with the temporary folders of the run's builds and every process it starts in the gate's, held from the
// first ask until Remove (landing.HoldGateTemp). A run keeps one data root, so the folder of its first ask is the
// folder of every later one.
func (builds *Builds) Hold(env []string) ([]string, error) {
	if builds.gateTemp.Dir() == "" {
		gateTemp, err := landing.HoldGateTemp(env)
		if err != nil {
			return nil, err
		}
		builds.gateTemp = gateTemp
	}
	return builds.gateTemp.Environment(env), nil
}

// Binary returns validate built from checkout under env at the commit the checkout holds, built on the first ask for that
// commit. A plain build records no execution identity, and a process without one gives again nothing an earlier
// process answered, so the checkout's identities are counted and linked into the build, which links them into each
// command it starts with go run in turn (cmd/validate runTool): checkout's own, whatever Source builds validate, or the
// store would keep the older code's answers as the newer's. It is built and run directly rather than through go
// run (SQA-644): go run swallows child exit codes like IncompleteRunExitCode (76) and ResourceBusyExitCode (75) and
// exits 1, which turned yielded re-tests into false red verdicts.
func (builds *Builds) Binary(ctx context.Context, checkout string, env []string) (string, error) {
	head, err := gitauthority.Query(ctx, checkout, "rev-parse", "HEAD")
	if err != nil {
		return "", err
	}
	at := checkout + "@" + strings.TrimSpace(string(head))
	if binary, built := builds.built[at]; built {
		return binary, nil
	}
	// Counting the identities lists the checkout's packages with go, and the build compiles and links, so both share the
	// machine (quietmachine.Run), saying on standard error where they wait for a timed measurement, and no measurement
	// starts beside them: a lanes runner's validate built beside Wan's rerun 363e5eb0 (SQA-830).
	var binary string
	err = quietmachine.Run(ctx, "the build of validate", os.Stderr, func() error {
		identities, err := inferencesurface.LinkFlag(ctx, checkout)
		if err == nil {
			binary, err = builds.binaries.Binary(ctx, cmp.Or(builds.Source, checkout), env, "-ldflags="+identities, "./cmd/validate")
		}
		return err
	})
	if err != nil {
		return "", err
	}
	if builds.built == nil {
		builds.built = map[string]string{}
	}
	builds.built[at] = binary
	return binary, nil
}

// Remove removes what the run built and gives up the gate's folder.
func (builds *Builds) Remove() error {
	builds.built = nil
	err := errors.Join(builds.binaries.Remove(), builds.gateTemp.Release())
	builds.gateTemp = landing.GateTemp{}
	return err
}
