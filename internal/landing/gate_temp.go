package landing

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/pathidentity"
	"overgo/internal/processlock"
)

// gateTempName is the folder, in the data root's scratch, that the gate's tests and the processes the loop starts keep
// their temporary files in (HoldGateTemp).
const gateTempName = "overgo-gate-tmp"

// GateTemp is the gate's folder held in use: its path, given only with the lock that keeps SweepGateTemp from emptying
// it, held shared until Release. Every process that keeps files there or hands the folder to the processes it starts
// holds it for as long as it does, so a sweep sees every live owner by the lock alone: the processes a measurement run
// or a landing starts name the folder, but the run between two phases, and a landing between two stages, starts none,
// and a sweep that read the users from the processes naming the folder (SQA-788) emptied the cycle of 2026-12-11's
// validate build between its publication and its fill. The kernel drops a process's lock as it ends, so a killed owner
// leaves no state behind.
type GateTemp struct {
	dir  string
	lock *processlock.Lock
}

// HoldGateTemp holds the one folder the gate's tests and the processes the loop starts keep their temporary files in,
// made if absent, waiting while a sweep empties it: gateTempName in the scratch of the data root base names (this
// process's environment where nil), on the data root's filesystem, so a test's hard link from the data root crosses
// no device, and at one path, since Go's test cache records the TMPDIR a test reads and replays a package only when it
// is unchanged (SQA-613). A base naming no data root stops the caller.
func HoldGateTemp(base []string) (GateTemp, error) {
	dir, err := gateTempDir(base)
	if err != nil {
		return GateTemp{}, err
	}
	lock, err := processlock.AcquireShared(gateTempLock(dir), clioptions.PrivateFileMode)
	if err != nil {
		return GateTemp{}, fmt.Errorf("land: the gate's temporary folder %s cannot be held: %w", dir, err)
	}
	return GateTemp{dir: dir, lock: lock}, nil
}

// HoldOwnTemp holds the gate's folder where this process's temporary folder (os.TempDir) lies in it, as a run that
// keeps its files there, its lane tests' binaries and coverage among them, must for as long as it does (GateTemp):
// validate -run started by hand with the folder its TMPDIR, held by no landing, runner or measurement run, had its lane
// scratch open to a sweep between a test's pass and the reading of its coverage (SQA-788). Elsewhere it holds nothing.
// Dir is the temporary folder either way.
func HoldOwnTemp() (GateTemp, error) {
	temp := os.TempDir()
	root := strings.TrimSpace(os.Getenv(dataroot.Env))
	if root == "" {
		return GateTemp{dir: temp}, nil
	}
	if !pathidentity.Within(filepath.Join(dataroot.ForBase(root).Scratch(), gateTempName), temp) {
		return GateTemp{dir: temp}, nil
	}
	held, err := HoldGateTemp(nil)
	held.dir = temp
	return held, err
}

// Dir is the held folder's path.
func (held GateTemp) Dir() string { return held.dir }

// Environment returns base (this process's environment where nil) with TMPDIR, GOTMPDIR, TEMP and TMP naming the held
// folder: the environment of every test, runner, worker and tool the loop starts, so none keeps its files in the
// temporary folder of the session that started it, which a session that ends removes (SQA-647).
func (held GateTemp) Environment(base []string) []string {
	if base == nil {
		base = os.Environ()
	}
	return withSettings(base, [][2]string{{"TMPDIR", held.dir}, {"GOTMPDIR", held.dir}, {"TEMP", held.dir}, {"TMP", held.dir}})
}

// Release gives the folder up; repeated calls, and a GateTemp never held, are safe.
func (held GateTemp) Release() error { return held.lock.Close() }

// SweepGateTemp empties the gate's folder of the data root base names where no process holds it (HoldGateTemp), and
// says where it is and how many entries went: a test stopped mid-run, a landing killed or a go command ended by a
// signal leaves its folders there, where no session's own cleanup reaches (4.8 GB in 1,062 entries in the four hours
// after 67027ca6c moved the folder onto the data volume; working-folders-in-data-root). Where a process holds the
// folder, nothing is removed; one that comes to hold it while the sweep runs waits for the sweep.
func SweepGateTemp(base []string) (dir string, removed int, err error) {
	if dir, err = gateTempDir(base); err != nil {
		return "", 0, err
	}
	lock, err := processlock.Acquire(gateTempLock(dir), clioptions.PrivateFileMode)
	if errors.Is(err, processlock.ErrBusy) {
		return dir, 0, nil
	}
	if err != nil {
		return dir, 0, err
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	removed, err = emptyGateTemp(dir)
	return dir, removed, err
}

// emptyGateTemp removes a stopped run's entries with the directory held exclusively.
func emptyGateTemp(dir string) (removed int, err error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0, err
	}
	for _, entry := range entries {
		if removeErr := os.RemoveAll(filepath.Join(dir, entry.Name())); removeErr != nil {
			err = errors.Join(err, removeErr)
			continue
		}
		removed++
	}
	return removed, err
}

// gateTempLock is the lock of the gate's folder dir: beside it, since a sweep removes what is inside.
func gateTempLock(dir string) string { return dir + ".lock" }

// gateTempDir is the gate's folder in the data root base names, made if absent (HoldGateTemp).
func gateTempDir(base []string) (string, error) {
	if base == nil {
		base = os.Environ()
	}
	root := strings.TrimSpace(envLookup(base, dataroot.Env))
	if root == "" {
		return "", fmt.Errorf("land: %s is unset, so there is no data root to keep the gate's temporary folder in; set it to the data root", dataroot.Env)
	}
	// An untagged test may not make the gate's folder in the live data root (dataroot.Admit, SQA-725).
	if err := dataroot.Admit(root); err != nil {
		return "", err
	}
	dir, err := filepath.Abs(filepath.Join(dataroot.ForBase(root).Scratch(), gateTempName))
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(dir, 0o777); err != nil {
		return "", fmt.Errorf("land: the gate's temporary folder %s cannot be made in the data root: %w", dir, err)
	}
	return dir, outsideCheckout(dir)
}

// outsideCheckout keeps fixture roots out of every repository: TrunkOf on a bare t.TempDir
// inside one would let a test write the enclosing checkout's real lane records.
func outsideCheckout(dir string) error {
	real, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return err
	}
	for _, path := range []string{dir, real} {
		trunk, err := gitauthority.TrunkCheckout(context.Background(), path)
		if err != nil {
			return err
		}
		if trunk != "" {
			return fmt.Errorf("land: temporary folder %s is inside a checkout; set %s outside Git", dir, dataroot.Env)
		}
		if dir == real {
			break
		}
	}
	return nil
}
