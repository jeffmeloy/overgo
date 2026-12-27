package landing

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"overgo/internal/clioptions"
	"overgo/internal/pathidentity"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
)

// hostScratchBytes rounds the largest sampled peak (420,387,745 bytes including linked binaries
// and the repoanalysis control) up to the next power of two. One owner at a time keeps two
// gates from budgeting the same free space. The per-user tmpfs itself bounds unexpected growth.
const hostScratchBytes = 512 << 20

// holdHostScratch takes the exclusive lock before sweeping an interrupted owner's files. Every
// test run uses the same path for native test cache hits. A second owner goes straight to disk.
func (l *landing) holdHostScratch() (_ GateTemp, err error) {
	root, err := processcontrol.UserMemoryTemp()
	if err != nil {
		return GateTemp{}, err
	}
	dir := filepath.Join(root, gateTempName)
	lock, err := processlock.Acquire(gateTempLock(dir), clioptions.PrivateFileMode)
	if err != nil {
		return GateTemp{}, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, lock.Close())
		}
	}()
	if err := os.Mkdir(dir, 0o700); err != nil && !errors.Is(err, os.ErrExist) {
		return GateTemp{}, err
	}
	info, err := os.Lstat(dir)
	if err != nil {
		return GateTemp{}, err
	}
	if !info.IsDir() {
		return GateTemp{}, fmt.Errorf("%s is not a directory", dir)
	}
	if err := outsideCheckout(dir); err != nil {
		return GateTemp{}, err
	}
	same, err := processcontrol.SameVolume(root, dir)
	if err != nil {
		return GateTemp{}, err
	}
	if !same {
		return GateTemp{}, fmt.Errorf("%s is not on the runtime volume", dir)
	}
	if _, err := emptyGateTemp(dir); err != nil {
		return GateTemp{}, err
	}
	free, err := l.Free(dir)
	if err != nil {
		return GateTemp{}, err
	}
	if free < hostScratchBytes {
		return GateTemp{}, fmt.Errorf("%s has %d bytes free, need %d", dir, free, hostScratchBytes)
	}
	if err := processcontrol.CheckMemoryTemp(dir, hostScratchBytes); err != nil {
		return GateTemp{}, err
	}
	return GateTemp{dir: dir, lock: lock}, nil
}

// hostTests gives only the measured write-heavy suites memory scratch. The native ./... expansion
// determines the entire package set. Durability tests, the read control and new packages stay on disk.
// Use two go commands because -exec disables Go's test log and cache. Never retry a failed test on disk.
func (l *landing) hostTests(ctx context.Context, env []string) (_ string, err error) {
	// Put the repository checks first in the same package list. Go deduplicates
	// the overlap with ./... and replays cache hits for both. Fixtures may lack them.
	packages := []string{"./..."}
	if _, present, err := pathidentity.Present(filepath.Join(l.stageRoot(), analysisPackage)); err != nil {
		return "", err
	} else if present {
		packages = append([]string{analysisPackage}, packages...)
	}
	disk := func() (string, error) { return l.runGoTests(ctx, env, packages) }
	if l.Free == nil || customBuildFlags(env) != "" {
		return disk()
	}
	list, err := l.runIn(ctx, l.stageRoot(), env, "go", append([]string{"list"}, packages...)...)
	if err != nil {
		return disk()
	}
	var ordinary, fast []string
	for pkg := range strings.FieldsSeq(list) {
		switch pkg {
		case "overgo/cmd/validate", "overgo/internal/audioparity", "overgo/internal/hfconvert", "overgo/internal/speechrecognition", "overgo/internal/trainingworkflow":
			fast = append(fast, pkg)
		default:
			ordinary = append(ordinary, pkg)
		}
	}
	if len(fast) == 0 {
		return disk()
	}
	memory, err := l.holdHostScratch()
	if err != nil {
		if l.Log != nil {
			fmt.Fprintf(l.Log, "land: host tests use disk scratch: %v\n", err)
		}
		return disk()
	}
	defer func() {
		_, swept := emptyGateTemp(memory.Dir())
		err = errors.Join(err, swept, memory.Release())
	}()
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	var group sync.WaitGroup
	run := func(environment, packages []string) string {
		output, err := l.runGoTests(ctx, environment, packages)
		if err != nil {
			cancel(err)
		}
		return output
	}
	var onDisk string
	if len(ordinary) != 0 {
		group.Go(func() { onDisk = run(env, ordinary) })
	}
	inMemory := run(memory.Environment(env), fast)
	group.Wait()
	return onDisk + inMemory, context.Cause(ctx)
}
