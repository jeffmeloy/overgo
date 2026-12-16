package quietmachine

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strings"

	"overgo/internal/processcontrol"
)

// WorkBeside lists other builds and tests at one boundary of a timed section.
// A fixture using a private machine never competes with a real workload.
func WorkBeside() []string {
	if Current() != Name {
		return nil
	}
	return seenBeside(processcontrol.Processes, os.Getpid())
}

// seenBeside names the build and test work that one reading of the process
// list shows beside the process self and its own run. A list that cannot be
// read is named as what was seen, so an unread machine is never taken for a
// quiet one.
func seenBeside(read func() ([]processcontrol.Process, error), self int) []string {
	listed, err := read()
	if err != nil {
		return []string{"an unreadable process list (" + err.Error() + ")"}
	}
	return competing(listed, self)
}

// CheckTiming refuses a measurement when cancellation or competing work invalidates it.
func CheckTiming(ctx context.Context, beside func() []string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if beside != nil {
		if seen := beside(); len(seen) != 0 {
			return fmt.Errorf("contended measurement: %s ran beside it", strings.Join(seen, ", "))
		}
	}
	return nil
}

// goCommand and testBinary are how a go command and a test binary are named.
// A test binary's name ends with testBinary.
const goCommand, testBinary = "go", ".test"

// buildTools are the programs of the go toolchain that a build, a vet or a
// test run starts, named as goCommand is.
var buildTools = []string{"compile", "link", "asm", "cgo", "vet", "cover"}

// competing names, sorted and each once, the processes of a list that build
// or test beside the process self. A build tool competes, and so does a test
// binary. A go command competes only while it has no child, since one that
// waits on a child does no work of its own and the child is read by its own
// name. The ancestors of self are its own run and never compete, and neither
// does anything self started.
func competing(listed []processcontrol.Process, self int) []string {
	parent, waits := map[int]int{}, map[int]bool{}
	for _, process := range listed {
		parent[process.ID], waits[process.Parent] = process.Parent, true
	}
	// above lists a process's ancestors, nearest first, as far as the list
	// names them. An id that is its own parent, as the idle process is, and an
	// id met twice end the walk.
	above := func(id int) (chain []int) {
		for at, known := parent[id]; known && at != id && !slices.Contains(chain, at); at, known = parent[at] {
			chain = append(chain, at)
		}
		return chain
	}
	own := append(above(self), self)
	var names []string
	for _, process := range listed {
		works := slices.Contains(buildTools, process.Name) || strings.HasSuffix(process.Name, testBinary) || process.Name == goCommand && !waits[process.ID]
		if works && !slices.Contains(own, process.ID) && !slices.Contains(above(process.ID), self) {
			names = append(names, process.Name)
		}
	}
	slices.Sort(names)
	return slices.Compact(names)
}
