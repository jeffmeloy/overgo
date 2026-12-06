package dataroot

import (
	"os"
	"runtime"
	"strings"

	"overgo/internal/envsetting"
)

// ReadersEnvironment names, for a gate's test run, the file each test that resolves the data root appends a line to:
// its package's import path and its top-level name, tab-separated, so the gate learns which tests read real data from
// the tests themselves rather than from a build tag or a hand-kept list (real-data-tests-after-commit). A resolution
// outside any test names its package and no test.
const ReadersEnvironment = "OVERGO_DATA_ROOT_READERS"

// noteReader appends, where ReadersEnvironment names a file, the test whose goroutine resolves the data root: the
// function testing.tRunner called, cut to its top-level test, else the package of the first caller outside this one.
// A line that cannot be written is left unwritten: the record only lets a later run put a test after the commit, and
// a test it misses runs before the commit as every test did.
func noteReader() {
	record := envsetting.UncachedNeutral(ReadersEnvironment, "names where a gate's test run records the tests that resolve the data root, which changes nothing a test computes")
	if record == "" {
		return
	}
	callers := make([]uintptr, 128)
	frames := runtime.CallersFrames(callers[:runtime.Callers(3, callers)])
	outside, previous, line := "", "", ""
	for {
		frame, more := frames.Next()
		if frame.Function == "testing.tRunner" && previous != "" {
			pkg, name := splitFunction(previous)
			test, _, _ := strings.Cut(name, ".")
			line = pkg + "\t" + test
			break
		}
		if outside == "" && !resolution(frame.Function) && !strings.HasPrefix(frame.Function, "runtime.") {
			outside = frame.Function
		}
		previous = frame.Function
		if !more {
			break
		}
	}
	if line == "" {
		if outside == "" {
			return
		}
		pkg, _ := splitFunction(outside)
		line = pkg + "\t"
	}
	file, err := os.OpenFile(record, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return
	}
	_, _ = file.WriteString(line + "\n")
	_ = file.Close()
}

// resolution says function is one of this package's that resolve the data root for a caller.
func resolution(function string) bool {
	return function == "overgo/internal/dataroot.Resolve" || function == "overgo/internal/dataroot.ResolveEnvironment"
}

// splitFunction splits a function's full name, as runtime.Frame names it, into its package's import path, without an
// external test package's _test, and the rest of its name.
func splitFunction(function string) (pkg, name string) {
	slash := strings.LastIndex(function, "/")
	dot := strings.Index(function[slash+1:], ".")
	if dot < 0 {
		return function, ""
	}
	pkg, name = function[:slash+1+dot], function[slash+2+dot:]
	return strings.TrimSuffix(pkg, "_test"), name
}
