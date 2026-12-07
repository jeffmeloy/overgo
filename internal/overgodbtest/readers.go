package overgodbtest

import (
	"os"
	"runtime"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/envsetting"
)

// noteRead appends, where dataroot.ReadersEnvironment names a file, the top-level test t is or runs under, its
// package's import path and path, which it read: a file it stages or a store it opens. The package is that of the
// function testing.tRunner called, read from the goroutine's frames; a read outside any test's goroutine writes
// nothing, so its test runs before the commit as every test did (SQA-649). A line that cannot be written is left
// unwritten for the same reason.
func noteRead(t testing.TB, path string) {
	record := envsetting.UncachedNeutral(dataroot.ReadersEnvironment, "names where a gate's test run records the tests that read its data root, which changes nothing a test computes")
	test, _, _ := strings.Cut(t.Name(), "/")
	if record == "" || !strings.HasPrefix(test, "Test") {
		return
	}
	pkg := testPackage()
	if pkg == "" {
		return
	}
	file, err := os.OpenFile(record, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return
	}
	_, _ = file.WriteString(pkg + "\t" + test + "\t" + path + "\n")
	_ = file.Close()
}

// testPackage is the import path of the package whose function testing.tRunner called on this goroutine, without an
// external test package's _test, or empty where no test runs it.
func testPackage() string {
	callers := make([]uintptr, 128)
	frames := runtime.CallersFrames(callers[:runtime.Callers(2, callers)])
	previous := ""
	for {
		frame, more := frames.Next()
		if frame.Function == "testing.tRunner" {
			slash := strings.LastIndex(previous, "/")
			dot := strings.Index(previous[slash+1:], ".")
			if previous == "" || dot < 0 {
				return ""
			}
			return strings.TrimSuffix(previous[:slash+1+dot], "_test")
		}
		previous = frame.Function
		if !more {
			return ""
		}
	}
}
