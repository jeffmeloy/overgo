package testcheck

import (
	"os"
	"syscall"
	"testing"
)

// parallelGuard is the setting SetenvUnlogged sets through t.Setenv for testing's guard alone, which refuses a parallel
// test that sets the environment. go test is started without it, so the read t.Setenv logs of it keys a kept pass on
// nothing that changes from one run to the next.
const parallelGuard = "OVERGO_TEST_SETS_ENVIRONMENT"

// SetenvUnlogged sets the environment variable name to value for the test t, and puts back what it held, or that it
// was unset, as the test ends, as t.Setenv does, without reading it through os. t.Setenv reads the old value with
// os.LookupEnv, which the run's test log (-test.testlogfile) names, and go test keys the pass it keeps on the value the
// name held where go test was started: a test that set the turns a landing holds (processcontrol.TurnEnvironment),
// which name the landing's own process, missed the cache at every landing (SQA-609, SQA-750; suitetest.OwnReads refuses
// that read). Like t.Setenv, it panics in a parallel test, and the test cannot be made parallel after it.
func SetenvUnlogged(t testing.TB, name, value string) {
	t.Helper()
	t.Setenv(parallelGuard, name)
	old, held := syscall.Getenv(name)
	NoError(t, os.Setenv(name, value))
	t.Cleanup(func() {
		if held {
			NoError(t, os.Setenv(name, old))
			return
		}
		NoError(t, os.Unsetenv(name))
	})
}
