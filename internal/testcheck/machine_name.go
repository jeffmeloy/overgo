package testcheck

import (
	"os"
	"strconv"
	"sync"
	"syscall"
	"time"
)

// machineScopeEnvironment carries the scope of a test run's machine names (MachineName) to the processes it starts.
const machineScopeEnvironment = "OVERGO_TEST_MACHINE_SCOPE"

// machineScope is the scope of this process's machine names: the one its starter passed down, or one of its own, which
// it then passes down in turn. It is read and set without os, so no test log names it and no kept pass is keyed on it.
var machineScope = sync.OnceValue(func() string {
	if scope, held := syscall.Getenv(machineScopeEnvironment); held && scope != "" {
		return scope
	}
	scope := strconv.Itoa(os.Getpid()) + "-" + strconv.FormatInt(time.Now().UnixNano(), 36)
	if err := syscall.Setenv(machineScopeEnvironment, scope); err != nil {
		panic(err)
	}
	return scope
})

// MachineNamePrefix begins every machine name a test invents (MachineName).
const MachineNamePrefix = "overgo-test-"

// MachineName is the name a test gives a machine-wide resource or turn it invents (processcontrol, quietmachine): stem
// under the scope of the test run, which the run's first process makes and every process it starts with its environment
// inherits. Machine-wide names meet every process on the host, so a test that named one by a fixed word met the same
// test run from another checkout: two runs of TestALandingBesideARunWaitsOnlyForTheDevice each held a side of the one
// quiet machine while one waited for the other's turn, and thirteen suites of internal/landing in as many checkouts
// stood until their ten-minute limits on 2026-12-12.
func MachineName(stem string) string { return MachineNamePrefix + stem + "-" + machineScope() }
