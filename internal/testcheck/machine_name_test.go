package testcheck

import (
	"fmt"
	"os"
	"os/exec"
	"slices"
	"strings"
	"testing"
)

// machineNameAsked names, to a process of this test binary, the stem whose machine name it prints (TestMachineNameSaid).
const machineNameAsked = "OVERGO_TEST_MACHINE_NAME_ASKED"

// TestMachineNameSaid prints the machine name of the stem its starter asks for, and is no test otherwise.
func TestMachineNameSaid(t *testing.T) {
	if stem := os.Getenv(machineNameAsked); stem != "" {
		fmt.Printf("name=%s\n", MachineName(stem))
	}
}

// TestAMachineNameIsOneTestRunsOwn holds a test's machine names to its own run: a process the run starts with its
// environment gives a stem the name the run gives it, so they meet at the one turn or resource, and a run started apart
// gives it another, so no two runs of a test on one host wait on each other (MachineName).
func TestAMachineNameIsOneTestRunsOwn(t *testing.T) {
	t.Parallel()
	const stem = "one-runs-own"
	said := func(environment []string) string {
		asked := exec.Command(os.Args[0], "-test.run=^TestMachineNameSaid$")
		asked.Env = append(environment, machineNameAsked+"="+stem)
		for line := range strings.Lines(string(Must(asked.Output())(t))) {
			if name, found := strings.CutPrefix(strings.TrimSpace(line), "name="); found {
				return name
			}
		}
		t.Fatal("the started process said no machine name")
		return ""
	}
	mine := MachineName(stem)
	if again := MachineName(stem); again != mine {
		t.Fatalf("one process names %q %q and then %q", stem, mine, again)
	}
	if other := MachineName("another"); other == mine {
		t.Fatalf("two stems share the name %q", mine)
	}
	if started := said(os.Environ()); started != mine {
		t.Fatalf("a process this run started names %q %q; the run names it %q", stem, started, mine)
	}
	apart := slices.DeleteFunc(os.Environ(), func(setting string) bool {
		return strings.HasPrefix(setting, machineScopeEnvironment+"=")
	})
	if other := said(apart); other == mine {
		t.Fatalf("a run started apart names %q %q, as this run does", stem, other)
	}
}
