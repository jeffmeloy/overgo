package testcheck

import (
	"syscall"
	"testing"
)

// TestSetenvUnloggedPutsTheSettingBack holds SetenvUnlogged to t.Setenv's contract (SQA-750): a setting it sets holds
// the value for the test, and as the test ends holds what it held before, or is unset where it was unset; and a test
// that sets one cannot be made parallel. That it logs no read of the setting is held where the log is read, by
// suitetest's TestOwnReadsRefusesTheTurnEnvironment.
func TestSetenvUnloggedPutsTheSettingBack(t *testing.T) {
	const set, unset = "OVERGO_TEST_SETENV_UNLOGGED_SET", "OVERGO_TEST_SETENV_UNLOGGED_UNSET"
	SetenvUnlogged(t, set, "before")
	if _, held := syscall.Getenv(unset); held {
		t.Fatalf("%s is set where the test starts; want it unset", unset)
	}
	t.Run("sets", func(t *testing.T) {
		SetenvUnlogged(t, set, "during")
		SetenvUnlogged(t, unset, "")
		for name, want := range map[string]string{set: "during", unset: ""} {
			if value, held := syscall.Getenv(name); !held || value != want {
				t.Errorf("%s reads %q (set %t) in the test that set it; want %q", name, value, held, want)
			}
		}
		defer func() {
			if recover() == nil {
				t.Error("a test that set the environment was made parallel")
			}
		}()
		t.Parallel()
	})
	if value, held := syscall.Getenv(set); !held || value != "before" {
		t.Errorf("%s reads %q (set %t) once the test that set it ended; want %q, what it held before", set, value, held, "before")
	}
	if value, held := syscall.Getenv(unset); held {
		t.Errorf("%s reads %q once the test that set it ended; want it unset, as it was before", unset, value)
	}
}
