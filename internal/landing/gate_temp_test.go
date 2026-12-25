package landing

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// TestTheGateWorksOnTheDataRootsFilesystem verifies that the gate's tests are given one temporary folder in the data
// root's scratch, at the same path on every call whatever folder the session had or its shell stood in, and that a
// session naming no data root stops the gate rather than falling back to another folder.
func TestTheGateWorksOnTheDataRootsFilesystem(t *testing.T) {
	t.Parallel()
	root, session := t.TempDir(), t.TempDir()
	base := []string{dataroot.Env + "=" + root, "TMPDIR=" + session, "GOTMPDIR=" + session, "TEMP=" + session, "TMP=" + session, "PWD=" + session, "OLDPWD=" + session, "OVERGO_CUDA_TEST=" + session, "OVERGO_PROBE_TEST=" + session, "GOENV=" + session, "GOWORK=" + session, "PATH=" + os.Getenv("PATH")}
	for _, name := range sessionEnvironment {
		base = append(base, name+"=the-calling-session")
	}
	want := filepath.Join(root, "scratch", "overgo-gate-tmp")
	for range 2 {
		gateTemp := testcheck.Must(HoldGateTemp(base))(t)
		environment := testcheck.Must(stableTestEnvironment(gateTemp, base))(t)
		testcheck.NoError(t, gateTemp.Release())
		for _, name := range []string{"TMPDIR", "GOTMPDIR", "TEMP", "TMP"} {
			if got := envLookup(environment, name); got != want {
				t.Fatalf("%s = %q, want the data root's %q", name, got, want)
			}
		}
		for _, name := range sessionEnvironment {
			if got := envLookup(environment, name); got != "" {
				t.Fatalf("the gate's tests run as the calling session: %s = %q (SQA-923)", name, got)
			}
		}
		for _, entry := range environment {
			if strings.Contains(entry, session) {
				t.Fatalf("the gate's environment still names the session's folder: %s", entry)
			}
		}
	}
	if info, err := os.Stat(want); err != nil || !info.IsDir() {
		t.Fatalf("the gate's temporary folder %s was not made: %v", want, err)
	}
	if _, err := HoldGateTemp([]string{"TMPDIR=" + session}); err == nil || !strings.Contains(err.Error(), dataroot.Env) {
		t.Fatalf("a session naming no data root was given a temporary folder: %v", err)
	}
}
