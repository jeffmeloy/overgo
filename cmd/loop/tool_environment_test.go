package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// TestADetachedRunnerOutlivesItsStartersTemporaryFolder verifies that the environment the gate and the detached
// lanes runner are given keeps their temporary files in the data root's gate folder, never in the folder of the
// session that started them, so removing the session's folder takes nothing from under them (SQA-647).
func TestADetachedRunnerOutlivesItsStartersTemporaryFolder(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	session := filepath.Join(t.TempDir(), "run-session")
	testcheck.NoError(t, os.MkdirAll(session, 0o755))
	environ := []string{"TMPDIR=" + session, "GOTMPDIR=" + session, "TEMP=" + session, "TMP=" + session}
	gateTemp, environment, err := toolEnvironment(environ, map[string]string{dataroot.Env: root})
	testcheck.NoError(t, err)
	t.Cleanup(func() { testcheck.NoError(t, gateTemp.Release()) })
	testcheck.NoError(t, os.RemoveAll(session))
	want := filepath.Join(dataroot.ForBase(root).Scratch(), "overgo-gate-tmp")
	for _, name := range []string{"TMPDIR", "GOTMPDIR", "TEMP", "TMP"} {
		value := ""
		for _, entry := range environment {
			if setting, rest, ok := strings.Cut(entry, "="); ok && strings.EqualFold(setting, name) {
				value = rest
			}
		}
		if value != want {
			t.Fatalf("%s = %q, want the data root's gate folder %q", name, value, want)
		}
		if info, err := os.Stat(value); err != nil || !info.IsDir() {
			t.Fatalf("%s's folder %s went with the session's: %v", name, value, err)
		}
	}
	if _, _, err := toolEnvironment(environ, nil); err == nil {
		t.Fatal("a session and configuration naming no data root were given a temporary folder")
	}
}
