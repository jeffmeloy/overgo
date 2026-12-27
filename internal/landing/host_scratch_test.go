package landing

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestHostScratchHonorsSpaceCleanupAndFallback runs the gate's native test stage over a measured package,
// a durability package and an unknown one. Each test leaves behind its choice of scratch and a stopped run's
// debris. A session pointing at a checkout must never put a fixture's process records in that checkout.
func TestHostScratchHonorsSpaceCleanupAndFallback(t *testing.T) {
	const probe = `package probe
import ("fmt";"os";"path/filepath";"testing")
func TestScratch(t *testing.T) {
	dir:=os.TempDir()
	for _,key:=range []string{"GOTMPDIR","TEMP","TMP"} {
		if os.Getenv(key)!=dir {t.Fatalf("%s differs from TMPDIR",key)}
	}
	if filepath.Dir(filepath.Dir(t.TempDir()))!=dir {t.Fatal("test and tool scratch differ")}
	fmt.Println("chosen",dir)
	if _,err:=os.MkdirTemp(dir,"aborted-");err!=nil{t.Fatal(err)}
}
`
	fixture := newRepoFixture(t, map[string]string{
		"go.mod":                          "module overgo\n\ngo 1.26\n",
		"cmd/validate/place_test.go":      probe,
		"internal/overgodb/place_test.go": probe,
		"other/place_test.go":             probe,
	})
	other := newRepoFixture(t, nil)
	link := filepath.Join(t.TempDir(), "linked")
	testcheck.NoError(t, os.Symlink(other.repo, link))
	for _, root := range []string{fixture.repo, link} {
		if held, err := HoldGateTemp([]string{dataroot.Env + "=" + root}); err == nil {
			_ = held.Release()
			t.Fatalf("gate accepted scratch inside a checkout through %s", root)
		}
	}
	for _, key := range []string{"TMPDIR", "GOTMPDIR", "TMP", "TEMP", "XDG_RUNTIME_DIR"} {
		t.Setenv(key, other.repo)
	}
	t.Setenv("GOFLAGS", trimmedBuilds)
	gate := testcheck.Must(HoldGateTemp(nil))(t)
	defer gate.Release()
	disk := gate.Dir()
	run := func(free uint64) string {
		t.Helper()
		var log strings.Builder
		l := &landing{Options: Options{Repo: fixture.repo, Log: &log, Free: func(string) (uint64, error) { return free, nil }}, details: map[string]string{}}
		output := testcheck.Must(l.goTests(t.Context(), "test", []string{"./..."}))(t)
		chosen := map[string]string{}
		for line := range strings.Lines(output) {
			var event struct{ Package, Output string }
			testcheck.NoError(t, json.Unmarshal([]byte(line), &event))
			if path, ok := strings.CutPrefix(event.Output, "chosen "); ok {
				chosen[event.Package] = strings.TrimSpace(path)
			}
		}
		for _, pkg := range []string{"overgo/internal/overgodb", "overgo/other"} {
			if got := chosen[pkg]; got != disk {
				t.Fatalf("%s used %q, want %q", pkg, got, disk)
			}
		}
		if len(l.passed[""]) != 3 {
			t.Fatalf("lost or duplicated a package: %v", l.passed)
		}
		got := chosen["overgo/cmd/validate"]
		if got == "" || (got == disk) != strings.Contains(log.String(), "host tests use disk scratch") {
			t.Fatalf("validate ran with scratch %q, gate said %q", got, log.String())
		}
		t.Logf("validate used %s, %s", got, log.String())
		return got
	}
	if got := run(0); got != disk {
		t.Fatalf("low space chose %q, want %q", got, disk)
	}
	// The host may have no suitable tmpfs, or an enclosing landing may already hold it.
	memory := run(gibibyte)
	if memory == disk {
		return
	}
	if strings.HasPrefix(memory, other.repo) || strings.HasPrefix(memory, fixture.repo) {
		t.Fatalf("checkout selected: %s", memory)
	}
	lock, err := processlock.Acquire(gateTempLock(memory), 0o600)
	if errors.Is(err, processlock.ErrBusy) {
		t.Log("another landing took the released folder")
		return
	}
	testcheck.NoError(t, err)
	defer lock.Close()
	if entries, err := os.ReadDir(memory); err != nil || len(entries) != 0 {
		t.Fatalf("leftovers after release: %v, %v", entries, err)
	}
	stopped := testcheck.Must(os.MkdirTemp(memory, "aborted-"))(t)
	if got := run(gibibyte); got != disk {
		t.Fatalf("live owner displaced by %q", got)
	}
	testcheck.NoError(t, lock.Close())
	if _, err := os.Stat(stopped); err != nil {
		t.Fatal("live scratch was removed", err)
	}
	if got := run(gibibyte); got != memory {
		t.Fatalf("scratch moved from %q to %q", memory, got)
	}
	if _, err := os.Stat(stopped); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("interrupted scratch remains: %v", err)
	}
	fixture.write("cmd/validate/place_test.go", probe+"\nfunc TestBroken(t *testing.T) { t.Fatal(\"planted failure\") }\n")
	l := &landing{Options: Options{Repo: fixture.repo, Free: VolumeFree}, details: map[string]string{}}
	if err := l.test(t.Context()); err == nil || !strings.Contains(err.Error(), "TestBroken") {
		t.Fatalf("lost the failed package: %v", err)
	}
}
