package landing

import (
	"context"
	"os"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"overgo/internal/testcheck"
)

// fixtureRuntime is a runtime a fixture lane's tests share: it counts its ends, and says what it wrote.
type fixtureRuntime struct{ ended *atomic.Int32 }

func (fixtureRuntime) Environment() string { return "FIXTURE_RUNTIME=the run's own" }
func (fixtureRuntime) Output() string      { return "the runtime's last words" }
func (runtime fixtureRuntime) Close() error {
	runtime.ended.Add(1)
	return nil
}

// TestALaneRunSharesItsRuntimeWithItsTests holds a lane whose tests share a runtime (lane.shared, SQA-760: the webui
// lane's browser) to starting one for each place its tests run side by side in, however many packages and tests the run
// has, and handing it to each test's process by its environment: two tests side by side start two, and a third, in the
// next package, runs on the first of them. The run ends them once its tests have ended, passed or failed, and the
// landing's log shows what each wrote where the run failed. The webui lane's tests share its browser.
func TestALaneRunSharesItsRuntimeWithItsTests(t *testing.T) {
	t.Parallel()
	table := hostLanes()
	if webui := table[slices.IndexFunc(table, func(candidate lane) bool { return candidate.name == "webui" })]; webui.shared == nil {
		t.Error("the webui lane's browser tests share no browser")
	}
	handed := "package p\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\nfunc Test%s(t *testing.T) {\n\tt.Parallel()\n\tif os.Getenv(\"FIXTURE_RUNTIME\") != \"the run's own\" {\n\t\tt.Fatal(\"the run's runtime was not handed to the test\")\n\t}\n}\n"
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "a/a_test.go", strings.ReplaceAll(handed, "%s", "First")+strings.ReplaceAll(handed[strings.Index(handed, "func"):], "%s", "Second"))
	testcheck.WriteTextFile(t, root, "b/b_test.go", strings.ReplaceAll(strings.ReplaceAll(handed, "package p", "package q"), "%s", "Third"))
	testcheck.WriteTextFile(t, root, "c/c_test.go", "package c\n\nimport \"testing\"\n\nfunc TestFails(t *testing.T) { t.Fatal(\"broken\") }\n")
	var started, ended atomic.Int32
	shared := lane{name: "webui", command: []string{"test", "-json", "-count=1"}, shared: func(context.Context) (laneRuntime, error) {
		started.Add(1)
		return fixtureRuntime{ended: &ended}, nil
	}}
	log := newOverrunLog()
	l := &landing{Options: Options{Repo: root, Log: log}, scratch: t.TempDir()}
	ran := testcheck.Must(l.laneRun(t.Context(), shared, os.Environ(), []string{"./a", "./b"}, map[string][]string{"./a": {"TestFirst", "TestSecond"}, "./b": {"TestThird"}}))(t)
	if len(ran.passed) != 3 || started.Load() != 2 || ended.Load() != 2 {
		t.Errorf("a run of three tests in two packages, two side by side, passed %v, started %d runtimes and ended %d; want all three passed on two, both ended", ran.passed, started.Load(), ended.Load())
	}
	if strings.Contains(log.String(), "last words") {
		t.Errorf("a run that passed logged its runtime's output: %s", log.String())
	}
	for _, key := range []string{"fixture/a TestFirst", "fixture/a TestSecond", "fixture/b TestThird"} {
		timing := l.verified[key].Browser
		if timing.Process <= 0 || timing.Coverage <= 0 || timing.Setup <= 0 || (timing.Startup > 0) != strings.HasPrefix(key, "fixture/a ") {
			t.Errorf("%s: browser clocks %+v, want a startup only on first use of each place", key, timing)
		}
	}
	if _, err := l.laneRun(t.Context(), shared, os.Environ(), []string{"./c"}, map[string][]string{"./c": {"TestFails"}}); err == nil || !strings.Contains(err.Error(), "TestFails") {
		t.Fatalf("a failing test passed its run (%v); want it refused by name", err)
	}
	if started.Load() != 3 || ended.Load() != 3 || !strings.Contains(log.String(), "the runtime's last words") {
		t.Errorf("a failed run of one test brought the runtimes started to %d and ended to %d, logging %q; want its one ended and its output logged", started.Load(), ended.Load(), log.String())
	}
}
