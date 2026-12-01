//go:build wholetree

// The reach invariants run the lane discovery over the repository, so go test would count the tree among this
// package's inputs: built apart, they run in the landing's invariants stage, and the commit tool's other tests are
// reused until their own code changes (test-reuse).

package landing

import (
	"go/build"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gosource"
	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// The lane sets reach rows name, each written once. Every lane a set names
// must be in the gate's or the cycle's table, so a renamed or removed lane
// fails the table rather than silently emptying the rows that name its set.
var (
	// servingLanes build or run what serves a model: the page at the gate,
	// and in the cycle the served-model journeys and the speech
	// acceptances.
	servingLanes = []string{"webui", "model-journey", "audio"}
	// browserOnlyLanes drive a browser and never the device. Every other
	// gate lane is a device lane, so a lane added to the gate's table counts
	// as one until it is named here.
	browserOnlyLanes = []string{"webui"}
)

// TestReachInvariants pins the boundaries between a changed path and the
// lanes it must never reach, and between a moved suite and the cycle lane
// that runs it, one row per invariant, all selected by one discovery over
// each real lane table, the way the lanes stage and validate -run select
// them. A row states what must never come back, a set of lanes the path
// stays out of, never the lanes it reaches today, so a lane it may
// legitimately reach later is no failure. A production row also holds every
// lane the path does reach to compiling it into that lane's production
// closure in the lane's build context, the code its tests build and run: a
// test import alone would make every such edit pay for a lane that never
// runs it, and the cure is moving the fixture that needs the import out of
// the lane or importing the smaller owner it uses. A row naming a cycle lane
// holds a suite moved off the gate: an edit to it must reach that lane, or
// the cycle would never run what the gate gave up. No gate lane builds with
// the cycle's tags, so a landing compiles none of the tests behind them.
//
// To pin a new boundary, add a row, never a test function: a representative
// path that exists, the named set it must not reach (add a set beside the
// others when none fits), whether only production code may carry it into a
// lane, the cycle lane that runs it when it is a moved suite, and the
// reason in one line.
func TestReachInvariants(t *testing.T) {
	t.Parallel()
	repo := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	// The gate lanes as a landing finds them in this checkout: the cuda lane reads its packages from the tree, so the
	// table alone holds none of them and no row would hold an edit off it.
	gates := testcheck.Must(lanesOf(repo))(t)
	everyLane := slices.Concat(gates, cycleLanes)
	for _, name := range slices.Concat(servingLanes, browserOnlyLanes) {
		if !slices.ContainsFunc(everyLane, func(candidate lane) bool { return candidate.name == name }) {
			t.Fatalf("no lane is named %s; the rows naming its set would hold nothing", name)
		}
	}
	for _, candidate := range everyLane {
		if slices.Contains(strings.Split(candidate.tags, ","), pairTag) {
			t.Errorf("lane %s builds with %s; it would answer the paired comparisons whole each time it runs", candidate.name, pairTag)
		}
	}
	if !slices.Contains(strings.Split(checkedTags, ","), pairTag) {
		t.Errorf("vet reads with %s, without %s; a paired comparison would go unchecked", checkedTags, pairTag)
	}
	var gateLanes, deviceLanes []string
	for _, candidate := range gates {
		if slices.ContainsFunc(strings.Split(candidate.tags, ","), func(tag string) bool { return slices.Contains(strings.Split(CycleTags, ","), tag) }) {
			t.Errorf("gate lane %s builds with the cycle's tags %s; a landing would run the suites the cycle owns", candidate.name, candidate.tags)
		}
		gateLanes = append(gateLanes, candidate.name)
		if !slices.Contains(browserOnlyLanes, candidate.name) {
			deviceLanes = append(deviceLanes, candidate.name)
		}
	}
	rows := []struct {
		path         string
		mustNotReach []string
		production   bool
		cycle        string
		reason       string
	}{
		{"skill.md", gateLanes, false, "", "skill.md is read only by governance and landing checks; editing it runs no device, browser or CUDA lane"},
		{"internal/plan/plan.go", deviceLanes, true, "", "the plan is the loop's work list; editing it runs no model or kernel"},
		{"internal/landing/landing.go", deviceLanes, true, "", "the gate chooses the lanes; no lane runs the gate"},
		{"internal/loop/driver.go", deviceLanes, true, "", "the loop driver dispatches rows; no speech model or CUDA suite runs it"},
		{"internal/scorecard/scorecard.go", deviceLanes, true, "", "the scorecard reads recorded evidence; it measures nothing on the device"},
		{"internal/devicegrad/windowed_attention_backward_cuda.go", servingLanes, false, "", "devicegrad holds kernels only trainers call, and no serving package links a trainer"},
		{"internal/densecausaltrain/train_resident_cuda.go", servingLanes, false, "", "the device dense-causal trainer is imported only by the commands that train"},
		{"internal/scratchtrain/resident_cuda.go", servingLanes, false, "", "the device scratch trainer is imported only by trainers, never by the model builder the server links"},
		{"internal/e4btrain/model.go", servingLanes, false, "", "E4B training is a trainer; serving E4B never links it"},
		{"internal/devicemath/cuda_scope_gpu.go", servingLanes, false, "", "no serving path calls devicemath; the served-model lanes link only host training"},
		{"cmd/server/main.go", gateLanes, false, "model-journey", "the served-model journeys build the server command and serve real models"},
		{"fixtures/rae/raw/decoder_latent.f32le", servingLanes, false, "models", "a manifest-named golden tensor reaches only the models lane that tests its manifest, never an audio or serving lane via a bare word (SQA-544, SQA-549)"},
	}
	gateReaches := testcheck.Must(discover(repo, gates...))(t)
	cycleReaches := testcheck.Must(discover(repo, cycleLanes...))(t)
	reaches := func(candidate lane, paths []string) bool {
		if slices.ContainsFunc(gates, func(gate lane) bool { return gate.name == candidate.name }) {
			return gateReaches(candidate, paths).by != ""
		}
		return cycleReaches(candidate, paths).by != ""
	}
	productions := map[string]gosource.BuildSelection{}
	for _, row := range rows {
		if _, err := os.Stat(filepath.Join(repo, filepath.FromSlash(row.path))); err != nil {
			t.Errorf("row %s holds nothing; point it at a path that still carries the boundary: %v", row.path, err)
			continue
		}
		if moved := slices.IndexFunc(cycleLanes, func(candidate lane) bool { return candidate.name == row.cycle }); row.cycle != "" && (moved < 0 || cycleReaches(cycleLanes[moved], []string{row.path}).by == "") {
			t.Errorf("an edit to %s reaches no cycle lane %s, so the cycle never runs what the gate gave up: %s", row.path, row.cycle, row.reason)
		}
		for _, candidate := range everyLane {
			switch {
			case !reaches(candidate, []string{row.path}):
			case slices.Contains(row.mustNotReach, candidate.name):
				t.Errorf("an edit to %s reaches lane %s: %s", row.path, candidate.name, row.reason)
			case row.production:
				production, listed := productions[candidate.name]
				if !listed {
					production = testcheck.Must(gosource.HostBuildClosure(repo, append([]string{"-tags", candidate.tags}, candidate.packages...)...))(t)
					productions[candidate.name] = production
				}
				if !production.Files[row.path] {
					t.Errorf("an edit to %s reaches lane %s only through a test import; move the fixture that needs it out of the lane or import the smaller owner it uses", row.path, candidate.name)
				}
			}
		}
	}
	// Derive real-model test boundaries directly from build constraints and
	// cycleLanes across internal/ and cmd/ (SQA-560): every modeltest-only test
	// file built on this OS stays off device gate lanes, and every one in a
	// package owned by cycleLanes reaches at least one cycle lane, so renaming
	// or retagging a test file never leaves a hand-kept list stale.
	cycleOwned := map[string]bool{}
	for _, candidate := range cycleLanes {
		if !slices.Contains(strings.Split(candidate.tags, ","), "modeltest") {
			continue
		}
		for _, pkg := range candidate.packages {
			cycleOwned[strings.TrimPrefix(pkg, "./")] = true
		}
	}
	snapshot := testcheck.Must(gosyntax.DiscoverGo(repo, "internal", "cmd"))(t)
	withModelTest, withoutModelTest := build.Default, build.Default
	withModelTest.BuildTags, withoutModelTest.BuildTags = []string{"modeltest"}, nil
	derived := 0
	for _, file := range snapshot.Files {
		if !file.Test {
			continue
		}
		dir, name := filepath.Join(repo, filepath.FromSlash(filepath.Dir(file.Path))), filepath.Base(file.Path)
		builtWith, _ := withModelTest.MatchFile(dir, name)
		builtWithout, _ := withoutModelTest.MatchFile(dir, name)
		if !builtWith || builtWithout {
			continue
		}
		derived++
		for _, candidate := range gates {
			if slices.Contains(deviceLanes, candidate.name) && gateReaches(candidate, []string{file.Path}).by != "" {
				t.Errorf("modeltest file %s reaches device gate lane %s", file.Path, candidate.name)
			}
		}
		if cycleOwned[filepath.ToSlash(filepath.Dir(file.Path))] && !slices.ContainsFunc(cycleLanes, func(candidate lane) bool { return cycleReaches(candidate, []string{file.Path}).by != "" }) {
			t.Errorf("modeltest file %s reaches no cycle lane, so the cycle would never run it", file.Path)
		}
	}
	if derived == 0 {
		t.Fatal("derived zero modeltest files; build-constraint discovery matched nothing")
	}
}
