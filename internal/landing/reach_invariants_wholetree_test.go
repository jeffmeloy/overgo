//go:build wholetree

// The reach invariants run the lane discovery over the repository, so go test would count the tree among this
// package's inputs: built apart, they run in the landing's invariants stage, and the commit tool's other tests are
// reused until their own code changes (test-reuse).

package landing

import (
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	"overgo/internal/gosource"
	"overgo/internal/testcheck"
)

// The lane sets reach rows name, each written once. Every lane a set names
// must be in the gate's or the cycle's table, so a renamed or removed lane
// fails the table rather than silently emptying the rows that name its set.
var (
	// servingLanes build or run what serves a model: the page at the gate,
	// and in the cycle the served-model journeys.
	servingLanes = []string{"webui", "model-journey"}
	// kernelLanes run synthetic CUDA kernel and trainer suites, never plan or
	// gate tooling.
	kernelLanes = []string{"cuda"}
	// hostOnlyLanes drive a browser or host-only model suites and never the device.
	hostOnlyLanes = []string{"webui", "models-host"}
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
	// The lanes as a landing finds them in this checkout: the cuda lane reads its packages from the tree, so the table
	// alone holds none of them and no row would hold an edit off it. The gate's are those it runs, the cycle's those the
	// re-test runs.
	everyLane := testcheck.Must(lanesOf(t.Context(), repo))(t)
	gates := slices.DeleteFunc(slices.Clone(everyLane), func(candidate lane) bool { return !candidate.gateOnly })
	cycles := slices.DeleteFunc(slices.Clone(everyLane), func(candidate lane) bool { return candidate.gateOnly })
	for _, name := range slices.Concat(servingLanes, kernelLanes, hostOnlyLanes) {
		if !slices.ContainsFunc(everyLane, func(candidate lane) bool { return candidate.name == name }) {
			t.Fatalf("no lane is named %s; the rows naming its set would hold nothing", name)
		}
	}
	var gateLanes []string
	for _, candidate := range gates {
		gateLanes = append(gateLanes, candidate.name)
	}
	rows := []struct {
		path         string
		mustNotReach []string
		production   bool
		cycle        string
		reason       string
	}{
		{"skill.md", gateLanes, false, "", "skill.md is read only by governance and landing checks; editing it runs no device, browser, CUDA or model lane"},
		{"internal/plan/plan.go", kernelLanes, true, "", "the plan is the loop's work list; editing it runs no kernel or synthetic CUDA lane"},
		{"internal/landing/landing.go", kernelLanes, true, "", "the gate chooses the lanes; no kernel or synthetic CUDA lane runs the gate"},
		{"internal/loop/improve.go", kernelLanes, true, "", "the loop's measurement cycle files rows; no kernel or synthetic CUDA lane runs it"},
		{"internal/scorecard/scorecard.go", kernelLanes, true, "", "the scorecard reads recorded evidence; it measures nothing on the device"},
		{"internal/devicegrad/windowed_attention_backward_cuda.go", servingLanes, false, "", "devicegrad holds kernels only trainers call, and no serving package links a trainer"},
		{"internal/densecausaltrain/train_resident_cuda.go", servingLanes, false, "", "the device dense-causal trainer is imported only by the commands that train"},
		{"internal/scratchtrain/resident_cuda.go", servingLanes, false, "", "the device scratch trainer is imported only by trainers, never by the model builder the server links"},
		{"internal/e4btrain/model.go", servingLanes, false, "", "E4B training is a trainer; serving E4B never links it"},
		{"internal/devicemath/cuda_scope_gpu.go", servingLanes, false, "", "no serving path calls devicemath; the served-model lanes link only host training"},
		{"cmd/server/main.go", kernelLanes, false, "model-journey", "the served-model journeys build the server command and serve real models"},
		{"fixtures/rae/raw/decoder_latent.f32le", servingLanes, false, "models", "a manifest-named golden tensor reaches only the models lane that tests its manifest, never a serving lane via a bare word (SQA-544, SQA-549)"},
	}
	// One census of what reads each document serves both tables, as one landing's serves its stages.
	readers := sync.OnceValues(func() (map[string][]string, error) { return documentReaders(repo) })
	gateReaches := testcheck.Must(discover(repo, readers, gates...))(t)
	cycleReaches := testcheck.Must(discover(repo, readers, cycles...))(t)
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
		if moved := slices.IndexFunc(cycles, func(candidate lane) bool { return candidate.name == row.cycle }); row.cycle != "" && (moved < 0 || cycleReaches(cycles[moved], []string{row.path}).by == "") {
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
}
