package lanerunner

import (
	"maps"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gosource"
	"overgo/internal/testcheck"
)

// TestACommandsRunnerIsWhatItsContractReaches reads a fixture command file by file: its runner is the dispatch, the
// sweep that calls the method naming the contract, and what they reach by a name and by a type whose methods nothing
// spells; with them what every process of the command runs, an init function, a blank variable and a variable whose
// initializer calls into the package. Another mode's branch of the dispatch, what only it reaches, though a local of
// its function is spelled as the sweep is, and a function a variable wraps for later are none of it. A command without
// main, or in which nothing names the contract, is refused, so its sweep yields.
func TestACommandsRunnerIsWhatItsContractReaches(t *testing.T) {
	t.Parallel()
	const header = "package main\n"
	files := map[string]string{
		"main.go":      header + "func main() {\n\tswitch mode() {\n\tcase 1:\n\t\tsweep()\n\tdefault:\n\t\treport()\n\t}\n\tif mode() > 1 {\n\t\tpublish()\n\t}\n}\n",
		"mode.go":      header + "func mode() int { return 1 }\n",
		"sweep.go":     header + "func sweep() kept { return kept{clock{}.Turn()} }\nfunc publish() { sweep := lazy; println(sweep()) }\n",
		"clock.go":     header + "import lanes \"fixture/internal/plan\"\ntype clock struct{}\nfunc (clock) Turn() int { println(lanes.LanesPinnedEnvironment); return turned }\n",
		"turned.go":    header + "var turned = 1\n",
		"kept.go":      header + "type kept struct{ turn int }\n",
		"kept_text.go": header + "func (k kept) String() string { return text(k.turn) }\n",
		"text.go":      header + "func text(int) string { return \"\" }\n",
		"start.go":     header + "func init() { started() }\n",
		"started.go":   header + "func started() {}\n",
		"register.go":  header + "var registered = (register)()\n",
		"registers.go": header + "func register() int { return 1 }\n",
		"discard.go":   header + "var _ = blank\n",
		"blank.go":     header + "const blank = 1\n",
		"report.go":    header + "func report() { println(lazy(), plan) }\n",
		"lazy.go":      header + "import \"sync\"\nvar lazy = sync.OnceValue(func() int { return later() })\nvar plan struct{ LanesDueEnvironment int }\n",
		"later.go":     header + "func later() int { return 1 }\n",
	}
	other := []string{"report.go", "lazy.go", "later.go"}
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	for name, content := range files {
		testcheck.WriteTextFile(t, root, "cmd/tool/"+name, content)
	}
	cmd := gosource.Package{ImportPath: "fixture/cmd/tool", Dir: root + "/cmd/tool", GoFiles: slices.Sorted(maps.Keys(files))}
	surface := testcheck.Must(commandSurface(root, cmd))(t)
	for _, name := range cmd.GoFiles {
		if surface[name] == slices.Contains(other, name) {
			t.Errorf("the fixture command's %s is the runner's: %t; want only its other modes' %v outside it", name, surface[name], other)
		}
	}
	for _, without := range []string{"main.go", "clock.go"} {
		rest := cmd
		rest.GoFiles = slices.DeleteFunc(slices.Clone(cmd.GoFiles), func(name string) bool { return name == without })
		if surface, err := commandSurface(root, rest); err == nil {
			t.Errorf("a command without its %s read as the runner %v; want it refused, its sweep yielding", without, surface)
		}
	}
}

// TestTheCommandsOtherModesAreNoRunner holds the reading of this checkout's own two commands to the lanes' runner
// (SQA-930): what starts, schedules and yields a sweep is the runner's, and a parity, a report and a push are not.
func TestTheCommandsOtherModesAreNoRunner(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	changed := testcheck.Must(Changed(t.Context(), root))(t)
	commands := testcheck.Must(gosource.ListGraph(t.Context(), root, false, "./cmd/loop", "./cmd/validate"))(t)
	for index, expected := range []struct{ runner, other []string }{
		{[]string{"main.go", "lanes_run.go", "lanes_on_close.go", "land.go", "improve.go"}, []string{"push.go", "status.go", "evidence.go"}},
		{[]string{"main.go", "run.go", "lanes_yield.go", "lane_reach.go", "test_steps.go", "lane_walls.go", "selection.go"}, []string{"parity_vqa.go", "models_report.go", "scorecard.go", "restoration_controls.go", "capture.go", "cell_credit.go", "check_cycle.go", "failed_evaluations.go", "onboard.go", "trained.go", "upscale_reading.go", "bound_records.go", "projection_proof.go", "training_proof.go", "inventory.go", "judge_calibration.go", "smoke_oracles.go", "smoke_records.go", "reach.go"}},
	} {
		surface := map[string]bool{}
		for _, name := range commands[index].GoFiles {
			if changed(strings.TrimPrefix(commands[index].ImportPath, "overgo/") + "/" + name) {
				surface[name] = true
			}
		}
		for _, name := range expected.runner {
			if !surface[name] {
				t.Errorf("%s's %s is no part of the lanes' runner; want an edit to it to yield a pinned sweep", commands[index].ImportPath, name)
			}
		}
		for _, name := range expected.other {
			if !slices.Contains(commands[index].GoFiles, name) || surface[name] {
				t.Errorf("%s's %s counts as the lanes' runner, or the command has no such file; want a pinned sweep to run on through an edit to it", commands[index].ImportPath, name)
			}
		}
		t.Logf("%s: %d of %d files: %v", commands[index].ImportPath, len(surface), len(commands[index].GoFiles), slices.Sorted(maps.Keys(surface)))
	}
}
