package lanerunner

import (
	"os/exec"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestRunnerReachAgreesForRelativeAndAbsoluteRoots holds the runner's reach to one reading however its checkout is
// named (SQA-930). A sweep the runner starts in its worktree names the checkout ".", go list names each package's
// folder from the file system's root, and no path leads from the one to the other: on 2026-12-19 the cycle's sweep
// could not verify its runner and yielded to a landing that changed none of it. Read from "." and from the folder's
// full name, in a checkout and in a linked worktree of it, the runner is the lanes' package, what it imports, each
// command's entry and sweep and a file a command gained or lost, and neither a command's other mode nor the product.
func TestRunnerReachAgreesForRelativeAndAbsoluteRoots(t *testing.T) {
	// Serial: the sweep's reading starts from the working directory.
	const entry = "package main\nimport (\n\"os\"\n\"fixture/internal/lanerunner\"\n\"fixture/internal/plan\"\n)\nfunc main() { println(os.Getenv(plan.LanesDueEnvironment), lanerunner.Pinned) }\n"
	root := t.TempDir()
	for name, content := range map[string]string{
		"go.mod":                       "module fixture\n\ngo 1.26\n",
		"cmd/loop/main.go":             entry,
		"cmd/loop/status.go":           "package main\nfunc status() string { return \"quiet\" }\n",
		"cmd/validate/main.go":         entry,
		"cmd/validate/parity.go":       "package main\nimport \"fixture/product\"\nfunc parity() int { return product.Value() }\n",
		"internal/plan/plan.go":        "package plan\nconst LanesDueEnvironment = \"OVERGO_LANES_DUE\"\n",
		"internal/lanerunner/lanes.go": "package lanerunner\nimport \"fixture/internal/turn\"\nconst Pinned = turn.Foreground\n",
		"internal/turn/turn.go":        "package turn\nconst Foreground = false\n",
		"product/product.go":           "package product\nfunc Value() int { return 1 }\n",
	} {
		testcheck.WriteTextFile(t, root, name, content)
	}
	linked := filepath.Join(t.TempDir(), "linked")
	for _, arguments := range [][]string{{"init", "-q"}, {"add", "-A"}, {"commit", "-q", "-m", "fixture"}, {"worktree", "add", "-q", "--detach", linked}} {
		command := exec.CommandContext(t.Context(), "git", append([]string{"-C", root, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "core.hooksPath="}, arguments...)...)
		if output, err := command.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v %s", arguments, err, output)
		}
	}
	runner := map[string]bool{
		"go.mod":                       true,
		"internal/lanerunner/lanes.go": true,
		"internal/turn/turn.go":        true,
		"cmd/loop/main.go":             true,
		"cmd/validate/main.go":         true,
		"cmd/validate/added.go":        true,
		"cmd/loop/status.go":           false,
		"cmd/validate/parity.go":       false,
		"product/product.go":           false,
		"product/removed.go":           false,
	}
	for _, checkout := range []string{root, linked} {
		named, err := Changed(t.Context(), checkout)
		if err != nil {
			t.Fatalf("the runner of %s, named in full: %v", checkout, err)
		}
		t.Chdir(checkout)
		here, err := Changed(t.Context(), ".")
		if err != nil {
			t.Fatalf("the runner of %s, read from inside it as \".\": %v; want the reading its full name gives", checkout, err)
		}
		for file, want := range runner {
			if here(file) != want || named(file) != want {
				t.Errorf("%s changes the runner of %s: %t read from \".\", %t by its full name; want %t by both", file, checkout, here(file), named(file), want)
			}
		}
	}
}
