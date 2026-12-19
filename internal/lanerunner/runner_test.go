package lanerunner

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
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

// TestAnOlderCheckoutIsMeasuredUnderItsOwnIdentities holds a run that measures an older commit to the newer validate and
// the older identities. The older commit's own validate cannot read a scorecard published after it, so the run's is
// built from Source; what it starts there is the older code, and stamped with the newer tree's identities its answers
// would be kept, and read again, as the newer code's.
func TestAnOlderCheckoutIsMeasuredUnderItsOwnIdentities(t *testing.T) {
	t.Parallel()
	tree := func(name string) string {
		root := t.TempDir()
		for file, content := range map[string]string{
			"go.mod":                                "module fixture\n\ngo 1.26\n",
			"internal/mediacapability/catalog.go":   "package mediacapability\n\nimport (\n\t_ \"fixture/internal/capabilityruntime\"\n\t_ \"fixture/internal/speech\"\n)\n",
			"internal/capabilityruntime/runtime.go": "package capabilityruntime\n",
			"internal/speech/speech.go":             "package speech // " + name + "\n",
			"internal/inferencesurface/stamp.go":    "package inferencesurface\n\nvar stamp string\n\nfunc Stamp() string { return stamp }\n",
			"cmd/validate/main.go":                  "package main\n\nimport \"fixture/internal/inferencesurface\"\n\nfunc main() { print(\"" + name + " \", inferencesurface.Stamp()) }\n",
			"kernels/manifest.json":                 "{}",
			"kernels/cuda/ops.cu":                   "",
		} {
			testcheck.WriteTextFile(t, root, file, content)
		}
		for _, arguments := range [][]string{{"init", "-q"}, {"add", "-A"}, {"commit", "-q", "-m", name}} {
			command := exec.CommandContext(t.Context(), "git", append([]string{"-C", root, "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "core.hooksPath="}, arguments...)...)
			if output, err := command.CombinedOutput(); err != nil {
				t.Fatalf("git %v: %v %s", arguments, err, output)
			}
		}
		return root
	}
	older, newer := tree("older"), tree("newer")
	said := func(source, checkout string) (string, string) {
		builds := Builds{Source: source}
		binary := testcheck.Must(builds.Binary(t.Context(), checkout, os.Environ()))(t)
		output := testcheck.Must(exec.CommandContext(t.Context(), binary).CombinedOutput())(t)
		testcheck.NoError(t, builds.Remove())
		name, stamp, _ := strings.Cut(string(output), " ")
		return name, stamp
	}
	_, olderStamp := said("", older)
	_, newerStamp := said("", newer)
	if olderStamp == "" || olderStamp == newerStamp {
		t.Fatalf("the trees' own builds carry the identities %q and %q; want one each, and not the same", olderStamp, newerStamp)
	}
	if name, stamp := said(newer, older); name != "newer" || stamp != olderStamp {
		t.Errorf("the older tree is measured by the %s validate under %q; want the newer one under the older tree's %q", name, stamp, olderStamp)
	}
}
