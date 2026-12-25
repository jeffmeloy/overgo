package lanerunner

import (
	"os"
	"os/exec"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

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
