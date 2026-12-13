//go:build wholetree

// The web UI layer's import check lists the package graph of internal/server, so go test would key this package's
// suite on the whole closure: built apart, it runs in the landing's invariants stage.

package server

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/gosource"
	"overgo/internal/testcheck"
)

// deviceRuntime is the root of the device runtime: every package that runs a model on the card (the inference runner,
// the projector, the graph runtime, the trainers, the media runtimes) reaches it.
const deviceRuntime = "overgo/internal/cuda/"

// runtimeStillWired are the packages internal/server still imports that reach the device runtime, each with what it
// wires in: the workspaces whose concrete runtime moves out of the web UI layer next. An entry the server no longer
// imports, or that reaches no device runtime package, fails the check, so the list only shrinks.
var runtimeStillWired = map[string]string{
	"overgo/internal/evaluation":        "the evaluation workspace's campaign and the catalog's latest evidence",
	"overgo/internal/modelbuilder":      "the model builder workspace's scratch session",
	"overgo/internal/speechrecognition": "the transcription workspace's speech sessions",
	"overgo/internal/trainingworkflow":  "the training and SFT workspaces' runs and previews",
}

// TestTheWebUILayerImportsNoRuntime holds internal/server, the HTTP and web UI layer, to speaking the runtime through
// the vocabulary beneath it (runtime-types-apart): each package it imports reaches no device runtime package, but the
// workspaces' runtimes still wired in (runtimeStillWired). The server had imported inference, projector and
// cuda/driver for their request and reading types; capabilityruntime reached CUDA through the library names dynlib
// held, agentloop through three chat constants, and discovery through the projector a converter opened after writing
// it. Those types live in modelapi and devicestats now, the names in devicelibraries, and the command that writes a
// projector opens it.
func TestTheWebUILayerImportsNoRuntime(t *testing.T) {
	t.Parallel()
	graph := testcheck.Must(gosource.ListGraph(t.Context(), testcheck.RepoRoot(t), true, "./internal/server"))(t)
	reaches := map[string]string{}
	var imports []string
	for _, pkg := range graph {
		for _, dependency := range append([]string{pkg.ImportPath}, pkg.Deps...) {
			if strings.HasPrefix(dependency, deviceRuntime) {
				reaches[pkg.ImportPath] = dependency
				break
			}
		}
		if pkg.ImportPath == "overgo/internal/server" {
			imports = pkg.Imports
		}
	}
	if imports == nil {
		t.Fatal("the package graph holds no internal/server")
	}
	for _, imported := range imports {
		device, reached := reaches[imported]
		if _, wired := runtimeStillWired[imported]; reached && !wired {
			t.Errorf("internal/server imports %s, which reaches the device runtime (%s): the web UI layer takes the vocabulary beneath it, and the runtime comes from its launcher", imported, device)
		}
	}
	for wired, what := range runtimeStillWired {
		if !slices.Contains(imports, wired) {
			t.Errorf("internal/server no longer imports %s (%s): drop it from runtimeStillWired", wired, what)
		} else if _, reached := reaches[wired]; !reached {
			t.Errorf("%s (%s) reaches no device runtime package: drop it from runtimeStillWired", wired, what)
		}
	}
}
