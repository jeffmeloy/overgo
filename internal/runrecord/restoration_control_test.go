package runrecord

import (
	"maps"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/testutil"
)

// TestARestorationProtocolLeavesNothingOpen holds a frozen restoration protocol to every part of its comparison: a
// complete one is identified, and the same protocol again is the same identity; one with a field it does not say the
// source of, a source of no field, a key twice, an unknown reading, no input bytes, an unrecorded start, no trial,
// another order, stop rule or set of protected costs, or no time it was frozen at is refused.
func TestARestorationProtocolLeavesNothingOpen(t *testing.T) {
	t.Parallel()
	complete := RestorationProtocol{
		Version:     artifact.InitialDocumentVersion,
		Comparisons: []RestorationComparison{{Key: "scorecard-regressed-load", Reading: ReadingLoad, Target: 1, Margin: 0}},
		Model:       testutil.ArtifactID(t, artifact.KindModel, "protocol-model"), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "protocol-recipe"),
		Task: recipe.TaskSeq2Seq, Inputs: []RestorationInput{{Path: "/models/needle/model.safetensors", Bytes: 1}}, Machine: "host fixture",
		Control: strings.Repeat("a", 40), Package: "./cmd/recipe", Arguments: []string{"measure"}, Start: LoadStartDropped, Trials: 5,
		Order: RestorationAlternating, Protected: RestorationCosts, Stop: RestorationEveryTrial, FrozenUnixNS: 1,
		Sources: map[string]string{},
	}
	for _, field := range []string{"comparisons", "model", "recipe", "task", "user_size", "preset", "policy", "inputs", "machine", "control", "package", "arguments", "start",
		"trials", "order", "protected", "stop", "frozen_unix_ns"} {
		complete.Sources[field] = "the fixture"
	}
	identified, err := NewRestorationProtocol(complete)
	if err != nil {
		t.Fatalf("a complete protocol is refused: %v", err)
	}
	if again, err := NewRestorationProtocol(complete); err != nil || again.ID != identified.ID {
		t.Fatalf("the same protocol again is %s (%v), want %s", again.ID, err, identified.ID)
	}
	for name, change := range map[string]func(*RestorationProtocol){
		"a field with no source": func(protocol *RestorationProtocol) { delete(protocol.Sources, "machine") },
		"a source of no field":   func(protocol *RestorationProtocol) { protocol.Sources["seed"] = "the fixture" },
		"a key twice": func(protocol *RestorationProtocol) {
			protocol.Comparisons = append(protocol.Comparisons, protocol.Comparisons[0])
		},
		"an unknown reading":       func(protocol *RestorationProtocol) { protocol.Comparisons[0].Reading = "throughput" },
		"an input of no bytes":     func(protocol *RestorationProtocol) { protocol.Inputs[0].Bytes = 0 },
		"an unrecorded start":      func(protocol *RestorationProtocol) { protocol.Start = "" },
		"no trial":                 func(protocol *RestorationProtocol) { protocol.Trials = 0 },
		"another order":            func(protocol *RestorationProtocol) { protocol.Order = "candidate first" },
		"another stop rule":        func(protocol *RestorationProtocol) { protocol.Stop = "until restored" },
		"fewer protected costs":    func(protocol *RestorationProtocol) { protocol.Protected = RestorationCosts[:2] },
		"no time it was frozen at": func(protocol *RestorationProtocol) { protocol.FrozenUnixNS = 0 },
		"no control commit":        func(protocol *RestorationProtocol) { protocol.Control = "HEAD" },
	} {
		changed := complete
		changed.Comparisons = append([]RestorationComparison(nil), complete.Comparisons...)
		changed.Inputs = append([]RestorationInput(nil), complete.Inputs...)
		changed.Sources = maps.Clone(complete.Sources)
		change(&changed)
		if _, err := NewRestorationProtocol(changed); err == nil {
			t.Errorf("a protocol with %s is identified, want it refused", name)
		}
	}
}
