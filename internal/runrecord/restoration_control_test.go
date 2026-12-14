package runrecord

import (
	"maps"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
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

// TestARestorationClaimNamesItsTrialAndCell holds a restoration trial's claim to naming exactly what it holds: its
// protocol, arm, place, cell and commit, refused where any is missing. Opened, it is listed among the open claims under
// its cell's alias, so a plan, a check and a gap check can say it; closed, though read back as a journal keeps it, with
// no identity, it is listed no more, and closing it again, as a resumed run may, changes nothing.
func TestARestorationClaimNamesItsTrialAndCell(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	model := testutil.ArtifactID(t, artifact.KindModel, "claim model")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "claim recipe")
	protocol := testutil.ArtifactID(t, artifact.KindEvidence, "claim protocol")
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "claim/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: served}, {ID: protocol}}}))(t)
	claim := RestorationClaim{Version: artifact.InitialDocumentVersion, Protocol: protocol, Arm: ArmCandidate, Sequence: 2, Model: model, Recipe: served,
		Commit: strings.Repeat("c", 40), After: 7}
	for name, change := range map[string]func(*RestorationClaim){
		"no protocol": func(made *RestorationClaim) { made.Protocol = artifact.ID{} },
		"no arm":      func(made *RestorationClaim) { made.Arm = "" },
		"no place":    func(made *RestorationClaim) { made.Sequence = 0 },
		"no model":    func(made *RestorationClaim) { made.Model = served },
		"no recipe":   func(made *RestorationClaim) { made.Recipe = model },
		"no commit":   func(made *RestorationClaim) { made.Commit = "HEAD" },
	} {
		broken := claim
		change(&broken)
		if _, err := OpenRestorationClaim(ctx, store, broken); err == nil {
			t.Errorf("a claim with %s was opened", name)
		}
	}
	opened := testcheck.Must(OpenRestorationClaim(ctx, store, claim))(t)
	if listed := testcheck.Must(OpenRestorationClaims(ctx, store))(t); len(listed) != 1 || listed[0].ID != opened.ID || listed[0].Sequence != 2 {
		t.Fatalf("the open claims are %+v; want the one opened", listed)
	}
	// A journal keeps the claim with no identity of its own; read back so, it closes all the same.
	kept := opened
	kept.ID = artifact.ID{}
	testcheck.NoError(t, CloseRestorationClaim(ctx, store, kept))
	if listed := testcheck.Must(OpenRestorationClaims(ctx, store))(t); len(listed) != 0 {
		t.Fatalf("after the close of the claim as a journal keeps it the open claims are %+v; want none", listed)
	}
	testcheck.NoError(t, CloseRestorationClaim(ctx, store, opened))
}

// TestARestorationCalibrationNamesWhatJudgesIt holds a frozen control-against-control calibration to the answers it is
// judged by: one key's terms, every part of them as a protocol's (TestARestorationProtocolLeavesNothingOpen), a practical
// cap above none, a confidence and a power that each decide something, and the decisions and the landings that recorded
// their answers, its trials an arm's among them. A calibration missing any is refused; a complete one is identified, and its protocol is its terms
// under its own identity, so its records name it.
func TestARestorationCalibrationNamesWhatJudgesIt(t *testing.T) {
	t.Parallel()
	terms := RestorationProtocol{
		Version:     artifact.InitialDocumentVersion,
		Comparisons: []RestorationComparison{{Key: "scorecard-regressed-load", Reading: ReadingLoad, Target: 39.766972}},
		Model:       testutil.ArtifactID(t, artifact.KindModel, "calibration-model"), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "calibration-recipe"),
		Task: recipe.TaskSeq2Seq, Inputs: []RestorationInput{{Path: "/models/needle/model.safetensors", Bytes: 1}}, Machine: "host fixture",
		Control: strings.Repeat("a", 40), Package: "./cmd/recipe", Arguments: []string{"measure"}, Start: LoadStartDropped, Trials: 5,
		Order: RestorationAlternating, Protected: RestorationCosts, Stop: RestorationEveryTrial, FrozenUnixNS: 1, Sources: map[string]string{},
	}
	for _, field := range []string{"comparisons", "model", "recipe", "task", "user_size", "preset", "policy", "inputs", "machine", "control", "package", "arguments", "start",
		"trials", "order", "protected", "stop", "frozen_unix_ns"} {
		terms.Sources[field] = "the fixture"
	}
	complete := RestorationCalibration{Version: artifact.InitialDocumentVersion, Terms: terms, Cap: 4.255, CapDecision: "practical-cap-a6e51eccf48e",
		CapCommit: strings.Repeat("c", 40), Confidence: 0.95, Power: 0.8, LevelsDecision: "paired-judge-levels", LevelsCommit: strings.Repeat("c", 40),
		RoundsDecision: "paired-calibration-rounds", RoundsCommit: strings.Repeat("d", 40)}
	identified, err := restorationCalibrationCodec().NewInitial(complete)
	if err != nil {
		t.Fatalf("a complete calibration is refused: %v", err)
	}
	if protocol := identified.Protocol(); protocol.ID != identified.ID || protocol.Comparisons[0].Key != terms.Comparisons[0].Key {
		t.Errorf("the calibration's protocol is %s of %v, want its terms under its own identity %s", protocol.ID, protocol.Comparisons, identified.ID)
	}
	for name, change := range map[string]func(*RestorationCalibration){
		"two keys": func(calibration *RestorationCalibration) {
			calibration.Terms.Comparisons = append(calibration.Terms.Comparisons, RestorationComparison{Key: "scorecard-regressed-other", Reading: ReadingLoad, Target: 1})
		},
		"terms with a field of no source": func(calibration *RestorationCalibration) {
			calibration.Terms.Sources = maps.Clone(calibration.Terms.Sources)
			delete(calibration.Terms.Sources, "machine")
		},
		"no cap":                    func(calibration *RestorationCalibration) { calibration.Cap = 0 },
		"a confidence of a coin":    func(calibration *RestorationCalibration) { calibration.Confidence = 0.5 },
		"a power of certainty":      func(calibration *RestorationCalibration) { calibration.Power = 1 },
		"no cap decision":           func(calibration *RestorationCalibration) { calibration.CapDecision = "" },
		"no landing of its levels":  func(calibration *RestorationCalibration) { calibration.LevelsCommit = "HEAD" },
		"no landing of its cap":     func(calibration *RestorationCalibration) { calibration.CapCommit = "" },
		"no decision of its levels": func(calibration *RestorationCalibration) { calibration.LevelsDecision = " " },
		"no landing of its rounds":  func(calibration *RestorationCalibration) { calibration.RoundsCommit = "" },
	} {
		changed := complete
		changed.Terms.Comparisons = slices.Clone(complete.Terms.Comparisons)
		change(&changed)
		if _, err := restorationCalibrationCodec().NewInitial(changed); err == nil {
			t.Errorf("a calibration with %s is identified, want it refused", name)
		}
	}
}
