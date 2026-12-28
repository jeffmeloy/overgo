package runrecord

import (
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/verifycmd"
)

func publishFinalizedGate(t testing.TB, store *overgodb.Store, steps []GateStep) (gateLifecycle, gateLifecycle) {
	t.Helper()
	ctx := t.Context()
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "attempt-gate-recipe")
	testutil.PublishArtifact(t, store, recipeID)
	environmentID := publishGateTestEnvironment(t, ctx, store, "attempt-gate-environment")
	preparation := testcheck.Must(newGatePreparation(strings.Repeat("a", 64), environmentID, time.Unix(1_000, 2)))(t)
	gate := testcheck.Must(NewGateRecord(recipeID, environmentID, fixtureCodeCommit, OutcomeSucceeded, "", 10, steps))(t)
	finalization := testcheck.Must(newGateFinalization(preparation, fixtureCodeCommit, gate.Result.ID, OutcomeSucceeded))(t)
	publish := func(key string, contents []artifact.Content, edges []artifact.Lineage) {
		t.Helper()
		batch := testcheck.Must(artifact.NewDocumentBatch("fixture/attempt-gate/"+key, contents, edges, nil))(t)
		testcheck.Must(store.CommitAs(ctx, gateDoor, batch))(t)
	}
	publish("preparation", []artifact.Content{testcheck.Must(preparation.Content())(t)}, preparation.Lineage())
	publish("final", []artifact.Content{
		testcheck.Must(gate.Result.Content())(t), testcheck.Must(gate.Run.Content())(t), testcheck.Must(finalization.Content())(t),
	}, slices.Concat(gate.Result.Lineage(), gate.Run.Lineage(), finalization.Lineage()))
	return preparation, finalization
}

func TestGateFinalizationForPreparation(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	preparation, expected := publishFinalizedGate(t, store, []GateStep{
		{Name: "acceptance", Phase: PhaseTest, Outcome: StepSucceeded, DurationNS: 1},
		{Name: "commit", Phase: phasePackage, Outcome: StepSucceeded, DurationNS: 1},
	})

	finalization, found, err := GateFinalizationForPreparation(ctx, store, preparation.ID)
	if err != nil || !found || finalization.ID != expected.ID {
		t.Fatalf("finalization = (%+v, %t, %v)", finalization, found, err)
	}
}

func TestGateFinalizationForPreparationRejectsConflict(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	preparation, _ := publishFinalizedGate(t, store, []GateStep{{
		Name: "commit", Phase: phasePackage, Outcome: StepSucceeded, DurationNS: 1,
	}})

	foreignResult := testutil.ArtifactID(t, artifact.KindEvidence, "conflicting-finalization-result")
	testutil.PublishArtifact(t, store, foreignResult)
	conflict := testcheck.Must(newGateFinalization(
		preparation, strings.Repeat("b", 40), foreignResult, OutcomeFailed,
	))(t)
	content := testcheck.Must(conflict.Content())(t)
	batch := testcheck.Must(artifact.NewDocumentBatch(
		"fixture/attempt-gate/conflicting-finalization", []artifact.Content{content}, conflict.Lineage(), nil,
	))(t)
	if _, err := store.CommitAs(ctx, gateDoor, batch); err != nil {
		t.Fatal(err)
	}
	if _, _, err := GateFinalizationForPreparation(ctx, store, preparation.ID); err == nil {
		t.Fatal("conflicting finalizations were not rejected as ambiguous")
	}
}

func TestCompletionAcceptanceEvidenceBindsExactVerify(t *testing.T) {
	verify := "go test ./internal/plan -run '^TestExact$' -count=1"
	reference := "authority-ratchet/complete.step"
	evidence := testcheck.Must(formatCompletionAcceptanceEvidence(verifycmd.VerifyPolicyV1, reference, verify))(t)
	if !strings.HasPrefix(evidence, "completion policy=verify-classifier-v1 plan="+reference+" verify_sha256=") ||
		!strings.HasSuffix(evidence, " verdict=bitwise-deterministic") {
		t.Fatalf("completion evidence = %q", evidence)
	}
	testcheck.NoError(t, VerifyCompletionAcceptanceEvidence(evidence, reference, verify))
	for _, changed := range []struct{ reference, verify string }{
		{reference: "authority/other", verify: verify},
		{reference: reference, verify: verify + " -v"},
	} {
		if err := VerifyCompletionAcceptanceEvidence(evidence, changed.reference, changed.verify); err == nil {
			t.Fatalf("changed authority was accepted: %+v", changed)
		}
	}
	for _, mutated := range []string{
		strings.Replace(evidence, "verify-classifier-v1", "verify-classifier-v2", 1),
		strings.Replace(evidence, "verdict=bitwise-deterministic", "verdict=tolerance-bounded", 1),
		strings.TrimPrefix(evidence, "completion policy=verify-classifier-v1 "),
	} {
		if err := VerifyCompletionAcceptanceEvidence(mutated, reference, verify); err == nil {
			t.Fatalf("mutated completion acceptance evidence was accepted: %q", mutated)
		}
	}
	for _, invalid := range []struct{ reference, verify string }{
		{reference: "authority", verify: verify},
		{reference: reference, verify: verify + "\nextra"},
	} {
		if _, err := formatCompletionAcceptanceEvidence(
			verifycmd.VerifyPolicyV1, invalid.reference, invalid.verify,
		); err == nil {
			t.Fatalf("invalid completion evidence authority was accepted: %+v", invalid)
		}
	}
	if _, err := formatCompletionAcceptanceEvidence(
		verifycmd.VerifyPolicy("verify-classifier-v2"), reference, verify,
	); err == nil {
		t.Fatal("unknown completion acceptance policy was accepted")
	}
}

func TestCompletionAcceptanceEvidenceReplaysFrozenPolicy(t *testing.T) {
	reference := "authority-ratchet/frozen-policy"
	verify := "go test ./internal/plan -run '^TestFutureDeviceMarker$' -count=1"
	evidence := testcheck.Must(formatCompletionAcceptanceEvidence(verifycmd.VerifyPolicyV1, reference, verify))(t)
	simulatedNewerClassifier := func(string) verifycmd.VerdictClass {
		return verifycmd.VerdictToleranceBounded
	}
	v1 := testcheck.Must(verifycmd.ClassifyVerifyCommandForPolicy(verifycmd.VerifyPolicyV1, verify))(t)
	if newer := simulatedNewerClassifier(verify); newer == v1 {
		t.Fatal("simulated newer classifier did not differ from frozen v1")
	}
	if err := VerifyCompletionAcceptanceEvidence(evidence, reference, verify); err != nil {
		t.Fatalf("historical v1 evidence changed under a simulated newer policy: %v", err)
	}
}

func TestCompletionAcceptanceEvidencePlanReferenceContract(t *testing.T) {
	verify := "go test ./internal/plan -count=1"
	for _, reference := range []string{
		"architecture-ratchets/completion.reference-v2",
		"RSI.v2/Guard-Phase:1",
	} {
		if _, err := formatCompletionAcceptanceEvidence(verifycmd.VerifyPolicyV1, reference, verify); err != nil {
			t.Fatalf("plan-compatible reference %q was rejected: %v", reference, err)
		}
	}
	for _, reference := range []string{
		"item", "/step", "item/", "item/step/extra", "item name/step", "item/step name",
		"item\\name/step", "item/step\\name", "item\tname/step",
	} {
		if _, err := formatCompletionAcceptanceEvidence(verifycmd.VerifyPolicyV1, reference, verify); err == nil {
			t.Fatalf("invalid plan reference %q was accepted", reference)
		}
	}
}
