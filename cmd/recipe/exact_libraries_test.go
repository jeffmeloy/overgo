package main

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/devicelibraries"
	"overgo/internal/evaluation"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAVerificationUnderOtherLibrariesIsNotReused holds an exact verification's reuse to the libraries its card runs on
// (libraries-everywhere/exact-verifications). The verification names its environment before its runtime loads, from a
// reading of the card that loads nothing (cublas.CardLibraries, which a fixture stands in for here), and binds its plan,
// looks up a retained verification and publishes one all under it. So one recorded under an environment naming no
// libraries, as every verification was before environments named them, or after a driver or cuBLASLt upgrade, is not
// reused: the runtime is acquired and the suite run again on the libraries there are now. One recorded on the same
// libraries is reused, the runtime not acquired and nothing published. A card whose libraries cannot be read is not
// verified, and its prepared resources are released. It had named its environment before the load from what the process
// had loaded, nothing, so a verification made before an upgrade was reused after it.
func TestAVerificationUnderOtherLibrariesIsNotReused(t *testing.T) {
	t.Parallel()
	store := testcheck.Must(overgodb.Create(t.TempDir()))(t)
	t.Cleanup(func() { store.Close() })
	model := testutil.ArtifactID(t, artifact.KindModel, "libraries fixture")
	modelDefinition := testutil.ArtifactID(t, artifact.KindModelDefinition, "libraries model")
	testutil.PublishArtifact(t, store, model)
	testutil.PublishArtifact(t, store, modelDefinition)
	definition := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskSeq2Seq, model))(t)
	if _, _, err := modelrecipe.PublishCandidate(t.Context(), store, "fixture/libraries", definition); err != nil {
		t.Fatal(err)
	}
	suite := evaluation.ExactSuite{Schema: "test/v1", Source: "libraries", Cases: []evaluation.ExactCase{
		{Name: "case", Prompt: "prompt", Text: "ok", MaxTokens: 1, PromptTokens: 1, GeneratedTokens: 1},
	}}
	exact := testcheck.Must(evaluation.CompileExact(suite))(t)
	revision := strings.Repeat("a", 40)
	card := devicelibraries.Card{Driver: "NVRM version: fixture kernel module 615.78.08", CUDA: 13040, Major: 8, Minor: 9, Processors: 114}
	upgradedDriver := card
	upgradedDriver.Driver, upgradedDriver.CUDA = "NVRM version: fixture kernel module 620.10.01", 13050
	fixture := &deferredExactFixture{text: "ok"}
	opens, releases := 0, 0
	verify := func(read func() (devicelibraries.Libraries, error)) (modelrecipe.Verification, error) {
		return verifyExactRuntime(t.Context(), store, definition, revision, suite, exact, modelDefinition, &deferredExactRuntime{
			open:      func(context.Context) (exactRuntime, error) { opens++; return fixture, nil },
			release:   func() error { releases++; return nil },
			libraries: read,
		})
	}
	on := func(libraries devicelibraries.Libraries) func() (devicelibraries.Libraries, error) {
		return func() (devicelibraries.Libraries, error) { return libraries, nil }
	}
	// Recorded under an environment that names no libraries, as every verification was before environments named them.
	unnamed := testcheck.Must(verify(nil))(t)
	if opens != 1 {
		t.Fatalf("the first verification acquired its runtime %d times", opens)
	}
	for _, step := range []struct {
		name      string
		libraries devicelibraries.Libraries
		reused    bool
	}{
		{"on a card, after the verification under no named libraries", card.Libraries(130800), false},
		{"on the same libraries", card.Libraries(130800), true},
		{"after a cuBLASLt upgrade", card.Libraries(130900), false},
		{"after a driver upgrade", upgradedDriver.Libraries(130800), false},
	} {
		before := opens
		head, sequence := store.Head()
		verified, err := verify(on(step.libraries))
		if err != nil {
			t.Fatalf("%s: %v", step.name, err)
		}
		if reused := opens == before; reused != step.reused {
			t.Errorf("%s: the verification was reused %v; want %v (acquisitions %d, then %d)", step.name, reused, step.reused, before, opens)
		}
		if after, count := store.Head(); step.reused && (verified == unnamed || after != head || count != sequence) {
			t.Errorf("%s: reuse named %+v and published, beside the verification under no libraries %+v", step.name, verified, unnamed)
		}
		gate := testcheck.Must(runrecord.RequireGateResult(t.Context(), store, verified.Gate))(t)
		environment := testcheck.Must(runrecord.RequireEnvironment(t.Context(), store, gate.Environment))(t)
		if !reflect.DeepEqual(environment.Libraries, step.libraries) {
			t.Errorf("%s: the verification is kept under an environment naming %+v; want %+v", step.name, environment.Libraries, step.libraries)
		}
	}
	unread := errors.New("fixture: the card answers nothing")
	before, released := opens, releases
	if _, err := verify(func() (devicelibraries.Libraries, error) { return devicelibraries.Libraries{}, unread }); !errors.Is(err, unread) || opens != before || releases != released+1 {
		t.Errorf("a card whose libraries are unread was verified (%v), acquired %d times, released %d times", err, opens-before, releases-released)
	}
}
