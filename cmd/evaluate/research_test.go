package main

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/pilot"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAResearchRunLaunchesOnlyUnderItsAdmission holds the command's two research entries to each other: an arm the
// declaration file measures is screened on the host and stored with its premise, the run launched under its admission
// runs under a limit within the arm's cost ceiling, and a run named for an arm that was denied, or for no admission, runs
// nothing.
func TestAResearchRunLaunchesOnlyUnderItsAdmission(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	parent := testutil.ArtifactID(t, artifact.KindRecipe, "parent")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "environment")
	evidence := testutil.ArtifactID(t, artifact.KindEvidence, "development report")
	store := testcheck.Must(overgodb.Create(root))(t)
	for _, id := range []artifact.ID{parent, environment, evidence} {
		testutil.PublishArtifact(t, store, id)
	}
	testcheck.NoError(t, store.Close())

	// Six development inputs, each of a development family of its own; the reference scores above the contrast on each
	// of them for the arm that holds, and the same as it for the arm that fails.
	declaration := func(name string, contrast float64) researchDeclaration {
		reading := func(reading string, score float64) pilot.ResearchReading {
			read := pilot.ResearchReading{Name: reading, Parent: parent, Build: "0123456789abcdef0123456789abcdef01234567", Environment: environment, Evidence: evidence}
			for number := 0; len(read.Scores) < 6; number++ {
				family := fmt.Sprintf("%016x", number)
				if testcheck.Must(dataset.FamilyView(family))(t) != dataset.SliceViewDevelopment {
					continue
				}
				read.Scores = append(read.Scores, pilot.ResearchScore{Input: testutil.ArtifactID(t, artifact.KindEvidence, "input "+family), Family: family, Score: score})
			}
			return read
		}
		declared := researchDeclaration{
			Arm: pilot.ResearchArm{
				Name: name, Parent: parent, Cap: time.Hour, Scope: []string{"decode residual, layer 12"},
				Protected: []pilot.ResearchBound{{Measure: "protected-task accuracy", Limit: 0.9}},
				Reentry:   "a development contrast that separates the readings",
			},
			Premise: &pilot.ResearchPremise{
				Version: artifact.InitialDocumentVersion, Arm: name, Kind: pilot.PremiseGap, Measure: "answers right from the supplied passage",
				Difference: "the passage is supplied", Reference: reading("with the passage", 1), Contrast: reading("without it", contrast),
			},
		}
		for _, score := range declared.Premise.Reference.Scores {
			declared.Arm.Development = append(declared.Arm.Development, score.Input)
		}
		return declared
	}
	path := filepath.Join(root, "arms.json")
	testcheck.WriteTextFile(t, root, "arms.json", testutil.JSON(t, []researchDeclaration{declaration("held", 0), declaration("failed", 1)}))
	testcheck.NoError(t, admitResearch(t.Context(), root, path))

	admission := func(name string) string {
		t.Helper()
		read := overgodbtest.OpenReadOnly(t, root)
		id, bound, err := read.ResolveAlias(t.Context(), "research/admission/"+name)
		if err != nil || !bound {
			t.Fatalf("arm %s has no stored screening (%v)", name, err)
		}
		return id.String()
	}
	runs := 0
	run := func(context.Context) error {
		runs++
		return nil
	}
	held := admission("held")
	if err := launchResearch(t.Context(), root, held, time.Hour, run); err != nil || runs != 1 {
		t.Fatalf("the admitted arm's run at its ceiling ran %d times (%v), want once", runs, err)
	}
	if err := launchResearch(t.Context(), root, held, time.Minute, run); err != nil || runs != 2 {
		t.Fatalf("the admitted arm's run within its ceiling ran %d times in all (%v), want twice", runs, err)
	}
	refusals := []struct {
		name, admission string
		budget          time.Duration
	}{
		{"a denied arm", admission("failed"), time.Hour},
		{"no stored admission", testutil.ArtifactID(t, artifact.KindEvidence, "no admission").String(), time.Hour},
		{"a parent's identity", parent.String(), time.Hour},
		{"what is no identity", "held", time.Hour},
		{"an admission of none", "", time.Hour},
		{"an admitted arm with no limit set", held, 0},
		{"an admitted arm past its ceiling", held, time.Hour + time.Nanosecond},
	}
	for _, refusal := range refusals {
		if err := launchResearch(t.Context(), root, refusal.admission, refusal.budget, run); err == nil || runs != 2 {
			t.Errorf("a run launched for %s ran (%d runs in all, %v), want a refusal and no run", refusal.name, runs, err)
		} else if refusal.name == "a denied arm" && !errors.Is(err, pilot.ErrResearchRefused) {
			t.Errorf("a run launched for a denied arm ended as %v, want the refusal of an arm not admitted", err)
		}
	}
}
