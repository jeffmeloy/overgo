//go:build modeltest

package evaluation

import (
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

func TestIFEvalRetainedTextAcceptance(t *testing.T) {
	t.Parallel()
	roots := testcheck.Must(dataroot.Resolve())(t)
	store := overgodbtest.OpenReadOnly(t, overgodbtest.LiveStore(roots.Store))
	parse := func(text string) artifact.ID {
		t.Helper()
		id := testcheck.Must(artifact.ParseID(text))(t)
		return id
	}
	read := func(id artifact.ID, target any) {
		t.Helper()
		readRetainedEvidence(t, store, id, target)
	}
	var native struct{ Profile, Selection, Scores artifact.ID }
	read(parse("evidence:sha256:78a1241f82ce179d229248564ccffb66f291d922eba864d1a261fc94d386c839"), &native)
	var scores ifevalNativeScores
	read(native.Scores, &scores)
	if scores.Selection != native.Selection || scores.Profile != native.Profile || scores.Prompts != 541 || scores.Instructions != 834 || len(scores.Rows) != scores.Prompts {
		t.Fatal("native scoring denominator or acquisition changed")
	}
	responses := retainedIFEvalResponses(t, store, native.Selection, native.Profile)
	checkRetainedIFEvalScores(t, store, scores, responses)
}

func retainedIFEvalResponses(t *testing.T, store *overgodb.Store, selection, profile artifact.ID) map[string]string {
	t.Helper()
	var acquisition struct {
		Profile, Prior artifact.ID
		Cells          []struct {
			Name        string
			Output      artifact.ID
			ReusedPrior bool `json:"reused_prior"`
		}
	}
	readRetainedEvidence(t, store, selection, &acquisition)
	if acquisition.Profile != profile || len(acquisition.Cells) != 541 {
		t.Fatal("raw acquisition denominator changed")
	}
	prior := testcheck.Must(RequireEvaluationEvidence(t.Context(), store, acquisition.Prior))(t)
	var old InstructionRulesReport
	readRetainedEvidence(t, store, prior.Report, &old)
	retained := map[string]string{}
	for _, row := range old.Observations {
		retained[row.Name] = row.Raw
	}
	responses := map[string]string{}
	for _, cell := range acquisition.Cells {
		if _, duplicate := responses[cell.Name]; duplicate {
			t.Fatal("duplicate raw response")
		}
		if cell.ReusedPrior {
			raw, found := retained[cell.Name]
			if !found {
				t.Fatal("retained response absent")
			}
			responses[cell.Name] = raw
		} else {
			var output struct {
				Profile artifact.ID
				Result  ExactResult
			}
			readRetainedEvidence(t, store, cell.Output, &output)
			if output.Profile != profile || output.Result.Name != cell.Name {
				t.Fatal("response acquisition binding changed")
			}
			responses[cell.Name] = output.Result.Text
		}
	}

	return responses
}
