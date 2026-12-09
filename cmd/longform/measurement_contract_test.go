package main

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/longform"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func contractResult(t *testing.T, name string) longform.Result {
	t.Helper()
	return contractResultIn(t, t.TempDir(), name)
}

func contractResultIn(t *testing.T, dir, name string) longform.Result {
	t.Helper()
	model, _, err := artifact.Identify(artifact.KindModel, strings.NewReader(name))
	testcheck.NoError(t, err)
	floors := longform.DeclaredFloors()
	ids := make([]int32, floors.ShortOutputTokens)
	for i := range ids {
		ids[i] = int32(i)
	}
	measure := longform.Measure{PromptTokens: floors.PromptTokens, OutputTokens: floors.OutputTokens,
		PromptTokensPerSecond: 2000, DecodeTokensPerSecond: 90,
		PromptMilliseconds: 1000, DecodeMilliseconds: 3000,
		Score: longform.ContextScore{ScoreTokens: floors.ScoreTokens, LongContextNLL: 1.1, ShortContextNLL: 1.5, ContextGain: 0.4}}
	result := longform.Result{Inputs: longform.BindInputs(model, "fixed corpus", []tokenizer.TokenID{1, 2, 3}, longform.RawContinuation),
		RealizedResidency: recipe.RealizedHostReference,
		ModelPath:         filepath.Join(dir, name+".gguf"), ModelName: name,
		Commit: strings.Repeat("a", 40), Surface: strings.Repeat("b", 64), Floors: floors,
		Measure: measure, Short: longform.ShortRates{PromptTokensPerSecond: 3000, DecodeTokensPerSecond: 100},
		Shape: longform.ShortShape{PromptTokens: floors.ShortPromptTokens, OutputIDs: ids, NLL: 1.1, Measure: measure},
		Rungs: []longform.Rung{{Measure: measure, OutputIDs: ids}}}
	result.Verdict = longform.Judge(measure, result.Short, floors)
	testcheck.NoError(t, os.WriteFile(result.ModelPath, []byte(name), 0o644))
	return result
}

func TestAcquisitionContinuesPastFailure(t *testing.T) {
	for _, measurementFailure := range []bool{false, true} {
		record := contractResult(t, "fail-fast")
		calls := 0
		measure := func(context.Context, io.Writer, options, target, string, string, longform.Floors, int) (longform.Result, error) {
			calls++
			if measurementFailure {
				return longform.Result{}, errors.New("measurement failed")
			}
			fresh := record
			fresh.Verdict.Passed = false
			return fresh, nil
		}
		var output strings.Builder
		targets := []target{{}, {}}
		err := runTargets(t.Context(), &output, options{}, targets, record.Commit, record.Surface, measure, nil)
		if err == nil || calls != len(targets) || !strings.Contains(output.String(), "failed=2 not-started=0") {
			t.Fatalf("acquisition lost remaining targets: calls=%d err=%v output=%s", calls, err, output.String())
		}
	}
}
