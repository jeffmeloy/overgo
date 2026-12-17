package main

import (
	"context"
	"errors"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/longform"
	"overgo/internal/overgodbtest"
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

func TestCampaignMeasurementContract(t *testing.T) {
	t.Run("in-flight corpus is a snapshot", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "corpus.txt")
		cached := options{Corpus: path, corpusText: "fixed source corpus\n\n"}
		testcheck.NoError(t, os.WriteFile(path, []byte("later edit"), 0o644))
		if text, err := readCorpus(cached, 0); err != nil || text != cached.corpusText {
			t.Fatal("in-flight corpus snapshot changed")
		}
	})
	t.Run("a measurement's deadline is the user's alone", func(t *testing.T) {
		base := t.TempDir()
		testcheck.NoError(t, os.Mkdir(dataroot.ForBase(base).Store, 0o700))
		t.Setenv(dataroot.Env, base)
		// None by default (no-clocks/own-budgets), and a negative one is refused.
		if parsed, err := parseOptions([]string{"model.gguf"}); err != nil || parsed.Budget != 0 || parsed.ModelBudget != 0 {
			t.Fatalf("a measurement with no deadline set parsed as %+v, %v; want it accepted with none", parsed, err)
		}
		if _, err := parseOptions([]string{"-budget", "-1s", "model.gguf"}); err == nil {
			t.Fatal("a negative deadline accepted")
		}
	})
	t.Run("input changes and missing rungs refuse", func(t *testing.T) {
		record := contractResult(t, "model")
		if verdict := longform.Compare(record, record, record.Floors, 0); !verdict.Passed {
			t.Fatal(verdict)
		}
		for name, mutate := range map[string]func(*longform.Result){
			"non-finite score": func(r *longform.Result) { r.Shape.NLL = math.NaN() },
			"non-finite rate":  func(r *longform.Result) { r.Shape.Measure.DecodeTokensPerSecond = math.Inf(1) },
			"corpus":           func(r *longform.Result) { r.Inputs.CorpusDigest = strings.Repeat("c", 64) },
			"tokens":           func(r *longform.Result) { r.Inputs.TokenDigest = strings.Repeat("d", 64) },
			"model":            func(r *longform.Result) { r.Inputs.Model = artifact.ID{} },
			"protocol":         func(r *longform.Result) { r.Inputs.Protocol = "chat" },
			"floors":           func(r *longform.Result) { r.Floors.NLLTolerance *= 2 },
			"missing rung":     func(r *longform.Result) { r.Rungs = nil },
			"missing output":   func(r *longform.Result) { r.Shape.OutputIDs = nil },
			"slower":           func(r *longform.Result) { r.Shape.Measure.DecodeTokensPerSecond /= 2 },
		} {
			t.Run(name, func(t *testing.T) {
				fresh := record
				mutate(&fresh)
				if verdict := longform.Compare(record, fresh, record.Floors, 0); verdict.Passed {
					t.Fatal("invalid comparison passed")
				}
			})
		}
	})
	t.Run("aggregate cancellation preserves earlier publication", func(t *testing.T) {
		roots, created := overgodbtest.DataRoot(t)
		testcheck.NoError(t, created.Close())
		repository := roots.Store
		record := contractResultIn(t, roots.Models, "first")
		ctx, cancel := context.WithCancelCause(t.Context())
		defer cancel(nil)
		calls := 0
		measure := func(context.Context, io.Writer, options, target, string, string, longform.Floors, int) (longform.Result, error) {
			calls++
			return record, nil
		}
		var output strings.Builder
		targets := []target{{weights: record.Inputs.Model, entry: discovery.Entry{Location: record.ModelPath}}, {entry: discovery.Entry{Location: "unfinished.gguf"}}}
		opts := options{Publish: true, Repository: repository}
		err := withPublisher(opts, func(publish publishModel) error {
			publishThenCancel := func(ctx context.Context, model artifact.ID, result longform.Result) (artifact.ID, error) {
				id, err := publish(ctx, model, result)
				cancel(context.Canceled)
				return id, err
			}
			return runTargets(ctx, &output, opts, targets, record.Commit, record.Surface, measure, publishThenCancel)
		})
		if !errors.Is(err, context.Canceled) || calls != 1 || !strings.Contains(output.String(), "UNFINISHED: unfinished.gguf") {
			t.Fatalf("calls=%d err=%v output=%s", calls, err, output.String())
		}
		store := overgodbtest.OpenReadOnly(t, repository)
		if _, found := testcheck.Must(longform.LatestByLocation(t.Context(), store, 0))(t)[longform.Key(record.ModelPath)]; !found {
			t.Fatal("completed model evidence was lost")
		}
	})
	t.Run("model deadline does not cancel next model", func(t *testing.T) {
		record := contractResult(t, "model")
		calls, published := 0, 0
		measure := func(ctx context.Context, _ io.Writer, _ options, _ target, _, _ string, _ longform.Floors, _ int) (longform.Result, error) {
			calls++
			if calls == 1 {
				<-ctx.Done()
				return longform.Result{}, ctx.Err()
			}
			return record, nil
		}
		publish := func(context.Context, artifact.ID, longform.Result) (artifact.ID, error) {
			published++
			return artifact.ID{}, nil
		}
		err := runTargets(t.Context(), io.Discard, options{Publish: true, ModelBudget: 25 * time.Millisecond}, []target{{}, {}}, record.Commit, record.Surface, measure, publish)
		if !errors.Is(err, context.DeadlineExceeded) || calls != 2 || published != 1 {
			t.Fatalf("calls=%d published=%d err=%v", calls, published, err)
		}
	})
}
