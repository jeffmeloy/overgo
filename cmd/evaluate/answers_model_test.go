//go:build modeltest

package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/overgodbtest"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// answersScript writes the fixtures this test reads, from transformers
// running each model's own weights over the tokens its prompt fixture holds.
// It is kept where Python is kept, on the machine that ran it and not in
// git: the fixtures are the data.
const answersScript = "scripts/python_golden_references/answer_log_probabilities.py"

const (
	// answerTolerance is how far the log-probability overgo gives a token
	// may stand from the reference's, as a mean over the tokens scored. The
	// reference computes in float32 on the host over the weights as
	// published; overgo computes on the device over the scored file, which
	// holds them in half precision. Measured over eight-token answers, the
	// widest mean is 0.021, on Qwen2.5-0.5B.
	answerTolerance = 0.05
	// decisiveMargin is how far the reference's likeliest token must stand
	// above its next for overgo's greedy choice to be held to it. One token's
	// log-probability was measured as far as 0.11 from the reference's, on
	// Qwen2.5-0.5B, and a choice between two can move by both. Under this
	// margin the two are a tie that half precision may break either way, and
	// the answers past it are no longer answers to the same words.
	decisiveMargin = 0.25
	// tokenTolerance is how far one token's log-probability may stand from
	// the reference's: half the decisive margin, the 0.11 measured rounded
	// up. A continuation of a single token, as a candidate letter is, has no
	// mean to average its noise away, so it is held to this, and one of a few
	// tokens to this over the square root of their count, down to the mean's
	// own tolerance.
	tokenTolerance = decisiveMargin / 2
)

// knownAnswerDifferences are the scored files whose answers stand further
// from the reference than half precision explains, each for a way of
// computing that is the file's own and that the reference does not share.
// Such a file is held, by the name of its fixture, to a wider band, set a
// little past what was measured on it, and must still stand outside the
// common band on some case: an entry that outlives its difference fails this
// test until it is removed.
var knownAnswerDifferences = map[string]struct {
	tolerance, margin float64
	reason            string
}{
	"gemma-4-12B-it-fp8-native": {0.3, 2.5, "over a prompt of 32 tokens or more this build rounds what goes into each feed-forward product to fp8, " +
		"a scale to a token, as the checkpoint's quantization declares; the reference and the bf16 build round the weights alone. Measured: " +
		"0.223 a token on one answer, and one of 24 second tokens other than the reference's, which held it 1.86 above its next (finding 170f2bfa)"},
	"gemma-4-12B-it-fp8": {answerTolerance, 0.45, "its attention layers keep their keys and values as int8 cells, an fp16 scale to a " +
		"64-value group (237b60f02), which the reference's cache does not round. Measured over the cells: 21 of 24 answers the reference's " +
		"token for token, within 0.039 a token, and one third token other than the reference's, which held it 0.396 above its next; with the " +
		"cells off, 24 of 24 within 0.0072. The cells hold the held-out answers of the F32 cache (TestAttentionCellsHoldHeldOut)"},
	"gemma-4-12B-it-fp8-native.conversations": {answerTolerance, 0.4, "its attention layers keep their keys and values as int8 cells, an fp16 " +
		"scale to a 64-value group (237b60f02), which the reference's cache does not round. Measured over the cells: 9 of 10 answers the " +
		"reference's token for token, within 0.0086 a token, and one tenth token other than the reference's, which held it 0.358 above its next; " +
		"with the cells off, 10 of 10 within 0.0052. The cells hold the held-out answers of the F32 cache (TestAttentionCellsHoldHeldOut)"},
}

// TestModelsAnswerAsTransformersDoes holds the second stretch of the
// path a text reading takes, from the tokens a model is given to what it
// answers, to transformers running the model's own weights. The first
// stretch, from an evaluation's question to those tokens, is held by
// TestPromptsReachEachModelAsItsOwnTokenizerGivesThem; this one starts from
// the very tokens that test's fixtures hold.
//
// A question asked through the chat template is answered by greedy
// generation. The scored file is given the tokens transformers generated and
// must find them as likely, within a tolerance for half precision; and its
// own greedy tokens must be the reference's wherever the reference's choice
// was not a near tie. A sequence is scored whole, and its log-probability
// must be the reference's within the same tolerance a token.
//
// A fixture named for a model's conversations starts instead from the tokens
// TestChatModesReachAModelAsItsOwnTemplateGivesThem holds: a request with the
// thinking switch on and off, with tools offered, and with a tool called and
// answered. Its answers are longer, long enough to show whether the model
// opens a tool call and with which arguments.
//
// The models are those whose own weights are on this machine and small enough
// for transformers to run on the host.
func TestModelsAnswerAsTransformersDoes(t *testing.T) {
	root := testcheck.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	fixtures, err := filepath.Glob(filepath.Join(root, "fixtures/answer_log_probabilities/*.json"))
	if err != nil || len(fixtures) == 0 {
		t.Fatalf("no model's reference answers are on file (%v); write them with %s", err, answersScript)
	}
	greedy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
	// Keep one runner at a time. Chat, raw and conversation fixtures may
	// share weights, but different conversions of one model must never do so.
	type reading struct {
		name      string
		reference answerReference
	}
	var models []string
	byModel := make(map[string][]reading)
	for _, fixture := range fixtures {
		raw := testcheck.Must(os.ReadFile(fixture))(t)
		var reference answerReference
		if err := json.Unmarshal(raw, &reference); err != nil || len(reference.Cases) == 0 {
			t.Fatalf("%s holds no case: %v", fixture, err)
		}
		name := strings.TrimSuffix(filepath.Base(fixture), filepath.Ext(fixture))
		model := roots.ResolveModelPath(reference.File)
		if _, found := byModel[model]; !found {
			models = append(models, model)
		}
		byModel[model] = append(byModel[model], reading{name, reference})
	}
	ctx := t.Context()
	for _, model := range models {
		private, _ := overgodbtest.DataRoot(t)
		var runner *inference.Runner
		for _, input := range byModel[model] {
			name, reference := input.name, input.reference
			if !t.Run(name, func(t *testing.T) {
				// The band the file is held to, and whether any case stands outside
				// the common one.
				tolerance, margin, outside := answerTolerance, decisiveMargin, false
				known, differs := knownAnswerDifferences[name]
				if differs {
					tolerance, margin = known.tolerance, known.margin
				}
				prompts := answerPrompts(t, root, reference)
				// Open lazily so -run still skips unrelated models. Each fixture
				// keeps its own prompts, score tolerances and failure report.
				if runner == nil {
					if _, err := os.Stat(model); err != nil {
						t.Fatalf("UNAVAILABLE: the scored file %s cannot be read: %v", reference.File, err)
					}
					started := time.Now()
					runner = testcheck.Must(modelcli.OpenRunner(ctx, private.Store, model, inference.OpenOptions{}))(t)
					t.Logf("opened %s in %s", reference.File, time.Since(started))
				}
				widest, same, tokens := 0.0, 0, 0
				for index, own := range reference.Cases {
					given := prompts.Cases[index]
					if given.Name != own.Name {
						t.Fatalf("case %d is %s in the prompts and %s in the answers", index, given.Name, own.Name)
					}
					if reference.Protocol != promptChat {
						scores, err := runner.ScoreContinuationTokens(t.Context(), given.IDs, given.Continuations)
						if err != nil || len(scores) != len(own.Continuations) {
							t.Fatalf("%s: %d of %d continuations were scored: %v", own.Name, len(scores), len(own.Continuations), err)
						}
						// The candidate each finds likeliest, and how far the reference's
						// stood above its next: what a choice among candidates is read from.
						chosen, likeliest, next := 0, 0, math.Inf(-1)
						for candidate, score := range scores {
							held := own.Continuations[candidate]
							apart := math.Abs(score.LogProbability-held.LogProbability) / float64(held.Tokens)
							// A mean over few tokens averages less of each token's own noise away.
							few := max(1, tokenTolerance/math.Sqrt(float64(held.Tokens))/answerTolerance)
							widest = max(widest, apart)
							tokens += held.Tokens
							outside = outside || apart > answerTolerance*few
							if int(score.Tokens) != held.Tokens || apart > tolerance*few {
								t.Errorf("%s continuation %d: %d tokens at %.4f, where the reference gives %d at %.4f: %.4f a token apart, over %.3f",
									own.Name, candidate, score.Tokens, score.LogProbability, held.Tokens, held.LogProbability, apart, tolerance*few)
							}
							if score.LogProbability > scores[chosen].LogProbability {
								chosen = candidate
							}
							switch best := own.Continuations[likeliest].LogProbability; {
							case candidate == 0:
							case held.LogProbability > best:
								likeliest, next = candidate, best
							default:
								next = max(next, held.LogProbability)
							}
						}
						if stood := own.Continuations[likeliest].LogProbability - next; len(scores) > 1 && chosen != likeliest {
							outside = outside || stood > decisiveMargin
							if stood > margin {
								t.Errorf("%s: candidate %d is found likeliest where the reference finds candidate %d, which it held %.3f above its next",
									own.Name, chosen, likeliest, stood)
							} else {
								t.Logf("%s: the likeliest candidate parts from the reference's where its first two stood %.4f apart", own.Name, stood)
							}
						} else if len(scores) > 1 {
							same++
						}
						continue
					}
					score, generated, err := answerOnRunner(t.Context(), runner, given.IDs, own, reference.NewTokens, greedy)
					if err != nil {
						t.Fatalf("%s: %v", own.Name, err)
					}
					judged := judgeAnswer(own, score, generated, tolerance, margin)
					apart := judged.Apart
					widest = max(widest, apart)
					tokens += len(own.Generated)
					outside = outside || apart > answerTolerance
					if apart > tolerance {
						t.Errorf("%s: the reference's answer is given %.4f where the reference gives it %.4f: %.4f a token apart, over %.2f",
							own.Name, score, own.LogProbability, apart, tolerance)
					}
					if judged.PartsAt == nil {
						same++
						continue
					}
					position := *judged.PartsAt
					outside = outside || own.Margins[position] > decisiveMargin
					if judged.Flipped {
						t.Errorf("%s: token %d of the answer is %d where the reference's is %d, which it held %.3f above its next",
							own.Name, position, generated[position], own.Generated[position], own.Margins[position])
					} else {
						t.Logf("%s: token %d of the answer parts from the reference's where its first two stood %.4f apart",
							own.Name, position, own.Margins[position])
					}
				}
				switch {
				case differs && !outside:
					t.Errorf("%s stands within the common band on every case: its difference is gone, so remove its entry (%s)", name, known.reason)
				case differs:
					t.Logf("%s is held to %.2f a token and a margin of %.2f, not the common %.2f and %.2f: %s", name, tolerance, margin, answerTolerance, decisiveMargin, known.reason)
				}
				if reference.Protocol == promptChat {
					t.Logf("%s: %d of %d answers are the reference's token for token, any other parting at a near tie; the reference's answers are scored within %.4f a token over %d tokens",
						reference.Model, same, len(reference.Cases), widest, tokens)
					return
				}
				if same != 0 {
					t.Logf("%s: on %d of %d questions the candidate found likeliest is the reference's, any other parting at a near tie; the candidates are scored within %.4f a token over %d tokens",
						reference.Model, same, len(reference.Cases), widest, tokens)
					return
				}
				t.Logf("%s: %d sequences are scored within %.6f a token of the reference over %d tokens", reference.Model, len(reference.Cases), widest, tokens)
			}) {
				// A failed request must not affect the next fixture.
				testcheck.NoError(t, runner.Close())
				runner = nil
			}
		}
		testcheck.NoError(t, runner.Close())
	}
}

// answerPrompts binds the precision sweep and ordinary parity check to
// exactly the same rendered token sequences.
func answerPrompts(t testing.TB, root string, reference answerReference) promptReference {
	t.Helper()
	asked := testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(reference.Prompts))))(t)
	if digest := sha256.Sum256(asked); hex.EncodeToString(digest[:]) != reference.PromptsSHA256 {
		t.Fatalf("%s is not the file the reference answered: write the answers again with %s", reference.Prompts, answersScript)
	}
	var prompts promptReference
	if err := json.Unmarshal(asked, &prompts); err != nil || len(prompts.Cases) != len(reference.Cases) || prompts.Protocol != reference.Protocol {
		t.Fatalf("%s holds %d cases asked as %q, the reference %d as %q: %v",
			reference.Prompts, len(prompts.Cases), prompts.Protocol, len(reference.Cases), reference.Protocol, err)
	}
	return prompts
}

// answerOnRunner is the answer comparison's reading of one chat case on runner: the reference's answer scored whole,
// and the runner's own greedy answer to the case's tokens, the evaluation's own generation but for the stop at an end
// of turn, read to newTokens, the length the reference wrote.
func answerOnRunner(ctx context.Context, runner *inference.Runner, ids []tokenizer.TokenID, own answerCase, newTokens int, greedy *sampling.Sampler) (float64, []tokenizer.TokenID, error) {
	scores, err := runner.ScoreContinuationTokens(ctx, ids, [][]tokenizer.TokenID{own.Generated})
	if err != nil {
		return 0, nil, fmt.Errorf("the reference's answer was not scored: %w", err)
	}
	answer, err := generateAnswer(ctx, runner, ids, newTokens, greedy)
	return scores[0].LogProbability, answer, err
}

// generateAnswer reads exactly the requested number of greedy tokens.
func generateAnswer(ctx context.Context, runner *inference.Runner, ids []tokenizer.TokenID, newTokens int, greedy *sampling.Sampler) ([]tokenizer.TokenID, error) {
	answer, _, err := runner.Generate(ctx, "", modelapi.GenerateOptions{
		PromptTokenIDs: ids, MaxNewTokens: newTokens, Sampler: greedy, DeviceGreedy: true, ContinueAfterEOG: true,
	})
	if err != nil || len(answer) != len(ids)+newTokens {
		return nil, fmt.Errorf("%d tokens came back for %d given and %d asked: %w", len(answer), len(ids), newTokens, err)
	}
	return answer[len(ids):], nil
}

// judgeAnswer judges an answer as the comparison holds a model to its reference: the reference's answer, scored at
// score on the model, stands apart from the reference's own score by its mean a token, past tolerance or not; and the
// model's greedy tokens part from the reference's, if they do, at the first token that differs, a flip where the
// reference held its token there by more than margin and a near tie where by no more. A reference may end its answer
// at the end of turn, where a served request stops, so only its own length is compared.
func judgeAnswer(own answerCase, score float64, generated []tokenizer.TokenID, tolerance, margin float64) precisionCase {
	judged := precisionCase{Name: own.Name, Apart: math.Abs(score-own.LogProbability) / float64(len(own.Generated)),
		Generated: slices.Clone(generated[:len(own.Generated)])}
	judged.Over = judged.Apart > tolerance
	for position, token := range own.Generated {
		if generated[position] != token {
			judged.PartsAt, judged.Flipped = &position, own.Margins[position] > margin
			break
		}
	}
	return judged
}

// TestGemmaPrecisionAxes exercises every projection and cache switch on
// the known cache-sensitive prompt. The served model still answers all
// prompts in TestModelsAnswerAsTransformersDoes.
func TestGemmaPrecisionAxes(t *testing.T) {
	measureGemmaPrecision(t, false)
}

// BenchmarkGemmaPrecisionAxes records all paths on one load across the
// complete reference. Use -benchtime=1x for one diagnostic comparison.
func BenchmarkGemmaPrecisionAxes(b *testing.B) {
	for b.Loop() {
		measureGemmaPrecision(b, true)
	}
}

// measureGemmaPrecision logs answer differences as evidence. An unreadable
// case or a load that ran none of the requested paths fails either run.
func measureGemmaPrecision(t testing.TB, full bool) {
	t.Helper()
	root := testcheck.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	evidence, reference, err := readPrecisionInputs(root, filepath.Join("testdata", "precision_evidence.json"))
	testcheck.NoError(t, err)
	prompts := answerPrompts(t, root, reference)
	if !full {
		index := slices.IndexFunc(reference.Cases, func(c answerCase) bool { return c.Name == "mmlu-pro/default/test/2406" })
		if index < 0 {
			t.Fatal("missing the cache-sensitive reference case")
		}
		reference.Cases = reference.Cases[index : index+1]
		prompts.Cases = prompts.Cases[index : index+1]
	}
	private, _ := overgodbtest.DataRoot(t)
	runner := testcheck.Must(modelcli.OpenRunner(t.Context(), private.Store, roots.ResolveModelPath(reference.File), inference.OpenOptions{}))(t)
	defer runner.Close()
	greedy := testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t)
	budget := testcheck.Must(runner.DeviceMemory(t.Context()))(t).FreeBytes
	var measured []precisionArm
	for _, path := range inference.ProjectionPaths() {
		arm := measurePrecisionPath(t, runner, path, evidence, reference, prompts, greedy, budget)
		arm.Complete = full
		if len(arm.Cases) != len(reference.Cases) || arm.Executed == "" {
			t.Fatalf("path %s did not record its cases and executed arithmetic", path)
		}
		measured = append(measured, arm)
	}
	if !slices.ContainsFunc(measured, func(arm precisionArm) bool { return arm.Fallback == "" }) {
		t.Fatal("every path fell back: the load ran none of them")
	}
	// An incomplete recorded arm means that unlisted answers matched.
	// Never pass a one-prompt smoke result to that comparison.
	if !full {
		testcheck.NoError(t, bindPrecisionArms(measured, evidence.Components, reference))
		return
	}
	evidence.Arms = append(evidence.Arms, measured...)
	testcheck.NoError(t, bindPrecisionEvidence(evidence, reference))
	t.Logf("measured arms:\n%s", testcheck.Must(json.MarshalIndent(measured, "", " "))(t))
	t.Logf("comparison:\n%s", testcheck.Must(json.MarshalIndent(comparePrecision(evidence, reference), "", " "))(t))
}

// measurePrecisionPath reads one arm on the shared load.
func measurePrecisionPath(
	t testing.TB, runner *inference.Runner, path inference.ProjectionPath, evidence precisionEvidence, reference answerReference,
	prompts promptReference, greedy *sampling.Sampler, budget uint64,
) precisionArm {
	t.Helper()
	arm := precisionArm{Label: "measured " + path.String(), Path: path.String(),
		Source: t.Name() + " on one load of " + reference.File}
	run, err := runner.RunOnProjections(t.Context(), path, func() error {
		usable, err := runner.UsableContext(budget)
		if err != nil {
			return err
		}
		arm.Context = int(usable)
		for index, own := range reference.Cases {
			ids := prompts.Cases[index].IDs
			if len(own.Generated) == 0 {
				return fmt.Errorf("empty reference answer for %s", own.Name)
			}
			// Each reference token's log-probability is its prefix's score less the shorter prefix's.
			prefixes := make([][]tokenizer.TokenID, len(own.Generated))
			for length := range prefixes {
				prefixes[length] = own.Generated[:length+1]
			}
			scores, err := runner.ScoreContinuationTokens(t.Context(), ids, prefixes)
			if err != nil {
				return err
			}
			// The final prefix already scores the complete answer.
			generated, err := generateAnswer(t.Context(), runner, ids, reference.NewTokens, greedy)
			if err != nil {
				return err
			}
			judged := judgeAnswer(own, scores[len(scores)-1].LogProbability, generated, answerTolerance, decisiveMargin)
			previous := 0.0
			for _, prefix := range scores {
				judged.Tokens = append(judged.Tokens, prefix.LogProbability-previous)
				previous = prefix.LogProbability
			}
			if judged.PartsAt == nil {
				arm.Same++
			}
			arm.Cases = append(arm.Cases, judged)
		}
		return nil
	})
	arm.Realized, arm.Executed = run.Realized.String(), run.Executed.Digest
	switch {
	case errors.Is(err, inference.ErrProjectionFallback):
		arm.Fallback = err.Error()
	case err != nil:
		t.Fatalf("the %s path: %v", path, err)
	}
	arm.Precision = precisionLevels(run.Realized, evidence.Components)
	return arm
}
