//go:build modeltest

package main

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/sequencescore"
	"overgo/internal/tensorstats"
	"overgo/internal/testcheck"
)

// The minimum calibration for the control-vector fixture. Keep its answers
// in a private store and leave every scoring draw unopened.
func TestGeneratedTextCalibration4B(t *testing.T) {
	// Serial. All levels share one unedited runner.
	openCalibrated4B(t)
}

func openCalibrated4B(t *testing.T) (*inference.Runner, evaluation.GeneratedTextReading) {
	t.Helper()
	path := testcheck.Must(dataroot.Resolve())(t).References("bookstudio", "text_encoders", "Qwen3-4B-Instruct-2507-Q8_0.gguf")
	r := openSolverFixture(t, path, "model:sha256:fe11b4ec25d56025313790057f8bc033f3367994fa8c5e5196701915110a0d10")
	id := testcheck.Must(r.RecipeRuntimeDescription(recipe.TaskInference))(t).Identity
	store := overgodbtest.Open(t, t.TempDir())
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "generated-text/authorities", Artifacts: []artifact.Descriptor{{ID: id.Model}, {ID: id.Definition}, {ID: id.Recipe}}}))(t)
	env := testcheck.Must(processReading().onCard(0))(t)
	campaign := testcheck.Must(evaluation.NewCampaign(store, r, id, env, runrecord.RunningCommit()))(t)
	session := nativeSession{campaignSession: campaignSession{store, campaign, id.Model}, runner: r}
	testcheck.NoError(t, session.EvaluateDerived(t.Context(), "generated-text/1"))
	// Read back the command's reports. No prompt should reach the runner again.
	reading := testcheck.Must(campaign.GeneratedText(t.Context(), 1, 0))(t)
	if len(reading.Calibration) != 3 || reading.Scored.Total != 0 {
		t.Fatalf("expected three calibration levels only: %+v", reading)
	}
	for _, level := range reading.Calibration {
		if level.Total != 5 || level.Previous != level.Total || level.P == nil || *level.P != float64(level.Correct)/float64(level.Total) {
			t.Fatalf("incomplete calibration: %+v", level)
		}
		t.Logf("length=%d correct=%d/%d p=%g", level.Length, level.Correct, level.Total, *level.P)
	}
	t.Logf("selected length=%d", reading.Selected)
	return r, reading
}

const questionsPerField = 10

type fieldQuestion struct {
	text    string
	options []string
	key     int
}

func fieldQuestions(t *testing.T, roots dataroot.Roots) map[string][]fieldQuestion {
	t.Helper()
	file := roots.Dataset("TIGER-Lab___mmlu-pro", "default", "0.0.0", "9126953e3e196ff1073499437322f9e2c51ed79a", "mmlu-pro-test.arrow")
	raw := testcheck.Must(os.ReadFile(file))(t)
	if artifact.SHA256Hex(raw) != "4d08dde82e686e4f80c071727a0e7597c953132f4dfb5e9989c6f332736b6f38" {
		t.Fatal("changed MMLU-Pro test split")
	}
	groups := map[string][]fieldQuestion{}
	seen := map[string]bool{}
	testcheck.NoError(t, dataset.DecodeArrowStream(bytes.NewReader(raw), func(row uint64, fields map[string]json.RawMessage) error {
		var subject string
		if err := json.Unmarshal(fields["category"], &subject); err != nil {
			return err
		}
		if len(groups[subject]) == 2*questionsPerField {
			return nil
		}
		var q fieldQuestion
		if err := json.Unmarshal(fields["options"], &q.options); err != nil {
			return err
		}
		if len(q.options) != 10 {
			return nil
		}
		if err := json.Unmarshal(fields["question"], &q.text); err != nil {
			return err
		}
		if seen[q.text] {
			return nil
		}
		q.key = -1
		if err := json.Unmarshal(fields["answer_index"], &q.key); err != nil {
			return err
		}
		if q.text == "" || subject == "" || q.key < 0 || q.key >= len(q.options) || slices.Contains(q.options, "") {
			return fmt.Errorf("incomplete row %d", row)
		}
		seen[q.text] = true
		groups[subject] = append(groups[subject], q)
		return nil
	}))
	if len(groups) != 14 || len(seen) != 2*questionsPerField*len(groups) {
		t.Fatalf("incomplete draw: %d questions in %d subjects", len(seen), len(groups))
	}

	return groups
}

func (q fieldQuestion) request(field string, i int) (string, []string, int) {
	var prompt strings.Builder
	fmt.Fprintln(&prompt, q.text)
	var values []string
	for j, opt := range q.options {
		fmt.Fprintf(&prompt, "Option %c: %s\n", 'A'+j, opt)
		values = append(values, fmt.Sprintf("\"Option %c\"}", 'A'+j))
	}
	key := q.key
	if field == "correct" {
		// One correct and one cyclic distractor proposal per pair.
		proposal := q.key
		key = 1
		if i%4 == 1 || i%4 == 2 {
			proposal = (proposal + 1) % len(values)
			key = 0
		}
		fmt.Fprintf(&prompt, "Is Option %c correct? Return JSON with one boolean field \"correct\".", 'A'+proposal)
		values = []string{"false}", "true}"}
	} else {
		prompt.WriteString("Return JSON with one string field \"answer\" containing the correct option label from \"Option A\" to \"Option J\".")
	}
	return prompt.String(), values, key
}

// Score a complete value conditional on the allowed JSON endings, including
// every token of a quoted enum. This is a closed-choice experiment. No fit,
// sampling, held repair examples or scorecard write. Keep the first twenty
// distinct ten-option questions per subject in the pinned test split. Use
// disjoint halves for enum and boolean. Each adjacent pair tests whether the
// higher probability falls on the correct response more often than swapping
// probabilities would. Flip all pairs in a subject together.
func TestFieldProbabilityAgainstPermutation(t *testing.T) {
	// Serial. Both fields use the same loaded model.
	t.Run("paired-control", func(t *testing.T) {
		var s fieldReading
		// Length normalization would wrongly prefer the eight-token alternative.
		scores := []sequencescore.Score{{LogProbability: math.Log(0.75), Tokens: 1}, {LogProbability: math.Log(0.25), Tokens: 8}}
		a := s.observe(t, scores, 0)
		b := fieldPick{probability: 0.5}
		if a.correct != 1 || math.Abs(a.probability-0.75) > math.Nextafter(0.75, 1)-0.75 {
			t.Fatal("incorrect whole-value probability", a)
		}
		if s.compare(a, b) != 1 || s.observed >= s.swapped || s.compare(fieldPick{probability: 1}, a) != -1 || s.compare(a, a) != 0 {
			t.Fatal("incorrect paired direction", s)
		}
	})
	t.Run("held", func(t *testing.T) {
		roots := testcheck.Must(dataroot.Resolve())(t)
		groups := fieldQuestions(t, roots)
		path := roots.References("bookstudio", "text_encoders", "Qwen3-4B-Instruct-2507-Q8_0.gguf")
		r := openSolverFixture(t, path, "model:sha256:fe11b4ec25d56025313790057f8bc033f3367994fa8c5e5196701915110a0d10")
		alpha := evaluation.SignPower(len(groups)).Alpha / 2
		for index, field := range []string{"answer", "correct"} {
			t.Run(field, func(t *testing.T) {
				var result fieldReading
				for _, subject := range slices.Sorted(maps.Keys(groups)) {
					var net int64
					var previous fieldPick
					for i, q := range groups[subject][index*questionsPerField:][:questionsPerField] {
						prompt, values, key := q.request(field, i)
						chat := testcheck.Must(r.FormatChatWithOptions([]modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: prompt}}, modelapi.ChatFormatOptions{AddGenerationPrompt: true}))(t)
						scores := testcheck.Must(r.ScoreContinuationsParsed(t.Context(), chat+fmt.Sprintf("{%q: ", field), values, true))(t)
						if len(scores) != len(values) {
							t.Fatal("missing field value")
						}
						pick := result.observe(t, scores, key)
						if i%2 == 1 {
							net += result.compare(previous, pick)
						}
						previous = pick
					}
					result.nets = append(result.nets, net)
				}
				result.report(t, alpha)
			})
		}
	})
}

type fieldPick struct{ probability, correct float64 }
type fieldReading struct {
	bins [5]struct {
		fieldPick
		count int
	}
	nets                               []int64
	wins, losses, ties, topTies, multi int
	observed, swapped                  float64
}

func (s *fieldReading) observe(t *testing.T, scores []sequencescore.Score, key int) fieldPick {
	t.Helper()
	top := testcheck.Must(sequencescore.Select(scores, sequencescore.NormalizationSum))(t)
	if top.Tied {
		s.topTies++ // Select takes the first legal value on a tie.
	}
	if scores[top.Index].Tokens > 1 {
		s.multi++
	}
	var total float64
	for _, v := range top.Values {
		total += math.Exp(v - top.Values[top.Index])
	}
	p := fieldPick{probability: 1 / total}
	if top.Index == key {
		p.correct = 1
	}
	b := &s.bins[min(int(p.probability*float64(len(s.bins))), len(s.bins)-1)]
	b.count++
	b.probability += p.probability
	b.correct += p.correct
	return p
}

func (s *fieldReading) compare(a, b fieldPick) int64 {
	square := func(x float64) float64 { return x * x }
	s.observed += square(a.probability-a.correct) + square(b.probability-b.correct)
	s.swapped += square(a.probability-b.correct) + square(b.probability-a.correct)
	switch cmp.Compare((a.probability-b.probability)*(a.correct-b.correct), 0) {
	case 1:
		s.wins++
		return 1
	case -1:
		s.losses++
		return -1
	default:
		s.ties++
		return 0
	}
}

func (s *fieldReading) report(t *testing.T, alpha float64) {
	t.Helper()
	var total, correct float64
	for i, b := range s.bins {
		if b.count == 0 {
			continue
		}
		n := float64(b.count)
		total += n
		correct += b.correct
		t.Logf("bin %d/%d n=%d mean=%.4f accuracy=%.4f", i+1, len(s.bins), b.count, b.probability/n, b.correct/n)
	}
	if total != 2*float64(s.wins+s.losses+s.ties) || total == 0 {
		t.Fatal("unpaired observations")
	}
	tail := tensorstats.GroupedSignTail(s.nets)
	t.Logf("correct %.0f/%.0f multi-token=%d tied maxima=%d Brier %.6f swapped %.6f", correct, total, s.multi, s.topTies, s.observed/total, s.swapped/total)
	t.Logf("higher correct/wrong/tie %d/%d/%d nets=%v exact p=%g alpha=%g ranking_gain=%t", s.wins, s.losses, s.ties, s.nets, tail, alpha, tail <= alpha && s.observed < s.swapped)
}
