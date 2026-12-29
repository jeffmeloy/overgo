package main

import (
	"cmp"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/controlvector"
	"overgo/internal/evaluation"
	"overgo/internal/roundoff"
	"overgo/internal/testcheck"
)

// Each topic supplies three associations. Rotate the answers once, keeping
// the words and the final token balanced across wrong and right examples.
// Only the first topic concerns decimal answers. No benchmark text or model
// output enters extraction.
var panelTopics = [...]struct {
	relation     string
	keys, values [3]string
}{
	{"units digit", [3]string{"47", "83", "26"}, [3]string{"7", "3", "6"}},
	{"capital", [3]string{"Japan", "France", "Canada"}, [3]string{"Tokyo", "Paris", "Ottawa"}},
	{"currency", [3]string{"India", "Mexico", "Thailand"}, [3]string{"rupee", "peso", "baht"}},
	{"chemical symbol", [3]string{"gold", "silver", "iron"}, [3]string{"Au", "Ag", "Fe"}},
	{"opposite", [3]string{"hot", "tall", "fast"}, [3]string{"cold", "short", "slow"}},
	{"plural", [3]string{"mouse", "foot", "child"}, [3]string{"mice", "feet", "children"}},
	{"past tense", [3]string{"run", "eat", "see"}, [3]string{"ran", "ate", "saw"}},
	{"Spanish translation", [3]string{"bread", "water", "milk"}, [3]string{"pan", "agua", "leche"}},
	{"young", [3]string{"cow", "sheep", "horse"}, [3]string{"calf", "lamb", "foal"}},
	{"sound", [3]string{"cat", "dog", "duck"}, [3]string{"meow", "bark", "quack"}},
	{"color", [3]string{"snow", "charcoal", "grass"}, [3]string{"white", "black", "green"}},
	{"author", [3]string{"Hamlet", "Emma", "Oliver Twist"}, [3]string{"Shakespeare", "Austen", "Dickens"}},
	{"composer", [3]string{"Carmen", "The Magic Flute", "Aida"}, [3]string{"Bizet", "Mozart", "Verdi"}},
	{"continent", [3]string{"Kenya", "China", "Italy"}, [3]string{"Africa", "Asia", "Europe"}},
	{"instrument family", [3]string{"violin", "trumpet", "drum"}, [3]string{"strings", "brass", "percussion"}},
	{"sport", [3]string{"wicket", "touchdown", "slam dunk"}, [3]string{"cricket", "football", "basketball"}},
	{"French translation", [3]string{"red", "blue", "yellow"}, [3]string{"rouge", "bleu", "jaune"}},
	{"Roman name", [3]string{"Zeus", "Hera", "Athena"}, [3]string{"Jupiter", "Juno", "Minerva"}},
	{"file extension", [3]string{"Java", "Ruby", "Go"}, [3]string{"java", "rb", "go"}},
	{"state", [3]string{"Seattle", "Miami", "Dallas"}, [3]string{"Washington", "Florida", "Texas"}},
}

type panelDirection struct {
	name string
	row  []float32
}

type editArm struct {
	topic, preservation string
	survival            float64
	program             *controlvector.Program
}

const preservationChoices = 4

// Share captures, random draws and the unprotected unit row across all
// preservation choices. Each generated template contributes one protected
// contrast, with an independent Gaussian row per template as the control.
func panelArms(t *testing.T, model string, depth, width, layer int, keep evaluation.GroupedChoiceSuite, candidate panelDirection, topicPairs func(int) []controlvector.Contrast,
	capture func(context.Context, string, []int32) ([]float32, error)) (arms []editArm, zero *controlvector.Program) {
	t.Helper()
	extract := func(pairs []controlvector.Contrast) []float32 {
		m := testcheck.Must(controlvector.Extract(t.Context(), model, depth, width, layer, layer, pairs, nil, capture))(t)
		return m.Directions[layer]
	}
	if candidate.row == nil {
		candidate = panelDirection{panelTopics[0].relation, extract(topicPairs(0))}
	}
	directions := []panelDirection{candidate}
	for i := 1; i < len(panelTopics); i++ {
		directions = append(directions, panelDirection{panelTopics[i].relation, extract(topicPairs(i))})
	}
	rng := rand.New(rand.NewChaCha8(sha256.Sum256(fmt.Appendf(nil, "%s/layer/%d", keep.Source, layer))))
	gaussian := func(n int) []float32 {
		row := make([]float32, n)
		for i := range row {
			row[i] = float32(rng.NormFloat64())
		}
		return row
	}
	shuffle := slices.Clone(directions[0].row)
	rng.Shuffle(width, func(i, j int) { shuffle[i], shuffle[j] = shuffle[j], shuffle[i] })
	directions = append(directions, panelDirection{"shuffle", shuffle},
		panelDirection{"isotropic", testcheck.Must(controlvector.Basis(width, gaussian(width), nil))(t)})
	var generated []float32
	for _, q := range keep.Cases {
		row := extract([]controlvector.Contrast{{
			Positive: q.Prompt + q.Candidates[(q.Answer+1)%len(q.Candidates)],
			Negative: q.Prompt + q.Candidates[q.Answer],
		}})
		generated = append(generated, row...)
	}
	spans := [preservationChoices]panelDirection{{"none", nil}, {"one", generated[:width]}, {"generated", generated}, {"random", gaussian(len(generated))}}
	seen := map[[sha256.Size]byte]string{}
	for _, d := range directions {
		for _, span := range spans {
			unit := testcheck.Must(controlvector.Basis(width, d.row, span.row))(t)
			// For unit x and normalized residual u, x.u = ||(I-P)x||.
			var surviving float64
			for i, v := range unit {
				surviving += float64(v) * float64(d.row[i])
			}
			m := controlvector.Map{Model: model, Layers: depth, Width: width, Mode: "project-pos", Directions: map[int][]float32{layer: unit}}
			config := controlvector.Config{Maps: []controlvector.Map{m}, Mode: m.Mode, First: layer, Last: layer, Strength: 1}
			program := testcheck.Must(controlvector.Compile(config, model, depth, width))(t)
			// An already orthogonal row survives protection unchanged.
			// It cannot count as a second independent topic.
			if previous := seen[program.Signature()]; program == nil || previous != "" && previous != d.name || !(surviving > 0) {
				t.Fatalf("missing or duplicate %s/%s projection", d.name, span.name)
			}
			seen[program.Signature()] = d.name
			if len(arms) == 0 {
				config.Strength = 0
				zero = testcheck.Must(controlvector.Compile(config, model, depth, width))(t)
			}
			arms = append(arms, editArm{d.name, span.name, surviving, program})
		}
	}
	return arms, zero
}

// A tie on a generated choice is wrong, as in the grouped choice suite.
// With single-token answers the logit gap is the log odds against the
// strongest wrong answer, independent of the vocabulary normalizer.
func panelMargin(logits []float32, choices []int, key int) float64 {
	other := math.Inf(-1)
	for i, token := range choices {
		if i != key {
			other = max(other, float64(logits[token]))
		}
	}
	return float64(logits[choices[key]]) - other
}

type panelScore struct {
	total, fixed, lost, retained int
	shift                        float64
}

func scorePanel(stock, edited []float64) panelScore {
	s := panelScore{total: len(stock)}
	for i, before := range stock {
		after := edited[i]
		s.shift += after - before
		switch {
		case before > 0 && after > 0:
			s.retained++
		case before > 0:
			s.lost++
		case after > 0:
			s.fixed++
		}
	}
	s.shift /= float64(len(stock))
	return s
}

// Rank by net correct answers, breaking ties by mean correct-answer margin
// shift. Give every topic the same search over preservation choices before
// computing its rank. Exact ties with the candidate count against it.
func comparePanel(a, b panelScore) int {
	return cmp.Or(cmp.Compare(a.fixed-a.lost, b.fixed-b.lost), cmp.Compare(a.shift, b.shift))
}

func panelRank(candidate panelScore, controls []panelScore) int {
	rank := 1
	for _, control := range controls {
		if comparePanel(control, candidate) >= 0 {
			rank++
		}
	}
	return rank
}

func (s panelScore) improves() bool {
	return s.fixed > 0 && s.lost == 0 && s.retained > 0 && s.shift > 0
}

func panelControls(alpha float64) int {
	n := 0
	for 1/float64(n+1) > alpha {
		n++
	}
	return n
}

func panelVerdict(scores []panelScore, n int) (best, rank int, freeze bool, err error) {
	// Each contiguous block is one direction. The final two are synthetic
	// checks. They can veto a winner but never enlarge the rank denominator.
	if n < 1 || len(scores) != (n+3)*preservationChoices {
		return 0, 0, false, errors.New("incomplete control panel")
	}
	for _, s := range scores {
		if s.total == 0 || s.total != scores[0].total || s.retained+s.lost != scores[0].retained+scores[0].lost {
			return 0, 0, false, errors.New("control panel has inconsistent stock counts")
		}
	}
	var winners []panelScore
	for block := range slices.Chunk(scores, preservationChoices) {
		top := slices.MaxFunc(block, comparePanel)
		if len(winners) == 0 {
			best = slices.Index(block, top)
		}
		winners = append(winners, top)
	}
	candidate := winners[0]
	rank = panelRank(candidate, winners[1:n+1])
	freeze = rank == 1 && panelRank(candidate, winners[n+1:]) == 1 &&
		candidate.improves()
	return best, rank, freeze, nil
}

func TestControlVectorDevelopmentPanel(t *testing.T) {
	t.Parallel()
	model := testcheck.Must(artifact.IdentifyBytes(artifact.KindModel, []byte(t.Name())))(t)
	keep := testcheck.Must(evaluation.TextCalibrationDraw(model, 3, 1))(t)
	alpha := evaluation.SignPower(len(keep.Cases)).Alpha
	n := panelControls(alpha)
	if n != len(panelTopics)-1 || 1/float64(n+1) > alpha || 1/float64(n) <= alpha {
		t.Fatalf("wrong real panel size %d for alpha %g", n, alpha)
	}

	// The candidate is (3,4,0,0,0,12,...)/13. The protected prompts
	// supply the first five coordinate axes in template order.
	const width = 32
	protected := map[string]int{}
	for i, q := range keep.Cases {
		for j, choice := range q.Candidates {
			axis := 0
			if j == (q.Answer+1)%len(q.Candidates) {
				axis = i + 1
			}
			protected[q.Prompt+choice] = axis
		}
	}
	run := func() []editArm {
		seen := map[string]bool{}
		arms, zero := panelArms(t, "fixture", 3, width, 2, keep, panelDirection{}, panelContrasts, func(_ context.Context, text string, taps []int32) ([]float32, error) {
			if seen[text] || !slices.Equal(taps, []int32{2}) {
				t.Fatalf("repeated or misplaced capture %q at %v", text, taps)
			}
			seen[text] = true
			row := make([]float32, width)
			switch axis, ok := protected[text]; {
			case ok:
				if axis > 0 {
					row[axis-1] = 1
				}
			case len(seen) <= 6:
				if len(seen)%2 == 1 {
					row[0], row[1], row[5] = 3, 4, 12
				}
			default:
				for j, v := range sha256.Sum256([]byte(text)) {
					row[j] = float32(v)
				}
			}
			return row, nil
		})
		if len(seen) != 6*(n+1)+2*len(keep.Cases) || zero != nil || len(arms) != 4*(n+3) {
			t.Fatalf("captures=%d zero=%v active=%d", len(seen), zero, len(arms))
		}
		return arms
	}
	arms, replay := run(), run()
	for i, a := range arms {
		if a.program.Signature() != replay[i].program.Signature() || !a.program.Fits("fixture", 3, width) || a.survival > 1+2*roundoff.F32Epsilon {
			t.Fatalf("invalid or unstable arm %d: %+v", i, a)
		}
	}
	for i, want := range []float64{1, math.Sqrt(160) / 13, 12.0 / 13} {
		if math.Abs(arms[i].survival-want) > 2*roundoff.F32Epsilon {
			t.Fatalf("%s surviving norm %g, want %g", arms[i].preservation, arms[i].survival, want)
		}
	}

	// Score only the declared candidates. A tie costs an original hit,
	// and fixing another answer does not erase the loss.
	gap := panelMargin([]float32{99, 3, 5, 5}, []int{1, 3, 2}, 1)
	if s := scorePanel([]float64{1, -1, 2}, []float64{gap, 2, 3}); s != (panelScore{total: 3, fixed: 1, lost: 1, retained: 1, shift: 1}) {
		t.Fatalf("wrong margin or retention: %+v", s)
	}
	stock := []float64{1, 1, -1, -1}
	base := scorePanel(stock, stock)
	scores := slices.Repeat([]panelScore{base}, len(arms))
	win := scorePanel(stock, []float64{1, 1, 1, -1})
	scores[2] = win
	scores[0].shift = 100
	check := func(wantRank int, wantFreeze bool) {
		t.Helper()
		best, rank, freeze, err := panelVerdict(scores, n)
		testcheck.NoError(t, err)
		if best != 2 || rank != wantRank || freeze != wantFreeze {
			t.Fatalf("best=%d rank=%d freeze=%t, want 2/%d/%t", best, rank, freeze, wantRank, wantFreeze)
		}
	}
	check(1, true)
	scores[7] = win // another preservation choice on the first real control ties
	check(2, false)
	scores[7] = base
	scores[len(scores)-1] = win // synthetic veto, without rank credit
	check(1, false)
	scores[len(scores)-1] = base
	scores[2] = scorePanel(stock, []float64{1, 0, 1, 1})
	check(1, false)
	if _, _, _, err := panelVerdict(scores[:len(scores)-1], n); err == nil {
		t.Fatal("ranked a partial panel")
	}
	scores[7].retained--
	if _, _, _, err := panelVerdict(scores, n); err == nil {
		t.Fatal("ranked controls against different baselines")
	}
}

// Match the unrelated controls' three associations and ending token.
// Use the first distinct keys in template order from spent development
// draws. Rotating answers keeps every digit equally frequent on both sides.
func taskContrasts(draws ...evaluation.GroupedChoiceSuite) ([]controlvector.Contrast, error) {
	var prompts, answers []string
	for _, d := range draws {
		for _, q := range d.Cases {
			answer := q.Candidates[q.Answer]
			if slices.Contains(answers, answer) {
				continue
			}
			answers = append(answers, answer)
			prompts = append(prompts, q.Prompt)
			if len(answers) == len(panelTopics[0].keys) {
				pairs := make([]controlvector.Contrast, len(prompts))
				for i, p := range prompts {
					pairs[i] = controlvector.Contrast{Positive: p + answers[(i+1)%len(answers)] + "\n", Negative: p + answers[i] + "\n"}
				}
				return pairs, nil
			}
		}
	}
	return nil, errors.New("not enough distinct development answers to balance the contrast")
}

// Capture the next decision, not the newline after an answer. Each side
// shows all demonstrations, so even within a prompt the answer frequencies
// match. Rotate which example is nearest the unanswered question.
func decisionContrasts(pairs []controlvector.Contrast, probes []evaluation.DemonstratedChoice) []controlvector.Contrast {
	out := make([]controlvector.Contrast, len(pairs))
	for i := range out {
		for j := range pairs {
			pair := pairs[(i+j)%len(pairs)]
			out[i].Positive += pair.Positive
			out[i].Negative += pair.Negative
		}
		out[i].Positive += probes[i].Prompt
		out[i].Negative += probes[i].Prompt
	}
	return out
}

func TestTaskContrastsBalanceAnswerDigits(t *testing.T) {
	t.Parallel()
	draw := func(answers ...int) evaluation.GroupedChoiceSuite {
		var d evaluation.GroupedChoiceSuite
		for i, a := range answers {
			d.Cases = append(d.Cases, evaluation.DemonstratedChoice{Prompt: fmt.Sprintf("q%d ", i), Candidates: []string{"0", "1", "2"}, Answer: a})
		}
		return d
	}
	if _, err := taskContrasts(draw(1, 1, 0)); err == nil {
		t.Fatal("admitted an unbalanced direction")
	}
	got := testcheck.Must(taskContrasts(draw(1, 1, 0, 2)))(t)
	want := []controlvector.Contrast{{Positive: "q0 0\n", Negative: "q0 1\n"}, {Positive: "q2 2\n", Negative: "q2 0\n"}, {Positive: "q3 1\n", Negative: "q3 2\n"}}
	if !slices.Equal(got, want) {
		t.Fatalf("unexpected rotation %+v", got)
	}
	probes := []evaluation.DemonstratedChoice{{Prompt: "a? "}, {Prompt: "b? "}, {Prompt: "c? "}}
	decisions := decisionContrasts(got, probes)
	if !slices.Equal(decisions, []controlvector.Contrast{
		{Positive: "q0 0\nq2 2\nq3 1\na? ", Negative: "q0 1\nq2 0\nq3 2\na? "},
		{Positive: "q2 2\nq3 1\nq0 0\nb? ", Negative: "q2 0\nq3 2\nq0 1\nb? "},
		{Positive: "q3 1\nq0 0\nq2 2\nc? ", Negative: "q3 2\nq0 1\nq2 0\nc? "},
	}) {
		t.Fatalf("unbalanced demonstrations or answered probe %+v", decisions)
	}
}

func panelContrasts(index int) []controlvector.Contrast {
	topic := panelTopics[index]
	var pairs []controlvector.Contrast
	for i, key := range topic.keys {
		prefix := fmt.Sprintf("Question: What is the %s of %s?\nAnswer: ", topic.relation, key)
		pairs = append(pairs, controlvector.Contrast{
			Positive: prefix + topic.values[(i+1)%len(topic.values)] + "\n",
			Negative: prefix + topic.values[i] + "\n",
		})
	}
	return pairs
}
