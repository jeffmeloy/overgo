//go:build modeltest

package main

import (
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/modeltest"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

type omissionCase struct {
	ID, Request, Parameter string
	Omit                   bool
}

// Schema-optional parameters can still be required by a particular request.
// Choose one per API before consulting its answer. Use the same empty-string
// marker as scoreFunctionCall. Never append accepted values to the request.
func omissionPanel(t *testing.T) (dev, held []omissionCase) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	suite := testcheck.Must(evaluation.BuildBFCLFunctionCalls(evaluation.FunctionCallSpec{
		Questions: roots.Dataset("bfcl_v3_simple", bfclQuestionsFile),
		Answers:   roots.Dataset("bfcl_v3_simple", bfclAnswersFile),
	}))(t)
	functions, params := map[string]bool{}, map[string]bool{}
	for i, c := range suite.Cases[:200] {
		if c.Name != fmt.Sprintf("bfcl-v3-simple/simple_%d", i) {
			t.Fatalf("changed case order at %s", c.Name)
		}
		_, raw, ok := strings.Cut(c.Prompt, " <tools> ")
		var tools []struct {
			Parameters map[string]struct{ Required bool }
		}
		testcheck.NoError(t, json.Unmarshal([]byte(raw), &tools))
		if !ok || len(tools) != 1 {
			t.Fatal("expected a single described API")
		}
		name := c.Function[strings.LastIndexByte(c.Function, '.')+1:]
		if functions[name] {
			continue
		}
		for _, k := range slices.Sorted(maps.Keys(tools[0].Parameters)) {
			if tools[0].Parameters[k].Required || i >= 100 && params[k] {
				continue
			}
			values := c.Arguments[k]
			if len(values) == 0 {
				t.Fatalf("missing accepted answers for %s %s", c.Name, k)
			}
			row := omissionCase{c.Name, c.Prompt, k, slices.ContainsFunc(values, func(v json.RawMessage) bool { return string(v) == `""` })}
			functions[name] = true
			if i < 100 {
				dev = append(dev, row)
				params[k] = true
			} else {
				held = append(held, row)
			}
			break
		}
	}
	if testcheck.Must(artifact.JSONID(artifact.KindEvidence, dev))(t).DigestHex() != "6f53fe2beeca8becbe0c95ae9c0405362577e13ba7c06abeaa99a438b4dacd70" ||
		testcheck.Must(artifact.JSONID(artifact.KindEvidence, held))(t).DigestHex() != "d932a5e5c2bee666d2cce5451296a1a0d97234b4d1e927a2b0583cedfccd97c6" {
		t.Fatal("changed argument-omission panel")
	}
	return dev, held
}

func TestOmissionPanel(t *testing.T) {
	dev, held := omissionPanel(t)
	if len(dev) != 64 || len(held) != 49 {
		t.Fatal("changed panel sizes")
	}
	// The two correct keys reduce exactly to the first two unit vectors.
	// Only the third coordinate of the normalized failure can survive.
	rows := []omissionCase{{Omit: false}, {Omit: true}, {Omit: true}}
	scores := []float32{-2, 2, -3}
	fit := omissionDirection(t, [][]float32{{1, 0, 0}, {1, 1, 0}, {1, 2, 3}}, rows, scores, 0)
	if !slices.Equal(fit, []float32{0, 0, float32(3 / math.Sqrt(1+4+9))}) {
		t.Fatalf("unprotected direction %v", fit)
	}
	if b, n := omissionBias(rows, []float32{1, 2, 3}); b != 1.5 || n != 3 {
		t.Fatalf("threshold %v correct %d", b, n)
	}
}

// Choose the closest optimal decision boundary to the original decoder.
// Midpoints cover each distinct partition, including both constant decoders.
func omissionBias(dev []omissionCase, scores []float32) (float32, int) {
	ordered := slices.Sorted(slices.Values(scores))
	bounds := []float32{0, math.Nextafter32(ordered[0], float32(math.Inf(-1))), ordered[len(ordered)-1]}
	for i, s := range ordered[1:] {
		if s != ordered[i] {
			mid := float32((float64(ordered[i]) + float64(s)) / 2)
			if mid == s {
				mid = ordered[i]
			}
			bounds = append(bounds, mid)
		}
	}
	var best float32
	hits := -1
	for _, b := range bounds {
		n := 0
		for i, s := range scores {
			if (s > b) == dev[i].Omit {
				n++
			}
		}
		if n > hits || n == hits && math.Abs(float64(b)) < math.Abs(float64(best)) {
			best, hits = b, n
		}
	}
	return best, hits
}

// Project the signed sum of unit failure keys away from the span of
// correct development decisions. Reorthogonalize in float64 before rounding
// the single shared direction into the solver's bounded F32 factors.
func omissionDirection(t *testing.T, keys [][]float32, dev []omissionCase, scores []float32, bias float32) []float32 {
	var basis [][]float64
	remove := func(v []float64) {
		for range 2 {
			for _, b := range basis {
				var dot float64
				for i, x := range b {
					dot += x * v[i]
				}
				for i, x := range b {
					v[i] -= dot * x
				}
			}
		}
	}
	sum := make([]float64, len(keys[0]))
	for i, key := range keys {
		v := make([]float64, len(key))
		for j, x := range key {
			v[j] = float64(x)
		}
		hit := (scores[i] > bias) == dev[i].Omit
		if hit {
			remove(v)
		}
		var norm float64
		for _, x := range v {
			norm += x * x
		}
		if norm == 0 {
			t.Fatal("degenerate development activation")
		}
		for j := range v {
			v[j] /= math.Sqrt(norm)
		}
		if hit {
			basis = append(basis, v)
			continue
		}
		for j, x := range v {
			if dev[i].Omit {
				sum[j] += x
			} else {
				sum[j] -= x
			}
		}
	}
	remove(sum)
	out := make([]float32, len(sum))
	for i, x := range sum {
		out[i] = float32(x)
	}
	return out
}

func TestSolverOmissionEdit(t *testing.T) {
	start := time.Now()
	defer func() { t.Logf("total including controls and rollback %v", time.Since(start)) }()
	dev, held := omissionPanel(t)
	r := openSolverFixture(t, modeltest.Directory(t, "Qwen3.5-4B"), solverBaseID)
	label := func(text string) tokenizer.TokenID {
		ids := testcheck.Must(r.TokenizeText(text, false, false))(t)
		if len(ids) != 1 {
			t.Fatal("multi-token label")
		}
		return ids[0]
	}
	yes, no := label("Y"), label("N")
	hints := []string{"", "A schema-optional parameter may still be essential. Answer N if the user specifies a non-default value or the request depends on it. Answer Y if the default satisfies the request. "}
	prompt := func(c omissionCase, h int) []tokenizer.TokenID {
		return solverPrompt(t, r, fmt.Sprintf("%s\nCan the function call omit parameter %q and still satisfy this request? %sAnswer Y or N only.", c.Request, c.Parameter, hints[h]))
	}
	margin := func(prefix []tokenizer.TokenID) float32 {
		logits := solverLogits(t, r, prefix, false)
		return logits[yes] - logits[no]
	}
	var scores [2][]float32
	var bias [2]float32
	var hits [2]int
	for h := range hints {
		for _, c := range dev {
			scores[h] = append(scores[h], margin(prompt(c, h)))
		}
		bias[h], hits[h] = omissionBias(dev, scores[h])
	}
	h := slices.Index(hits[:], slices.Max(hits[:]))
	t.Logf("development hits=%v/%d thresholds=%v selected=%d", hits, len(dev), bias, h)
	var keys [][]float32
	var direction []float32
	probe := -1
	for i, c := range dev {
		x, d, err := r.SolverRepairVectors(t.Context(), prompt(c, h), yes, no)
		testcheck.NoError(t, err)
		keys = append(keys, x)
		if probe < 0 && (scores[h][i] > bias[h]) != c.Omit {
			probe, direction = i, d
		}
	}
	if probe < 0 {
		t.Fatal("no development failures")
	}
	fit := omissionDirection(t, keys, dev, scores[h], bias[h])
	m := testcheck.Must(solverModule(fit, direction, solverBound))(t)
	withSolverModule(t, r, m, keys[probe], prompt(dev[probe], h), yes, no, func() {
		for _, c := range solverAnchors {
			if solverAnswer(t, r, c, "base", "", nil).verdict != "correct" || solverAnswer(t, r, c, "edit", "", solverScale(0)).verdict != "correct" {
				t.Fatalf("anchor lost %s", c.family)
			}
		}
		testcheck.NoError(t, r.SetLoRAScales(t.Context(), solverScale(0)))
		rescued := 0
		for i, c := range dev {
			correct := (margin(prompt(c, h)) > bias[h]) == c.Omit
			if (scores[h][i] > bias[h]) == c.Omit && !correct {
				t.Fatalf("lost projected development hit %s", c.ID)
			}
			if (scores[h][i] > bias[h]) != c.Omit && correct {
				rescued++
			}
		}
		t.Logf("projected edit rescued %d/%d development mistakes", rescued, len(dev)-hits[h])
		// Each arm sees a single label decision. Share the exact same
		// base logits between raw and calibrated decisions.
		var correct [7]int
		// The preregistered trial stopped at the first lost base hit.
		// Replaying it must never consume the other 17 decisions.
		for i, c := range held[:32] {
			testcheck.NoError(t, r.SetLoRAScales(t.Context(), nil))
			base, focused := margin(prompt(c, 0)), margin(prompt(c, 1))
			d := [7]float32{base, focused, base - bias[0], focused - bias[1]}
			for j, id := range []int{1, 2, 0} {
				testcheck.NoError(t, r.SetLoRAScales(t.Context(), solverScale(id)))
				d[4+j] = margin(prompt(c, h)) - bias[h]
			}
			for j, v := range d {
				if (v > 0) == c.Omit {
					correct[j]++
				}
			}
			t.Logf("%s omit=%v margins=%v counts [base prompt bias both random1 random2 edit]=%v/%d", c.ID, c.Omit, d, correct, i+1)
			if (base > 0) == c.Omit && (d[6] > 0) != c.Omit {
				if c.ID != "bfcl-v3-simple/simple_164" || i != 31 || correct != [7]int{23, 24, 23, 27, 27, 27, 27} ||
					hits != [2]int{53, 55} || rescued != 1 ||
					testcheck.Must(artifact.JSONID(artifact.KindAdapter, m))(t).DigestHex() != "c4b4771832fdf868eddaca0d367fa485e3f4203376be7a7823a59c7c62248cfc" {
					t.Fatalf("changed protected loss %s after %d, scores %v", c.ID, i+1, correct)
				}
				t.Logf("stop at %s: the edit and calibrated prompt both lost a protected base answer", c.ID)
				return
			}
			if correct[6]+len(held)-i-1 <= slices.Max(correct[:6]) {
				t.Fatalf("futility %s after %d", c.ID, i+1)
			}
		}
		t.Fatal("the protected base loss did not reproduce")
	})
}
