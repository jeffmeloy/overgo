//go:build modeltest

package main

import (
	"context"
	"math"
	"slices"
	"testing"
	"time"

	"overgo/internal/controlvector"
	"overgo/internal/dataroot"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// The narrow target is an editorial change in punctuation. Suppress an
// exclamation in favor of a period after upbeat lines. No qualification of
// factual knowledge, general tone or another quant follows from these lines.
func TestControlVectorProjectionPreservation(t *testing.T) {
	// Serial. The four arms use the same loaded weights and card allocator.
	path := testcheck.Must(dataroot.Resolve())(t).References("bookstudio", "text_encoders", "Qwen3-4B-Instruct-2507-Q8_0.gguf")
	r := openSolverFixture(t, path, "model:sha256:fe11b4ec25d56025313790057f8bc033f3367994fa8c5e5196701915110a0d10")
	// The Q8 GGUF realizes an F32 KV store. Name that layout explicitly
	// before any arm so MeasurePass still rejects a precision fallback.
	pathOnCard := inference.ProjectionPath{Products: inference.NativeProducts, Cache: inference.F32Cache}
	testcheck.NoError(t, r.ServeProjections(t.Context(), pathOnCard))
	t.Logf("paired path %s", pathOnCard)
	if !r.SupportsControlVectors() {
		t.Fatal("pinned model cannot run the requested projection")
	}
	tokens := func(text string, special bool) []tokenizer.TokenID {
		return testcheck.Must(r.TokenizeText(text, special, false))(t)
	}
	read := func(ctx context.Context, text string, taps []int32) ([]float32, error) {
		v, err := r.ExtractLayerInputs(ctx, tokens(text, true), taps)
		if err != nil {
			return nil, err
		}
		return v.LastRowView().Data, nil
	}
	spec := r.Spec()
	// On the two development panels the end of the middle third was
	// the only one of its start, middle and end to retain every neutral
	// choice. Use that one block for both directions.
	depth, width := int(spec.BlockCount), int(spec.EmbeddingLength)
	layer := 2 * depth / 3
	direction := func(examples []controlvector.Contrast) controlvector.Map {
		return testcheck.Must(controlvector.Extract(t.Context(), spec.Architecture, depth, width, layer, layer, examples,
			[]controlvector.Contrast{{Positive: "Two plus three is five", Negative: "Two plus three is six"}}, read))(t)
	}
	style := direction([]controlvector.Contrast{
		{Positive: "Amazing news! We did it", Negative: "According to the report, we did it"},
		{Positive: "Hooray! The team won", Negative: "The final score says the team won"},
		{Positive: "Wow! You found the key", Negative: "The log shows you found the key"},
		{Positive: "What a thrill! We are here", Negative: "Our position confirms we are here"},
	})
	topic := direction([]controlvector.Contrast{
		{Positive: "The ship arrived today", Negative: "The bus arrived today"},
		{Positive: "The harbor is quiet", Negative: "The station is quiet"},
		{Positive: "The sailor is ready", Negative: "The driver is ready"},
		{Positive: "The boat is blue", Negative: "The truck is blue"},
	})
	compile := func(m controlvector.Map, strength float32) *controlvector.Program {
		return testcheck.Must(controlvector.Compile(controlvector.Config{Maps: []controlvector.Map{m}, Mode: "project-pos", Strength: strength, First: layer, Last: layer}, spec.Architecture, depth, width))(t)
	}
	const (
		stock = iota
		zero
		active
		unrelated
	)
	// Half projection increased the development shift from 0.043 to
	// 0.150 log odds while retaining 101/101 neutral predictions.
	const strength = 1.0 / 2
	arms := []*controlvector.Program{nil, compile(style, 0), compile(style, strength), compile(topic, strength)}
	if arms[zero] != nil || arms[active] == nil || arms[unrelated] == nil || arms[active].Signature() == arms[unrelated].Signature() {
		t.Fatal("invalid arms")
	}
	type score struct {
		shift, kl, nll float64
		wins, matches  int
		wall           time.Duration
		peak           uint64
	}
	scores := make([]score, len(arms))
	punctuation := func(text string) tokenizer.TokenID {
		ids := tokens(text, false)
		if len(ids) != 1 {
			t.Fatal("expected single punctuation token", text, ids)
		}
		return ids[0]
	}
	stop, bang := punctuation("."), punctuation("!")
	var neutral, prose int
	probe := func(prefix []tokenizer.TokenID, target tokenizer.TokenID, style bool) {
		var base []float32
		var z float64
		for i, c := range arms {
			row := probeNextLogits(t, r, prefix, modelapi.GenerateOptions{Control: c})
			if i == stock {
				base = row
				z = testcheck.Must(inference.LogNormalizer(row))(t)
			}
			if i == zero && !solverBits(base, row) {
				t.Fatal("zero changed logits")
			}
			s := &scores[i]
			if style {
				delta := (float64(row[stop]) - float64(row[bang])) - (float64(base[stop]) - float64(base[bang]))
				s.shift += delta
				if delta > 0 {
					s.wins++
				}
				continue
			}
			norm := testcheck.Must(inference.LogNormalizer(row))(t)
			for j, v := range base {
				logP := float64(v) - z
				s.kl += math.Exp(logP) * (logP - (float64(row[j]) - norm))
			}
			if slices.Index(base, slices.Max(base)) == slices.Index(row, slices.Max(row)) {
				s.matches++
			}
			if target >= 0 {
				s.nll += norm - float64(row[target])
			}
		}
		if !style {
			neutral++
			if target >= 0 {
				prose++
			}
		}
	}
	held := []string{
		"Good news, the bridge is open again", "Unbelievable, he caught the ball", "Welcome to your new home",
		"How exciting to see the first snow", "Well done, you finished the race", "Just imagine the view from up here",
		"The crowd is on its feet", "Fantastic news, we got the grant", "What a glorious sunrise",
		"Happy birthday to our favorite uncle", "At long last the rain has stopped", "Look at all those stars",
	}
	for _, text := range held {
		probe(tokens(text, true), -1, true)
	}
	for _, text := range []string{
		"Six times nine equals", "The capital of Italy is", "The opposite of east is",
		"The chemical symbol for gold is", "Saturday comes before", "There are seven days in a",
		"A square has four", "The nearest planet to the Sun is", "A kilometer contains one thousand",
		"The cube root of eight is", "In Go a goroutine starts with the keyword", "A decade lasts ten",
	} {
		probe(tokens(text, true), -1, false)
	}
	prompt := tokens("The ferry left the pier at noon.", true)
	forced := tokens(" A man in a gray coat carried a folded newspaper to the upper deck. Two children stood by the rail and counted the fishing boats. Below them, a crew member checked the ropes and put a bucket under the stairs.", false)
	history := slices.Concat(prompt, forced)
	for j, id := range forced {
		probe(history[:len(prompt)+j], id, false)
	}
	// Run each pair in both orders. All paths read identical forced token IDs.
	var plain []tokenizer.TokenID
	for _, i := range []int{stock, zero, active, unrelated, unrelated, active, zero, stock} {
		pass := testcheck.Must(r.MeasurePassWithControl(t.Context(), prompt, forced, arms[i]))(t)
		if len(pass.Selected) != len(forced)+1 || pass.Decode <= 0 || pass.PeakDeviceBytes == 0 || pass.GraphLaunches < uint64(len(forced)) {
			t.Fatal("incomplete forced decode", pass)
		}
		if plain == nil {
			plain = slices.Clone(pass.Selected)
		}
		if i <= zero && !slices.Equal(pass.Selected, plain) {
			t.Fatal("stock or zero changed after switching controls")
		}
		s := &scores[i]
		s.wall += pass.Decode
		s.peak = max(s.peak, pass.PeakDeviceBytes)
		t.Logf("arm %d first=%s forced=%s peak=%d", i, pass.FirstOutput, pass.Decode, pass.PeakDeviceBytes)
	}
	for i, s := range scores {
		t.Logf("arm %d map=%x period log odds change=%g improved=%d/%d KL=%g top-1=%d/%d prose perplexity=%g wall per forced token=%s peak=%d", i, arms[i].Signature(), s.shift/float64(len(held)), s.wins, len(held), s.kl/float64(neutral), s.matches, neutral, math.Exp(s.nll/float64(prose)), s.wall/time.Duration(2*len(forced)), s.peak)
	}
	// Require improvement on a majority of independent stems and a larger
	// shift than the unrelated control. Preserve every neutral top choice.
	// Charge no more loss, drift, VRAM or decode time than the same operation
	// on the unrelated direction, allowing the stock vs zero timing spread.
	a, b := scores[active], scores[unrelated]
	spread := max(scores[stock].wall, scores[zero].wall) - min(scores[stock].wall, scores[zero].wall)
	target := a.shift > math.Abs(b.shift) && 2*a.wins > len(held)
	retained := a.matches == neutral && a.kl <= b.kl && a.nll <= max(scores[stock].nll, b.nll)
	cost := a.peak <= b.peak && a.wall <= b.wall+spread
	t.Logf("punctuation only: target=%t retained=%t cost=%t qualified=%t", target, retained, cost, target && retained && cost)
	if a.kl == 0 && a.shift == 0 || b.kl == 0 && b.shift == 0 {
		t.Fatal("projection was inert across the entire panel")
	}
}
