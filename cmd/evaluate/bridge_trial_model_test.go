//go:build modeltest

package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/evaluation/researchtest"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/modelintake"
	"overgo/internal/overgodbtest"
	"overgo/internal/safetensors"
	"overgo/internal/tensorstats"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// Pinned LatentPort ReferenceTranslator, seed 117. Unequal source and
// target clocks in both directions exercise interpolation, ragged pools,
// clipping at both edges and both mode-specific correction banks.
func (b *bridgeTrial) reference(root string) {
	t := b.t
	for mode, pin := range []struct{ mode, slots, in, out string }{
		{"thinking_on", "cb6f4574cb6cc241b151db0c1c6b2dbf393630c3c2b7ba6d4bdbbc7dce4aba05", "f23b23b65ca695f63cc535858c4df46d634c8836685e98124ffda2dc65fb0bbe", "940b8e7c1dac5aced6d51d07f7a4f98a0d2bceb5ed6fc44a8c88adc564c782ad"},
		{"thinking_off", "c24ddd4bf217cca8bc1dfd4697d00eff7a9b8450c161fd60e598eeaa13f9ccf1", "89870912a325a9f60e153b342c87055f3559d3272ef0ee0d40ac724170e75012", "e82e2fe58bf38e702fa9392bb6b3ab898fed9c5d9f2f91f410b09b6cf31400b6"},
	} {
		dir := filepath.Join(root, "golden-"+pin.mode)
		read := func(name, sha string) bridgeState {
			f := testcheck.Must(safetensors.OpenFile(filepath.Join(dir, name+".safetensors")))(t)
			defer func() { testcheck.NoError(t, f.Close()) }()
			id := testcheck.Must(artifact.ParseID("file:sha256:" + sha))(t)
			if !testcheck.Must((*safetensors.FileCheck)(nil).Matches(f, id.Digest()))(t) {
				t.Fatal("changed bridge reference", name)
			}
			return testcheck.Must(f.MaterializeF32(safetensors.F32Selection{}))(t).Values
		}
		raw := testcheck.Must(os.ReadFile(filepath.Join(dir, "slots.json")))(t)
		if artifact.SHA256Hex(raw) != pin.slots {
			t.Fatal("changed bridge alignment")
		}
		var slots struct {
			N       int `json:"source_length"`
			Centers []float32
		}
		testcheck.NoError(t, json.Unmarshal(raw, &slots))
		want := read("out", pin.out)
		got := b.translate(read("in", pin.in), slots.N, slots.Centers, mode)
		if len(got) != len(want) || !slices.Equal(want["H"], got["H"]) {
			t.Fatal("bridge field inventory or terminal residual changed")
		}
		var worst float64
		for name, v := range want {
			row := got[name]
			if len(row) != len(v) || !checked.AllFinite32(row) {
				t.Fatalf("invalid %s", name)
			}
			var err, norm float64
			for i, x := range row {
				d := float64(x) - float64(v[i])
				err += d * d
				norm += float64(v[i]) * float64(v[i])
			}
			// Per field, less than one eighth of BF16 unit spacing near
			// one. Recurrence keeps F32 through its matrix products.
			bound := 1.0 / 1024
			if name[0] == 'R' {
				bound = 1e-5
			}
			if err > bound*bound*norm {
				t.Fatalf("%s %s relative error %g", pin.mode, name, math.Sqrt(err/norm))
			}
			worst = max(worst, math.Sqrt(err/norm))
		}
		t.Logf("%s %d fields, worst relative L2 %g", pin.mode, len(want), worst)
	}
}

var recordBridgeQuestions = flag.String("record-bridge-questions", "", "capture the follow-up questions to a new file")
var recordBridge = flag.String("record-bridge", "", "capture all paired state handoffs and timings to a new file")

func TestBridgedStateAgainstOwnPrefill(t *testing.T) {
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	root := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "lpbridge")
	private, _ := overgodbtest.DataRoot(t)
	path := func(name string) string { return filepath.Join(root, "models", name+".gguf") }
	open := func(file string) *inference.Runner {
		r := testcheck.Must(modelcli.OpenRunner(ctx, private.Store, file, inference.OpenOptions{}))(t)
		t.Cleanup(func() { testcheck.NoError(t, r.Close()) })
		// A hybrid runner's default int8 attention cells are not portable.
		// Both arms retain native quantized weights and use F32 cache storage.
		p := testcheck.Must(r.Projections())(t)
		p.Cache = inference.F32Cache
		testcheck.NoError(t, r.ServeProjections(ctx, p))
		return r
	}
	source := open(path("Qwen3.5-4B-Q4_K_M"))
	file := path("Qwen3.8-27B-UD-Q4_K_M")
	target := open(file)
	b := bridgeTrial{t: t, w: testcheck.Must(modelintake.OpenStateBridge(ctx, file, source.ModelID(), target.ModelID()))(t)}
	b.load()
	b.reference(root)
	t.Logf("source=%s target=%s device=%s", source.ModelID(), target.ModelID(), testcheck.Must(target.DeviceUUID(ctx))(t))
	// Restrict the experiment to identical token streams. numeric_alignment
	// in codec.py maps every identical byte span to its own position.
	shared := func(text string) []tokenizer.TokenID {
		ids := testcheck.Must(source.TokenizeText(text, true, true))(t)
		other := testcheck.Must(target.TokenizeText(text, true, true))(t)
		if !slices.Equal(ids, other) {
			t.Fatal("histories have different native tokens")
		}
		return ids
	}
	// Bypass the translator on both bases first. Check every cache value
	// through both layouts, then exercise the restored state beyond token one.
	probe := shared(strings.Repeat("The chair asked the team to meet in the main hall. ", 16))[:128]
	for _, r := range []*inference.Runner{source, target} {
		checkBridgeResume(t, r, probe, nil, 6)
	}
	// Use different teams for every history, including the controls. Test
	// whether the handoff preserves the target's next eight choices, not
	// whether a transcription or the target's continuation is correct.
	sets, _ := researchtest.LinkedMeetings(t, roots)
	var histories [][]tokenizer.TokenID
	teams := map[string]bool{}
	var names []string
	const pairs = 8
	for _, s := range sets {
		team := strings.TrimRight(s.Group, "abcd")
		if teams[team] {
			continue
		}
		var text strings.Builder
		for _, doc := range s.Documents {
			fmt.Fprintln(&text, pageText(doc))
		}
		ids := shared(text.String())
		if len(ids) < 2048 {
			continue
		}
		histories = append(histories, ids[:2048])
		names = append(names, s.Group)
		teams[team] = true
		if len(histories) == 2*pairs {
			break
		}
	}
	if len(histories) != 2*pairs {
		t.Fatal("not enough disjoint histories", names)
	}
	prompt := shared(strings.Repeat("The workshop will begin after lunch in the large room next to the library. Bring the annotated agenda and a notebook. ", 900))[:16384]
	panel := bridgePanel{bridgeTrial: &b, source: source, target: target, names: names, histories: histories}
	panel.open(root, "handoff", *recordBridge, "2b46c683d8d5190c2968f5b11876766ea077149111afe02a59260d58402e93f4", prompt)
	tail := panel.compare(nil)
	panel.firstOutput(prompt, tail)

	// LatentPort session.py prepare() accepts a raw stream followed by a
	// target-native user turn. Ask for the real transcript identifier,
	// which neither the question nor the answer prefix supplies. This
	// diagnostic cannot change the direct continuation verdict above.
	const question = "What is the meeting ID? Reply with the meeting ID only."
	rendered := testcheck.Must(target.FormatChatWithOptions([]modelapi.ChatMessage{{Role: "user", Content: question}}, modelapi.ChatFormatOptions{AddGenerationPrompt: true, TemplateKwargs: map[string]any{"reasoning_effort": "medium", "preserve_thinking": false}}))(t)
	turn := testcheck.Must(target.TokenizeText(rendered, false, true))(t)
	if len(turn) == 0 {
		t.Fatal("missing question")
	}
	newline := shared("\n")
	for i, ids := range histories {
		label := shared("Meeting ID: " + names[i] + "\n")
		histories[i] = slices.Concat(label, ids[:len(ids)-len(label)-len(newline)], newline)
	}
	// Before judging recall, check that appending the same question
	// to an untranslated cache preserves the native answer.
	checkBridgeResume(t, target, histories[0], turn, 8)
	panel.open(root, "questions", *recordBridgeQuestions, "15789ab67f4acafc14173848154571d86b882b9c42c14259c24c975d786b692f", turn)
	panel.compare(turn)
	if panel.dec != nil && panel.dec.Decode(new(struct{})) != io.EOF {
		t.Fatal("extra question records")
	}
}

func bridgeGenerate(t *testing.T, r *inference.Runner, ids []tokenizer.TokenID, count int) []tokenizer.TokenID {
	out, _, err := r.Generate(t.Context(), "", modelapi.GenerateOptions{PromptTokenIDs: ids, MaxNewTokens: count, DeviceGreedy: true, PlainDecode: true})
	testcheck.NoError(t, err)
	if len(out) <= len(ids) || !slices.Equal(ids, out[:len(ids)]) {
		t.Fatal("missing native continuation")
	}
	return out[len(ids):]
}

func checkBridgeResume(t *testing.T, r *inference.Runner, probe, turn []tokenizer.TokenID, count int) {
	ctx := t.Context()
	snapshot := testcheck.Must(r.CaptureBridgeState(ctx, probe))(t)
	state := bridgeState{"H": snapshot.Hidden.Data}
	bridgeLayout(t, r, len(probe), state, &snapshot)
	keys, values := bridgeLayout(t, r, len(probe), state, nil)
	for i, layer := range snapshot.Cache.Layers {
		if !slices.Equal(keys[i], layer.Key.Data) || !slices.Equal(values[i], layer.Value.Data) {
			t.Fatalf("bridge changed native cache layer %d", i)
		}
	}
	got := testcheck.Must(r.ResumeBridgeState(ctx, uint32(len(probe)), keys, values, state["H"], turn, count))(t)
	if want := bridgeGenerate(t, r, slices.Concat(probe, turn), count); (len(turn) == 0 && len(got) != count) || !slices.Equal(got, want) {
		t.Fatalf("%s native resume %v vs uninterrupted %v", r.ModelID(), got, want)
	}
}

type bridgePanel struct {
	*bridgeTrial
	source, target *inference.Runner
	names          []string
	histories      [][]tokenizer.TokenID
	enc            *json.Encoder
	dec            *json.Decoder
}

func (p *bridgePanel) read(ids []tokenizer.TokenID, count int) []tokenizer.TokenID {
	return bridgeGenerate(p.t, p.target, ids, count)
}

func (p *bridgePanel) transfer(ids, turn []tokenizer.TokenID, count int) []tokenizer.TokenID {
	t, ctx, source, target := p.t, p.t.Context(), p.source, p.target
	snapshot := testcheck.Must(source.CaptureBridgeState(ctx, ids))(t)
	state := bridgeState{"H": snapshot.Hidden.Data}
	bridgeLayout(t, source, len(ids), state, &snapshot)
	centers := make([]float32, len(ids))
	for i := range centers {
		centers[i] = float32(i)
	}
	translated := p.translate(state, len(ids), centers, 1)
	keys, values := bridgeLayout(t, target, len(ids), translated, nil)
	return testcheck.Must(target.ResumeBridgeState(ctx, uint32(len(ids)), keys, values, translated["H"], turn, count))(t)
}

// Routine checks run the reference, both round trips and one complete
// pair. Reuse the full panel and five interleaved timings from the
// same models and inputs without timing under a shared test load.
func (p *bridgePanel) open(root, name, file, digest string, prompt []tokenizer.TokenID) {
	t, ctx, source, target := p.t, p.t.Context(), p.source, p.target
	names, histories := p.names, p.histories
	var enc *json.Encoder
	var dec *json.Decoder
	if file != "" {
		f := testcheck.Must(os.OpenFile(file, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600))(t)
		t.Cleanup(func() { testcheck.NoError(t, f.Close()) })
		enc = json.NewEncoder(f)
	} else {
		raw := testcheck.Must(os.ReadFile(filepath.Join(root, name+".jsonl")))(t)
		if artifact.SHA256Hex(raw) != digest {
			t.Fatal("changed bridge comparison")
		}
		dec = json.NewDecoder(bytes.NewReader(raw))
		dec.DisallowUnknownFields()
	}
	type header struct {
		Groups                            []string
		Histories, Prompt, Source, Target artifact.ID
		Device                            string
	}
	h := header{names, testcheck.Must(artifact.JSONID(artifact.KindEvidence, histories))(t), testcheck.Must(artifact.JSONID(artifact.KindEvidence, prompt))(t), source.ModelID(), target.ModelID(), testcheck.Must(target.DeviceUUID(ctx))(t)}
	if enc != nil {
		testcheck.NoError(t, enc.Encode(h))
	} else {
		var saved header
		testcheck.NoError(t, dec.Decode(&saved))
		if !slices.Equal(saved.Groups, h.Groups) || saved.Histories != h.Histories || saved.Prompt != h.Prompt || saved.Source != h.Source || saved.Target != h.Target || saved.Device == "" {
			t.Fatal("wrong bridge inputs")
		}
		t.Logf("timings recorded on %s", saved.Device)
	}
	p.enc, p.dec = enc, dec
}

func (p *bridgePanel) compare(turn []tokenizer.TokenID) float64 {
	t, enc, dec := p.t, p.enc, p.dec
	names, histories := p.names, p.histories
	pairs := len(histories) / 2
	var correct [3]int
	var wins, losses, ties, matches, controls uint64
	for i, ids := range histories[:pairs] {
		type pair struct {
			Group, Control         string
			Native, Matched, Other []tokenizer.TokenID
		}
		var row pair
		if enc != nil || i == 0 {
			row = pair{names[i], names[i+pairs], p.read(slices.Concat(ids, turn), 8), p.transfer(ids, turn, 8), p.transfer(histories[i+pairs], turn, 8)}
		}
		if enc != nil {
			testcheck.NoError(t, enc.Encode(row))
		} else {
			var saved pair
			testcheck.NoError(t, dec.Decode(&saved))
			if i == 0 && (!slices.Equal(row.Native, saved.Native) || !slices.Equal(row.Matched, saved.Matched) || !slices.Equal(row.Other, saved.Other)) {
				t.Fatal("recorded handoff did not reproduce", row, saved)
			}
			row = saved
		}
		if row.Group != names[i] || row.Control != names[i+pairs] {
			t.Fatal("wrong bridge pair", i)
		}
		for arm, answer := range [][]tokenizer.TokenID{row.Native, row.Matched, row.Other} {
			if len(answer) == 0 || len(answer) > 8 {
				t.Fatal("invalid bridge answer", i)
			}
			if len(turn) > 0 && strings.TrimSpace(testcheck.Must(p.target.Detokenize(answer, modelapi.RenderText))(t)) == names[i] {
				correct[arm]++
			}
		}
		t.Logf("pair %d %+v", i, row)
		match, control := slices.Equal(row.Native, row.Matched), slices.Equal(row.Native, row.Other)
		if match {
			matches++
		}
		if control {
			controls++
		}
		switch {
		case match == control:
			ties++
		case match:
			wins++
		default:
			losses++
		}
	}
	if len(turn) > 0 {
		t.Logf("meeting ID correct of %d native %d matched %d other %d", pairs, correct[0], correct[1], correct[2])
	}
	test := tensorstats.ExactPairedBinary(wins, losses, ties)
	t.Logf("agreement matched=%d/%d control=%d/%d exact=%+v", matches, pairs, controls, pairs, test)
	return test.Tail
}

// A fixed 16K read isolates latency from the shorter meeting quality
// comparison. Both use already loaded weights and a fresh prompt cache.
func (p *bridgePanel) firstOutput(prompt []tokenizer.TokenID, tail float64) {
	t, enc, dec := p.t, p.enc, p.dec
	handoff := func(ids []tokenizer.TokenID, count int) []tokenizer.TokenID { return p.transfer(ids, nil, count) }
	faster := 0
	var seconds [2][]float64
	for round := range 5 {
		var took [2]time.Duration
		for _, arm := range []int{round % 2, 1 - round%2} {
			var row struct {
				Round, Arm int
				Token      []tokenizer.TokenID
				Wall       time.Duration
			}
			if enc != nil {
				row.Round, row.Arm = round, arm
				start := time.Now()
				row.Token = []func([]tokenizer.TokenID, int) []tokenizer.TokenID{p.read, handoff}[arm](prompt, 1)
				row.Wall = time.Since(start)
				testcheck.NoError(t, enc.Encode(row))
			} else {
				testcheck.NoError(t, dec.Decode(&row))
			}
			if row.Round != round || row.Arm != arm || len(row.Token) != 1 || row.Wall <= 0 {
				t.Fatal("wrong first output reading", row)
			}
			t.Logf("first output %+v", row)
			took[arm] = row.Wall
			seconds[arm] = append(seconds[arm], row.Wall.Seconds())
		}
		if took[1] < took[0] {
			faster++
		}
	}
	if dec != nil && dec.Decode(new(struct{})) != io.EOF {
		t.Fatal("extra handoff records")
	}
	t.Logf("median first output native %.3fs bridge %.3fs", tensorstats.Median(seconds[0]), tensorstats.Median(seconds[1]))
	alpha := evaluation.SignPower(len(p.histories) / 2).Alpha
	t.Logf("first output faster %d/5, agreement p=%g, qualified=%t", faster, tail, faster == 5 && tail <= alpha)

}
