package parity

import (
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// Each prompt has two independent b13584 continuations. Raw greedy uses
// single-token decode. The verifier evaluates the proposed block at once,
// so a near tie can change the continuation. Never splice the two runs.
type glimmerCapture struct {
	Host, Hardware, Driver, CUDA string
	Recorder                     map[string]string
	Context, Batch, Vocab        int
	Layers                       []int
	Images                       []struct {
		Name, Embedding string
		MaxError        float64
	}
	Prompts []struct {
		Name, Inputs, Logits string
		Greedy               []int
		Rounds               []struct {
			Position, Anchor, Accepted int
			Proposed, Emitted          []int
		}
	}
}

func readGlimmerCapture(t *testing.T) glimmerCapture {
	t.Helper()
	host := readGlimmerHost(t)
	data := testcheck.Must(fixtureBytes(filepath.Join("testdata", "muse_glimmer.json"), "a81cbd2f7488a97f393bdf939b674012eb8556eb2b7485f5a9a796c62d034210"))(t)
	var x glimmerCapture
	testcheck.NoError(t, strictjson.DecodeBytes(data, &x))
	if x.Host != glimmerHostDigest || x.Hardware == "" || x.Driver == "" || !artifact.ValidHexDigest(x.CUDA) ||
		x.Context != 16384 || x.Batch != 512 || x.Vocab != 202048 || !slices.Equal(x.Layers, []int{2, 14, 26, 38, 50}) ||
		len(x.Images) != len(host.Images) || len(x.Prompts) != len(host.Prompts) {
		t.Fatal("capture and frozen host inputs disagree")
	}
	for _, file := range []string{"allrows.cpp", "draft.cpp", "capture.sh"} {
		if !artifact.ValidHexDigest(x.Recorder[file]) {
			t.Fatalf("missing recorder %s", file)
		}
	}
	for i, img := range x.Images {
		if img.Name != host.Images[i].Name || !artifact.ValidHexDigest(img.Embedding) || img.MaxError < 0 {
			t.Fatalf("invalid projector capture %s", img.Name)
		}
	}
	// b13584 reports both end_of_text and eot for this GGUF.
	end := func(id int) bool { return id == 200001 || id == 200008 }
	complete := func(ids []int) bool {
		n := len(ids)
		return n > 0 && n <= 128 && (n == 128 || end(ids[n-1])) && !slices.ContainsFunc(ids[:n-1], end)
	}
	for i, p := range x.Prompts {
		input := host.Prompts[i]
		if p.Name != input.Name || !artifact.ValidHexDigest(p.Inputs) || !artifact.ValidHexDigest(p.Logits) ||
			!complete(p.Greedy) || input.Tokens+128 > x.Context || len(p.Rounds) == 0 {
			t.Fatalf("incomplete capture %s", p.Name)
		}
		for _, id := range p.Greedy {
			if id < 0 || id >= x.Vocab {
				t.Fatalf("%s: invalid greedy token %d", p.Name, id)
			}
		}
		var output []int
		last := -1
		for j, r := range p.Rounds {
			if r.Position != input.Tokens-1+len(output) || (j != 0 && r.Anchor != last) ||
				len(r.Proposed) != min(15, 127-len(output)) || len(r.Emitted) == 0 || len(r.Emitted) > 128-len(output) {
				t.Fatalf("%s round %d: broken sequence", p.Name, j)
			}
			accepted := 0
			for accepted < min(len(r.Proposed), len(r.Emitted)) && r.Proposed[accepted] == r.Emitted[accepted] {
				accepted++
			}
			// An accepted end token can terminate the last block without a bonus token.
			if accepted != r.Accepted || len(r.Emitted) != accepted+1 && !(j == len(p.Rounds)-1 && len(r.Emitted) == accepted && end(r.Emitted[accepted-1])) {
				t.Fatalf("%s round %d: %d accepted, recorded %d", p.Name, j, accepted, r.Accepted)
			}
			for _, seq := range [][]int{r.Proposed, r.Emitted} {
				for _, id := range seq {
					if id < 0 || id >= x.Vocab {
						t.Fatalf("%s: invalid draft or verifier token %d", p.Name, id)
					}
				}
			}
			output = append(output, r.Emitted...)
			last = r.Emitted[len(r.Emitted)-1]
		}
		if !complete(output) {
			t.Fatalf("%s: incomplete draft verification", p.Name)
		}
	}
	return x
}
