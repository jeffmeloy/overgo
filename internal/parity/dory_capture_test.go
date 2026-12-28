package parity

import (
	"maps"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// Each digest names a contiguous little-endian f32 blob. States and the
// normalized input and projected output of build_gdp(0) include every prompt
// row, concatenated in prefill order. Conditioning is constant across chunks.
type loopCapture struct {
	Model    string            `json:"model_sha256"`
	Revision string            `json:"revision"`
	Build    map[string]string `json:"build"`
	Observer string            `json:"observer_sha256"`
	Recorder map[string]string `json:"recorder"`
	CPU      string            `json:"cpu"`
	Threads  int               `json:"threads"`
	Context  int               `json:"context"`
	Chunk    int               `json:"chunk"`
	Date     string            `json:"template_date"`
	Draft    int               `json:"draft_loops"`
	Tokens   int               `json:"max_tokens"`
	Prompts  []struct {
		Name   string    `json:"name"`
		Prompt string    `json:"prompt"`
		IDs    []uint32  `json:"token_ids"`
		Runs   []loopRun `json:"runs"`
	} `json:"prompts"`
}

type loopRun struct {
	Loops        int      `json:"loops"`
	Cache        string   `json:"cache"`
	Debug        string   `json:"debug_record,omitempty"`
	Input        string   `json:"gdp_input"`
	Output       string   `json:"gdp_output"`
	Block        string   `json:"input_block"`
	Conditioning []string `json:"conditioning"`
	State        []string `json:"state"`
	Greedy       []int    `json:"greedy"`
	Logits       string   `json:"greedy_logits"`
	Spec         *struct {
		Draft    []int `json:"draft"`
		Emitted  []int `json:"emitted"`
		Accepted int   `json:"accepted"`
	} `json:"speculation,omitempty"`
	// Path names the count that generated the continuation with per-loop KV.
	Forced []struct {
		Path   int    `json:"path_loops"`
		SHA    string `json:"sha256"`
		Argmax []int  `json:"argmax"`
	} `json:"forced"`
}

type loopDimensions struct {
	Conv   int `json:"linear_conv_kernel_dim"`
	Hidden int `json:"hidden_size"`
	Width  int `json:"loop_conditioning_hidden_size"`
	Vocab  int `json:"vocab_size"`
}

func (x loopCapture) pinnedCounts(t *testing.T) []int {
	t.Helper()
	var pins []struct {
		Reference struct {
			Loop struct {
				Counts []int
				Loader struct {
					Revision string
					Build    map[string]string
				}
			}
		}
		Releases []struct {
			Name   string
			Shards []struct{ SHA256 string }
		}
	}
	testcheck.NoError(t, jsonfile.Decode("../model/pinned_recipes.json", &pins))
	for _, family := range pins {
		for _, release := range family.Releases {
			if release.Name != "dory2" {
				continue
			}
			loop := family.Reference.Loop
			if len(release.Shards) != 1 || release.Shards[0].SHA256 != x.Model ||
				loop.Loader.Revision != x.Revision || !maps.Equal(loop.Loader.Build, x.Build) {
				t.Fatal("capture differs from pinned weights or loader")
			}
			return loop.Counts
		}
	}
	t.Fatal("no dory2 pin")
	return nil
}

// Check coverage and the independent traces even in the ordinary gate,
// where the data root is unavailable.
func readDoryCapture(t *testing.T) (loopCapture, loopDimensions) {
	t.Helper()
	var x loopCapture
	data := testcheck.Must(fixtureBytes("testdata/dory2.json", "5f231ce4535cff1936aa035caeafbd47b851e40a87eede138945621659aefdc9"))(t)
	testcheck.NoError(t, strictjson.DecodeBytes(data, &x))
	counts := x.pinnedCounts(t)
	var dims loopDimensions
	testcheck.NoError(t, jsonfile.Decode("../model/pinned/dory2/config.json", &dims))
	if len(counts) < 2 || x.Draft != counts[0] || x.Chunk <= 0 || x.Tokens < 2 || len(x.Prompts) != 3 ||
		!artifact.ValidHexDigest(x.Observer) || len(x.Recorder) == 0 || x.Threads <= 0 || x.CPU == "" {
		t.Fatal("incomplete CPU capture")
	}
	for name, digest := range x.Recorder {
		if !artifact.ValidHexDigest(digest) || !filepath.IsLocal(name) {
			t.Fatalf("invalid recorder pin %s", name)
		}
	}
	modes := []string{"per_loop", "last_loop"}
	for i, p := range x.Prompts {
		n := len(p.IDs)
		if p.Name != []string{"short", "multi_chunk", "second_turn"}[i] || p.Prompt == "" || n == 0 || n+x.Tokens > x.Context ||
			i == 0 && n >= dims.Conv || i == 1 && n <= x.Chunk || i == 2 && strings.Count(p.Prompt, "<|im_start|>user\n") != 2 {
			t.Fatalf("invalid %s prompt (%d tokens)", p.Name, n)
		}
		if len(p.Runs) != len(modes)*len(counts) {
			t.Fatalf("%s: %d runs", p.Name, len(p.Runs))
		}
		for m, mode := range modes {
			runs := p.Runs[m*len(counts):][:len(counts)]
			for j, r := range runs {
				if r.Loops != counts[j] || r.Cache != mode || len(r.Conditioning) != r.Loops || len(r.State) != r.Loops ||
					len(r.Greedy) != x.Tokens || len(r.Forced) != len(counts) {
					t.Fatalf("%s: incomplete %s run at %d loops", p.Name, mode, counts[j])
				}
				if !slices.Equal(r.Conditioning, x.Prompts[0].Runs[j].Conditioning) ||
					r.Input != p.Runs[0].Input || r.Output != p.Runs[0].Output || r.Block != p.Runs[0].Block {
					t.Fatalf("%s: conditioning or input stages changed at %d loops", p.Name, r.Loops)
				}
				for _, digest := range slices.Concat([]string{r.Input, r.Output, r.Block}, r.State, r.Conditioning) {
					if !artifact.ValidHexDigest(digest) {
						t.Fatalf("%s: missing tensor at %d loops", p.Name, r.Loops)
					}
				}
				// The same continuations were observed in both modes. Replay used
				// per_loop token IDs at each count, including the divergent short paths.
				for k, f := range r.Forced {
					if f.Path != counts[k] || len(f.Argmax) != x.Tokens || !artifact.ValidHexDigest(f.SHA) {
						t.Fatalf("%s: missing replay at %d loops on path %d", p.Name, r.Loops, counts[k])
					}
				}
				if r.Forced[j].SHA != r.Logits || !slices.Equal(r.Forced[j].Argmax, r.Greedy) || !slices.Equal(r.Greedy, p.Runs[j].Greedy) {
					t.Fatalf("%s: %s greedy and replay differ at %d loops", p.Name, mode, r.Loops)
				}
				// llama-debug uses parse_special=false. Only plain text goes through
				// its CLI. The second turn uses the build's common_chat_templates_apply.
				if (p.Name != "second_turn") != artifact.ValidHexDigest(r.Debug) {
					t.Fatalf("%s: unexpected CLI record coverage", p.Name)
				}
				if (r.Spec != nil) != (r.Loops > x.Draft) {
					t.Fatalf("%s: speculation needs a lower count", p.Name)
				}
				if s := r.Spec; s != nil {
					// The one-loop draft saw each verified prefix, including replacements.
					if !slices.Equal(s.Draft, runs[0].Forced[j].Argmax) || !slices.Equal(s.Emitted, r.Greedy) {
						t.Fatalf("%s: speculative trace disagrees with replay at %d loops", p.Name, r.Loops)
					}
					accepted := 0
					for a, id := range s.Draft {
						if id == s.Emitted[a] {
							accepted++
						}
					}
					if s.Accepted != accepted {
						t.Fatalf("%s: accepted %d, trace gives %d", p.Name, s.Accepted, accepted)
					}
				}
			}
		}
	}
	return x, dims
}
