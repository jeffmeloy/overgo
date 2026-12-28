//go:build modeltest

package inference

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/parity"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// The independent b13584 recorder ran the same token histories on host
// and card. Each stage uses twice its observed backend distance. A second
// card execution must reproduce the original blob byte for byte.
type glimmerCalibration struct {
	Host, Card, Repeat string
	Distances          []float64
}

type glimmerTrace struct {
	Name, Inputs, Logits string
	Greedy               []tokenizer.TokenID
}

func TestMuseGlimmerMatchesItsReference(t *testing.T) {
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	pin := testcheck.Must(model.OpenPinnedRecipe("muse-glimmer", roots.ResolveModelPath("Muse-Glimmer-1.5-30B-GGUF")))(t)
	if pin.HeaderOnly() || !pin.Spec().Profile().Runtime.MMQ {
		t.Fatal("the pinned release lacks its served quantized profile")
	}
	testcheck.NoError(t, pin.VerifyDigests(ctx))
	var host struct {
		Date    string
		Prompts []struct{ Name, Rendered, IDs string }
	}
	var card struct {
		Host         string
		Layers       []int32
		Batch, Vocab int
		Prompts      []glimmerTrace
	}
	read := func(name, sha string) []byte {
		data := testcheck.Must(os.ReadFile(name))(t)
		if artifact.SHA256Hex(data) != sha {
			t.Fatalf("%s digest differs", name)
		}
		return data
	}
	testcheck.NoError(t, json.Unmarshal(read("../parity/testdata/muse_glimmer.json", "a81cbd2f7488a97f393bdf939b674012eb8556eb2b7485f5a9a796c62d034210"), &card))
	testcheck.NoError(t, json.Unmarshal(read("../parity/testdata/muse_glimmer_host.json", card.Host), &host))
	var calibration map[string][]glimmerCalibration
	testcheck.NoError(t, json.Unmarshal(read("testdata/glimmer_calibration.json", "f86eb52a7c8b967a6c953f4777ba18f8e9d15005c19c3e79cc6f2dd89d6b7d78"), &calibration))
	sources := roots.References("muse-glimmer", "b13584-forced")
	read(filepath.Join(sources, "forced.cpp"), "b6f771a510d13a6f115d0d23b3f14f4436628de70f49daa69a0dbb5dad655bcb")
	read(filepath.Join(sources, "calibrate.go"), "9b39033cc9006a19582fe115edb48b75431d09e862c7b6c8d5e3978c875bcd99")
	start := time.Now()
	r := testcheck.Must(openNativeFixtureRunner(t, pin.Paths()[0], OpenOptions{}))(t)
	defer func() { testcheck.NoError(t, r.Close()) }()
	h := heldForTest(r)
	testcheck.NoError(t, r.ServeProjections(ctx, h.realizedProjections()))
	cold := time.Since(start)
	restore := testcheck.Must(r.ReleaseDevice(ctx))(t)
	start = time.Now()
	testcheck.NoError(t, restore(ctx))
	t.Logf("cold runner open and placement %s, warm device reload %s (file cache uncontrolled)", cold, time.Since(start))
	r.promptChunkTokens = card.Batch
	if r.VocabularyLen() != card.Vocab || len(card.Prompts) != len(host.Prompts) {
		t.Fatal("inconsistent reference")
	}
	for i, p := range card.Prompts {
		t.Run(p.Name, func(t *testing.T) {
			ref := host.Prompts[i]
			bounds := calibration[p.Name]
			if ref.Name != p.Name || len(bounds) != 2 || len(bounds[0].Distances) != len(card.Layers) || len(bounds[1].Distances) != 1 || bounds[0].Card != p.Inputs || bounds[1].Card != p.Logits {
				t.Fatal("missing reference calibration")
			}
			for _, stage := range bounds {
				if stage.Repeat != stage.Card || !artifact.ValidHexDigest(stage.Host) {
					t.Fatal("invalid calibration")
				}
			}
			campaign := parity.NewCampaign(filepath.Join(t.TempDir(), "campaign.log"))
			messages, opts := glimmerPrompt(t, p.Name, host.Date)
			prompt := testcheck.Must(r.FormatChatWithOptions(messages, opts))(t)
			var ids []tokenizer.TokenID
			dir := roots.References("muse-glimmer", "b13584-host")
			campaign.Run("render", func() (parity.Verdict, float64, string, error) {
				if prompt != string(read(filepath.Join(dir, p.Name+".txt"), ref.Rendered)) {
					return parity.Failed, 0, "", fmt.Errorf("template differs")
				}
				return parity.Oracle, 0, "byte exact", nil
			})
			campaign.Run("tokens", func() (parity.Verdict, float64, string, error) {
				testcheck.NoError(t, json.Unmarshal(read(filepath.Join(dir, p.Name+".json"), ref.IDs), &ids))
				got := testcheck.Must(r.TokenizeText(prompt, true, true))(t)
				if !slices.Equal(got, ids) {
					return parity.Failed, 0, "", fmt.Errorf("prompt tokens differ")
				}
				return parity.Oracle, 0, fmt.Sprintf("%d exact", len(ids)), nil
			})
			if campaign.Failed() {
				t.Fatal("prompt differs")
			}
			forced := p.Greedy[:len(p.Greedy)-1]
			pass := testcheck.Must(r.MeasurePass(t.Context(), ids, forced))(t)
			if pass.PeakDeviceBytes == 0 || pass.Decode <= 0 || pass.FirstOutput <= 0 || len(pass.Selected) != len(p.Greedy) {
				t.Fatal("incomplete serving measurement")
			}
			t.Logf("peak %d bytes first output %s decode %.3f tokens/s", pass.PeakDeviceBytes, pass.FirstOutput, float64(len(forced))/pass.Decode.Seconds())
			device := roots.References("muse-glimmer", "b13584-cuda")
			load := func(sha string, shape ...int) []float32 {
				return testcheck.Must((parity.Tensor{Shape: shape, Sha256: sha}).Load(device, sha+".f32"))(t)
			}
			width := int(r.spec.EmbeddingLength)
			inputs := load(p.Inputs, len(ids)+len(forced), len(card.Layers), width)
			logits := load(p.Logits, len(p.Greedy), card.Vocab)
			var stages []parity.StageComparison
			for j, layer := range card.Layers {
				stages = append(stages, parity.StageComparison{Name: fmt.Sprintf("layer-%d", layer), Bound: parity.Bound{CardHost: &bounds[0].Distances[j]}})
			}
			scores := parity.StageComparison{Name: "logits", Bound: parity.Bound{CardHost: &bounds[1].Distances[0]}}
			var base *deviceKVCache
			defer func() {
				if base != nil {
					testcheck.NoError(t, base.Release())
				}
			}()
			consumed := 0
			var rows [][]float32
			capture := testcheck.Must(newLayerInputCapture(card.Layers, r.program.Model.LayerCount()))(t)
			plan := deviceOutputPlan{mode: deviceOutputLogits, tapRows: &rows, tapLayers: capture}
			step := func(chunk []tokenizer.TokenID) {
				next := testcheck.Must(h.forwardDeviceCachedBranchedBatchLocked(t.Context(), []deviceBatchAppend{{Tokens: chunk, Past: base, Reserve: uint32(len(ids) + len(p.Greedy))}}, plan))(t)
				if base != nil {
					testcheck.NoError(t, base.Release())
				}
				base = next[0]
				if len(rows) != len(stages) {
					t.Fatalf("got %d tap layers", len(rows))
				}
				for j, row := range rows {
					if len(row) != width*len(chunk) {
						t.Fatalf("wrong layer input width %d", len(row))
					}
					for k := range chunk {
						index := ((consumed+k)*len(rows) + j) * width
						want, got := inputs[index:index+width], row[k*width:][:width]
						prev := stages[j].Worst
						testcheck.NoError(t, stages[j].Add(want, got))
						if stages[j].Outside > 0 && stages[j].Worst > prev {
							for d, v := range want {
								if math.Abs(float64(v)-float64(got[d])) == stages[j].Worst {
									t.Logf("%s position %d (prompt %d) channel %d want %g got %g", stages[j].Name, consumed+k, len(ids), d, v, got[d])
									break
								}
							}
						}
					}
				}
				consumed += len(chunk)
			}
			for chunk := range slices.Chunk(ids, card.Batch) {
				step(chunk)
			}
			limit := testcheck.Must(scores.Bound.Limit())(t)
			matched, required := 0, 0
			for j, id := range p.Greedy {
				if j > 0 {
					step(forced[j-1 : j])
				}
				want := logits[j*card.Vocab:][:card.Vocab]
				testcheck.NoError(t, scores.Add(want, base.Logits))
				if slices.Index(want, slices.Max(want)) != int(id) {
					t.Fatal("wrong reference argmax")
				}
				same := slices.Index(base.Logits, slices.Max(base.Logits)) == int(id)
				if same {
					matched++
				}
				second := float32(-math.MaxFloat32)
				for k, v := range want {
					if k != int(id) {
						second = max(second, v)
					}
				}
				if float64(want[id])-float64(second) > 2*limit {
					required++
					if !same || pass.Selected[j] != id {
						t.Errorf("separated logit leader differs at %d", j)
					}
				}
			}
			t.Logf("argmax %d/%d exact, %d separated, %d within twice the bound", matched, len(p.Greedy), required, len(p.Greedy)-required)
			for _, s := range append(stages, scores) {
				if campaign.Failed() {
					t.Logf("diagnostic %s %s", s.Name, s)
					continue
				}
				campaign.Run(s.Name, func() (parity.Verdict, float64, string, error) {
					if s.Outside != 0 {
						return parity.Failed, s.Worst, "", fmt.Errorf("%s", s)
					}
					return parity.Oracle, s.Worst, s.String(), nil
				})
			}
			if campaign.Failed() {
				t.Fatal("served comparison failed")
			}
		})
	}
}

func glimmerPrompt(t *testing.T, name, date string) ([]modelapi.ChatMessage, modelapi.ChatFormatOptions) {
	effort := "low"
	var question string
	options := modelapi.ChatFormatOptions{AddGenerationPrompt: true, TemplateKwargs: map[string]any{"current_date": date}}
	switch name {
	case "plain":
		question = "Answer with only the name of the planet closest to the Sun."
	case "reasoning":
		question = "A train leaves at 09:18 and arrives 97 minutes later. Give the arrival time in HH:MM."
		effort = "medium"
	case "tool", "tool-result":
		question = "Use lookup_gate for flight AP42."
		effort = "high"
		tool, err := modelapi.FunctionTool("lookup_gate", "Read the gate for a flight number.", []byte(`{"type":"object","properties":{"flight":{"type":"string"}},"required":["flight"]}`))
		testcheck.NoError(t, err)
		options.Tools = []modelapi.ChatTool{tool}
	case "draft-prose":
		question = "Describe the first hour of a ferry crossing in one paragraph."
	case "draft-code":
		question = "Write a Go function that reverses a slice of integers in place."
	case "long":
		var q strings.Builder
		q.WriteString("Remember the copper key.\n")
		for i := range 1100 {
			fmt.Fprintf(&q, "On shelf %d the clerk recorded a blue notebook.\n", i)
		}
		question = q.String() + "Which key was mentioned at the start?"
	case "default":
		question = "Reply with the word ready."
		effort = ""
	}
	options.EnableThinking = effort != "low"
	if effort != "" {
		options.TemplateKwargs["reasoning_effort"] = effort
	}
	messages := []modelapi.ChatMessage{{Role: "user", Content: question}}
	if name == "tool-result" {
		messages = append(messages, modelapi.ChatMessage{Role: "assistant", ToolCalls: []modelapi.ChatToolCall{{ID: "gate1", Type: "function", Function: modelapi.ChatToolFunction{Name: "lookup_gate", Arguments: `{"flight":"AP42"}`}}}}, modelapi.ChatMessage{Role: "tool", ToolCallID: "gate1", Name: "lookup_gate", Content: `{"gate":"B9"}`})
	}
	return messages, options
}
