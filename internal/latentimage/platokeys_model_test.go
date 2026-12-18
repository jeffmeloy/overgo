//go:build modeltest

package latentimage

import (
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"math/bits"
	"path/filepath"
	"slices"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/graphruntime"
	"overgo/internal/hostmath"
	"overgo/internal/roundoff"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

const platoKeysCommit = "0749065bca41213d0a3c54b3ce8b887e346cf029"

type platoRequest struct {
	Prompt, Rendered string
	IDs, Ends        []int
}

func platoFile(t *testing.T, path, digest string, record any) *safetensors.Source {
	t.Helper()
	file := testcheck.Must(dataroot.Resolve())(t).References(path)
	s := testcheck.Must(safetensors.OpenFile(file))(t)
	t.Cleanup(func() { testcheck.NoError(t, s.Close()) })
	shards := testcheck.Must(s.ShardDigests())(t)
	if len(shards) != 1 || hex.EncodeToString(shards[0].Digest[:]) != digest || len(s.Metadata) != 1 {
		t.Fatalf("unbound reference %s", path)
	}
	if record != nil {
		for _, m := range s.Metadata {
			testcheck.NoError(t, json.Unmarshal([]byte(m["record"]), record))
		}
	}
	return s
}

// platoCapture checks the loaded shard handles and the exact unpadded token spans before capture.
func platoCapture(t *testing.T, donor string, files map[string]string, requests []platoRequest, width uint64) (*ConditioningEncoder, [][]float32) {
	t.Helper()
	profile := testcheck.Must(ResolveProfile(testutil.ModelArtifactDir(t, "MOSS-Image-SFT-797fa8e678b4f")))(t)
	enc := testcheck.Must(profile.OpenConditioningEncoder(donor, donor, width))(t)
	t.Cleanup(func() { testcheck.NoError(t, enc.Close()) })
	for _, shard := range testcheck.Must(enc.model.source.Tensors.ShardDigests())(t) {
		if files[shard.Name] != hex.EncodeToString(shard.Digest[:]) {
			t.Fatalf("donor shard %s differs", shard.Name)
		}
		delete(files, shard.Name)
	}
	for name, digest := range files {
		id := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(donor, name)))(t)
		if id.DigestHex() != digest {
			t.Fatalf("different donor input %s", name)
		}
	}
	var sequences [][]int
	for i, q := range requests {
		rendered, ids, ends, err := enc.Tokenize(q.Prompt)
		testcheck.NoError(t, err)
		if q.Rendered != "" && rendered != q.Rendered || !slices.Equal(ids, q.IDs) || !slices.Equal(ends, q.Ends) {
			t.Fatalf("request %d differs in rendered text, token IDs or byte boundaries", i)
		}
		sequences = append(sequences, ids)
	}
	rows, peak, elapsed, err := enc.Capture(t.Context(), sequences)
	testcheck.NoError(t, err)
	if len(rows) != len(sequences) {
		t.Fatal("incomplete encoder capture")
	}
	for i, row := range rows {
		testcheck.NoError(t, enc.CheckRows(i, sequences[i], row))
	}
	t.Logf("captured %d requests, %d peak bytes in %s", len(rows), peak, elapsed)
	return enc, rows
}

func platoSameBits(x, y float32) bool { return math.Float32bits(x) == math.Float32bits(y) }

func platoRelativeL2(got, want []float32) float64 {
	var d, n float64
	for j, x := range got {
		ref := float64(want[j])
		v := float64(x) - ref
		d += v * v
		n += ref * ref
	}
	return math.Sqrt(d / n)
}

// TestPublishedPlatoKeysMatchReferenceConditioning compares unpadded Qwen3.5-2B and both published keys with ComfyUI-PlatoKeys.
func TestPublishedPlatoKeysMatchReferenceConditioning(t *testing.T) {
	const input, output = 2048, 4096
	type file struct{ Path, SHA256 string }
	type receipt struct {
		Revision string
		Files    []file
	}
	type capture struct {
		Commit, Device, Attention, Recorder, Environment string
		Dispatch                                         [][]string
		Donor, Keys                                      receipt
		Config                                           map[string]string
		Requests                                         []platoRequest
	}
	var record, auto capture
	golden := platoFile(t, "platokeys-0749065b/published-cuda-math.safetensors", "977436d92eebba4535ef129f4e64858b454aba65d4467284c9222d2d714d434c", &record)
	flash := platoFile(t, "platokeys-0749065b/published-cuda.safetensors", "421e68734781933e5ee44c35a27e68b1f54b4a750d010b26db2d01f52cd70773", &auto)
	if len(golden.Tensors) != 308 || len(record.Requests) != 11 || record.Requests[0].Prompt != "" ||
		record.Commit != platoKeysCommit || record.Device != "cuda" || record.Attention != "math" || len(record.Dispatch) != 11 ||
		record.Recorder != "3e8aaa238529c23b7ff5127a62484e4c8c5cd8481a4fc2c24bf35839b922ae18" || record.Environment != "4483277735cdb7bd59f24ddf7365fb0e8d1c1e0e4a324e04b8b0160385d9844a" ||
		record.Donor.Revision != "15852e8c16360a2fea060d615a32b45270f8a8fc" || record.Keys.Revision != "69c4f73db84c5cde2def8890da1ac06f27355ad0" ||
		auto.Commit != platoKeysCommit || auto.Attention != "auto" || len(auto.Dispatch) != 11 || len(auto.Requests) != 11 {
		t.Fatal("incomplete or different PlatoKeys reference")
	}
	for _, f := range record.Donor.Files {
		record.Config[f.Path] = f.SHA256
	}
	donor := testcheck.Must(dataroot.Resolve())(t).References("Qwen3.5-2B-15852e8c")
	encoder, rows := platoCapture(t, donor, record.Config, record.Requests, input)
	var reference, automatic []float32
	first := -1
	for i, q := range record.Requests {
		if !slices.Equal(record.Dispatch[i], []string{"aten::_scaled_dot_product_attention_math"}) ||
			!slices.Equal(auto.Dispatch[i], []string{"aten::_scaled_dot_product_flash_attention"}) || !slices.Equal(auto.Requests[i].IDs, q.IDs) {
			t.Fatalf("request %d changed SDPA backend or inputs", i)
		}
		prefix := strconv.Itoa(i) + "."
		embedding := testcheck.Must(encoder.model.embedding(encoder.inputs[i]))(t)
		if !slices.EqualFunc(embedding, mossF32(t, golden, prefix+"embedding"), platoSameBits) {
			t.Fatalf("request %d embedding differs", i)
		}
		states := mossF32(t, golden, prefix+"final_norm")
		testcheck.NoError(t, encoder.CheckRows(i, q.IDs, states))
		if first < 0 && !slices.EqualFunc(rows[i], states, platoSameBits) {
			first = i
		}
		reference = append(reference, states...)
		automatic = append(automatic, mossF32(t, flash, prefix+"final_norm")...)
	}
	if len(reference) != 232*input || len(automatic) != len(reference) || encoder.model.catalog.Spec.BlockCount != 24 {
		t.Fatal("expected 232 positions from the normalized last layer of the 24-block encoder")
	}
	t.Logf("upstream default FlashAttention versus matched math relative L2 %.8g", platoRelativeL2(automatic, reference))
	if first >= 0 {
		tracePlatoKeys(t, encoder, golden, first)
		t.Errorf("request %d differs at the BF16 conditioning boundary", first)
	}
	for _, key := range []struct{ name, path string }{
		{"ridge", "moss_image/qwen35_2b_to_qwen35_9b_moss_image_ridge.safetensors"},
		{"procrustes", "ablations/qwen35_2b_to_qwen35_9b_moss_image_procrustes.safetensors"},
	} {
		t.Run(key.name, func(t *testing.T) {
			which := slices.IndexFunc(record.Keys.Files, func(f file) bool { return f.Path == key.path })
			if which < 0 {
				t.Fatal("unbound published key")
			}
			s := platoFile(t, filepath.Join("PlatoKeys-69c4f73d", key.path), record.Keys.Files[which].SHA256, nil)
			w := testcheck.Must(safetensors.ReadF32(s.Tensors["weight"]))(t)
			mx := mossF32(t, s, "mu_x")
			my := mossF32(t, s, "mu_y")
			var want []float32
			for i, q := range record.Requests {
				y := mossF32(t, golden, strconv.Itoa(i)+"."+key.name)
				if len(y) != len(q.IDs)*output {
					t.Fatalf("request %d projected shape", i)
				}
				want = append(want, y...)
			}
			project := func(source string, x []float32) {
				t.Helper()
				for i := range x {
					x[i] -= mx[i%input]
				}
				y := make([]float32, len(want))
				hostmath.LinearBias(y, x, w, my, len(x)/input, input, output)
				// Set the row precision target at one FP32 epsilon per balanced
				// reduction level plus centering, multiplication and output bias.
				limit := roundoff.F32Epsilon * float64(bits.Len(input-1)+3)
				var worst float64
				for j := 0; j < len(y); j += output {
					rel := platoRelativeL2(y[j:j+output], want[j:j+output])
					if !(rel <= limit) {
						t.Errorf("%s position %d relative L2 %.8g exceeds %.8g", source, j/output, rel, limit)
						return
					}
					worst = max(worst, rel)
				}
				t.Logf("%s worst of 232 projected positions at relative L2 %.8g", source, worst)
			}
			project("Go", slices.Concat(rows...))
			// Isolate the key when the Go encoder and oracle disagree.
			if first >= 0 {
				project("upstream", slices.Clone(reference))
			}
		})
	}
}

// tracePlatoKeys finds the first changed block in execution order. Only
// a disagreement on the normal streamed path pays for this full graph.
func tracePlatoKeys(t *testing.T, encoder *ConditioningEncoder, golden *safetensors.Source, i int) {
	t.Helper()
	session := testcheck.Must(graphruntime.NewResidentSession(0))(t)
	defer func() { testcheck.NoError(t, session.Close(t.Context())) }()
	m, input := &encoder.model, encoder.inputs[i]
	embedding := testcheck.Must(m.embedding(input))(t)
	layers := map[string][]float32{}
	_, err := m.encode(t.Context(), session, input, embedding, func(name string, values []float32) error {
		layers[name] = values
		return nil
	})
	testcheck.NoError(t, err)
	blocks := int(m.catalog.Spec.BlockCount)
	for j := 0; j <= blocks; j++ {
		name := fmt.Sprintf("layer.%d", j)
		if j == blocks {
			name = "final_norm"
		}
		want := mossF32(t, golden, fmt.Sprintf("%d.%s", i, name))
		if !slices.EqualFunc(layers[name], want, platoSameBits) {
			t.Logf("request %d first whole-graph divergence at %s", i, name)
			return
		}
	}
	t.Log("whole graph agrees with upstream, check streamed capture")
}

// TestPilotDonorMatchesReference compares every 4B pilot state against the matching upstream BF16 execution.
func TestPilotDonorMatchesReference(t *testing.T) {
	var meta struct {
		Requests, Commit, Previous, Recorder string
		Model                                map[string]string
		Sequences                            []platoRequest
	}
	src := platoFile(t, "platokeys-0749065b/donor-panel.safetensors", "98049d830c8e8ef582383ec4fb12c63e7df8e89c3ead0a96e7191f8964e1e8cd", &meta)
	if meta.Requests != "profile:sha256:f0d6abfac7777852fdc2002f54f1e500b1469586158cbb242f498d02d1b5f7e1" ||
		meta.Previous != "output:sha256:13ec6567e2eee170157dc1b4d2443a6a75bfa63c2e930227c977e0602b55da8c" ||
		meta.Recorder != "2a61a69be279db056a56d11781d9acb7eb4df411fffd1a673d20cd0b10ad82de" ||
		meta.Commit != platoKeysCommit || len(meta.Sequences) != 31 || meta.Sequences[0].Prompt != "" {
		t.Fatal("unbound pilot panel")
	}
	_, rows := platoCapture(t, testutil.ModelArtifactDir(t, "Qwen3.5-4B"), meta.Model, meta.Sequences, 2560)
	got, want, auto := slices.Concat(rows...), mossF32(t, src, "math"), mossF32(t, src, "auto")
	if len(got) != 688*2560 || len(want) != len(got) || len(auto) != len(got) {
		t.Fatal("different number of donor rows")
	}
	t.Logf("upstream default versus matched math relative L2 %.8g", platoRelativeL2(auto, want))
	for i, x := range got {
		if !platoSameBits(x, want[i]) {
			t.Fatalf("4B donor first differs at position %d channel %d, relative L2 %.8g", i/2560, i%2560, platoRelativeL2(got, want))
		}
	}
}
