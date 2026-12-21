//go:build modeltest

package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/dataroot"
	"overgo/internal/hfconvert"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/projector"
	"overgo/internal/recipe"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

type retrievalCase struct {
	Name, Text, Rendered string
	IDs                  []tokenizer.TokenID
	Grid                 []int
	Pixels               string
	Positions            [][]uint32
	Merger, Embedding    []byte
	Deepstack            [][]byte
}

// retrievalProbe observes the actual HTTP forward, including the media overrides.
type retrievalProbe struct {
	*inference.Runner
	ids       []tokenizer.TokenID
	projected *modelapi.ProjectedInputs
	options   modelapi.EmbeddingOptions
}

func (p *retrievalProbe) EmbedTokensWithProjectedInputs(ctx context.Context, ids []tokenizer.TokenID, inputs *modelapi.ProjectedInputs, options modelapi.EmbeddingOptions) (modelapi.EmbeddingResult, error) {
	p.ids, p.projected, p.options = ids, inputs, options
	return p.Runner.EmbedTokensWithProjectedInputs(ctx, ids, inputs, options)
}

func retrievalImage(name string) *image.RGBA {
	picture := image.NewRGBA(image.Rect(0, 0, 96, 64))
	for y := range 64 {
		for x := range 96 {
			dx, dy := x-48, y-32
			pixel := color.RGBA{255, 255, 255, 255}
			if name == "red" && dx >= -24 && dx < 24 && dy >= -24 && dy < 24 {
				pixel = color.RGBA{255, 0, 0, 255}
			}
			if name == "blue" && dx*dx+dy*dy < 24*24 {
				pixel = color.RGBA{0, 0, 255, 255}
			}
			picture.SetRGBA(x, y, pixel)
		}
	}
	return picture
}

func retrievalRow(t *testing.T, label string, got []float32, data []byte, limit float64) {
	t.Helper()
	if len(got) != 2048 || len(data) != 4*len(got) {
		t.Fatalf("%s width %d, reference bytes %d", label, len(got), len(data))
	}
	var diff, norm float64
	for i, x := range got {
		want := float64(binaryschema.LittleEndian.Float32(data[4*i:]))
		delta := float64(x) - want
		diff += delta * delta
		norm += want * want
	}
	if rel := math.Sqrt(diff / norm); !(rel <= limit) {
		t.Fatalf("%s relative L2 error %.7g exceeds %g", label, rel, limit)
	}
}

func checkRetrievalImage(t *testing.T, sample retrievalCase, inputs *modelapi.ProjectedInputs, limit float64) {
	t.Helper()
	if inputs == nil || inputs.MultiAxisPositions == nil || len(sample.Positions) != 3 || len(inputs.DeepstackEmbeddings) != 3 || len(sample.Deepstack) != 3 || len(inputs.EmbeddingOverrides) != 6 {
		t.Fatalf("%s needs six image tokens, three axes and three deepstack inputs", sample.Name)
	}
	for i, axis := range sample.Positions {
		if !slices.Equal(axis, inputs.MultiAxisPositions[i]) {
			t.Fatalf("axis %d got %v want %v", i, inputs.MultiAxisPositions[i], axis)
		}
	}
	const width = 2048
	for i, row := range inputs.EmbeddingOverrides {
		if row.TokenIndex != uint32(15+i) {
			t.Fatalf("override %d at %d", i, row.TokenIndex)
		}
		start := int(row.TokenIndex) * width
		offset := i * width * 4
		retrievalRow(t, "merger", row.Embedding, sample.Merger[offset:offset+width*4], limit)
		for layer, stream := range inputs.DeepstackEmbeddings {
			retrievalRow(t, fmt.Sprintf("deepstack layer %d row %d", layer, i), stream.Data[start:start+width], sample.Deepstack[layer][offset:offset+width*4], limit)
		}
	}
}

// TestNativeQwen3VLTextAndImageRetrievalQualifiesThroughHTTP compares all three APIs with the CPU Transformers oracle.
// Split the smallest reference gap equally between the matched score, its competitor and the remaining margin.
// Allow one such share of relative L2 error per projection, two for the full tower and decoder together.
func TestNativeQwen3VLTextAndImageRetrievalQualifiesThroughHTTP(t *testing.T) {
	t.Parallel()
	const modelName = "Qwen3-VL-Embedding-2B"
	dir := testcheck.Must(dataroot.Resolve())(t).References(modelName)
	var ref struct {
		Revision, Recorder string
		Files              map[string]string
		Cases              []retrievalCase
	}
	data := testcheck.Must(os.ReadFile("testdata/qwen3vl_retrieval.json"))(t)
	testcheck.NoError(t, json.Unmarshal(data, &ref))
	if fmt.Sprintf("%x", sha256.Sum256(data)) != "36dd445426786033eb7b7fd5e09898c0a3630595bfd14521b7099c42897a7e61" || ref.Revision != "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda" || len(ref.Cases) != 6 {
		t.Fatal("retrieval reference changed")
	}
	// Captions retrieve images, and paraphrases retrieve captions.
	ranks := [][2]int{{4, 5}, {5, 4}, {0, 1}, {1, 0}}
	var reference [6][6]float64
	margin := math.Inf(1)
	for i, query := range ref.Cases {
		for j, candidate := range ref.Cases {
			for k := 0; k < len(query.Embedding); k += 4 {
				reference[i][j] += float64(binaryschema.LittleEndian.Float32(query.Embedding[k:])) * float64(binaryschema.LittleEndian.Float32(candidate.Embedding[k:]))
			}
		}
		if i < len(ranks) {
			margin = min(margin, reference[i][ranks[i][0]]-reference[i][ranks[i][1]])
		}
	}
	if !(margin > 0) {
		t.Fatal("reference does not distinguish the matched and swapped cases")
	}
	share := margin / 3
	t.Logf("reference margin %.7g, per-score and projection limit %.7g, vector limit %.7g", margin, share, 2*share)
	memo := testcheck.Must(servingtest.ModelMemo())(t)
	for name, want := range ref.Files {
		id, _, err := memo.Identify(t.Context(), filepath.Join(dir, name), artifact.KindFile)
		testcheck.NoError(t, err)
		if id.DigestHex() != want {
			t.Fatalf("changed model file %s", name)
		}
	}
	recorder := filepath.Join(filepath.Dir(dir), "golden-scripts", "record_qwen3vl_retrieval.py")
	if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, recorder))(t).DigestHex() != ref.Recorder {
		t.Fatal("the retained reference recorder changed")
	}
	loaded := testcheck.Must(servingtest.ResolveActiveGGUFWithPolicy(t, dir, recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyDeviceNative))(t)
	runner := testcheck.Must(inference.OpenWithProgram(t.Context(), &loaded, inference.OpenOptions{}))(t)
	t.Cleanup(func() { testcheck.NoError(t, runner.Close()) })
	probe := &retrievalProbe{Runner: runner}
	_, _, profile, err := projector.InspectProjection(t.Context(), dir, hfconvert.OpenProjectorDirectory, memo.Claim)
	testcheck.NoError(t, err)
	if profile == nil || profile.Image.MinPixels != 4096 || profile.Image.MaxPixels != 1310720 {
		t.Fatalf("published image policy lost: %+v", profile)
	}
	tower := testcheck.Must(projector.OpenAs[*projector.Qwen3VLRunner](t.Context(), dir, projector.OpenOptions{CUDA: true, Directory: hfconvert.OpenProjectorDirectory, MediaPreprocess: profile}))(t)
	session := testcheck.Must(projector.NewSession(tower))(t)
	t.Cleanup(func() { testcheck.NoError(t, session.Close()) })
	h := newTestHandlerForRepository(t, overgodbtest.Open(t, t.TempDir()), probe, func(c *Config) {
		c.ModelID = modelName
		c.ImageProjector = session
		c.RuntimePolicy = runner.RuntimePolicy()
	})
	for _, path := range []string{"/v1/embeddings", "/embedding", "/embeddings"} {
		for _, invalid := range []string{`"<__media__>"`, `"<|image_pad|>"`, `"<|video_pad|>"`, `[151655]`, `[151656]`,
			`{"prompt_string":"<__media__>","multimodal_data":["data:video/mp4;base64,AAAA"]}`,
			`{"prompt_string":"<__media__>","multimodal_data":["data:audio/wav;base64,AAAA"]}`} {
			probe.ids = nil
			response := serveTestRequest(h, http.MethodPost, path, `{"input":`+invalid+`}`)
			if response.Code != http.StatusBadRequest || probe.ids != nil {
				t.Fatalf("%s accepted unprojected input %s or ran the decoder, status %d", path, invalid, response.Code)
			}
		}
		var vectors [][]float32
		for _, sample := range ref.Cases {
			var input any = sample.Text
			if len(sample.Grid) > 0 {
				picture := retrievalImage(sample.Name)
				imageData := testcheck.Must(projector.PreprocessQwen3VLFrames([]image.Image{picture}, tower.Spec(), profile.Image))(t)
				if !slices.Equal([]int{imageData.GridT, imageData.GridH, imageData.GridW}, sample.Grid) || fmt.Sprintf("%x", sha256.Sum256(binaryschema.LittleEndian.Float32s(imageData.PixelValues))) != sample.Pixels {
					t.Fatalf("%s pixel or grid mismatch", sample.Name)
				}
				var b bytes.Buffer
				testcheck.NoError(t, png.Encode(&b, picture))
				input = map[string]any{"prompt_string": "<__media__>", "multimodal_data": []string{"data:image/png;base64," + base64.StdEncoding.EncodeToString(b.Bytes())}}
			}
			probe.ids = nil
			body := testcheck.Must(json.Marshal(map[string]any{"model": modelName, "input": input}))(t)
			response := serveTestRequest(h, http.MethodPost, path, string(body))
			if response.Code != http.StatusOK {
				t.Fatalf("%s %s returned %d %s", path, sample.Name, response.Code, response.Body)
			}
			if !slices.Equal(probe.ids, sample.IDs) || probe.options.Pooling != modelapi.EmbeddingPoolingLast || probe.options.Normalize != 2 {
				t.Fatalf("%s %s ids %v want %v with last L2, got %+v", path, sample.Name, probe.ids, sample.IDs, probe.options)
			}
			if len(sample.Grid) > 0 {
				checkRetrievalImage(t, sample, probe.projected, share)
			} else if probe.projected != nil {
				t.Fatal("text inherited image inputs")
			}
			var vector []float32
			if path == "/v1/embeddings" {
				var reply struct {
					Data  []struct{ Embedding []float32 }
					Usage embeddingUsage
				}
				testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &reply))
				if len(reply.Data) != 1 || reply.Usage.TotalTokens != len(sample.IDs) {
					t.Fatalf("unexpected usage %+v", reply.Usage)
				}
				vector = reply.Data[0].Embedding
			} else {
				var reply []nativeEmbeddingItem
				testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &reply))
				if len(reply) != 1 || len(reply[0].Embedding) != 1 {
					t.Fatal("expected one pooled vector")
				}
				vector = reply[0].Embedding[0]
			}
			retrievalRow(t, sample.Name, vector, sample.Embedding, 2*share)
			vectors = append(vectors, vector)
		}
		for i, query := range vectors {
			scores := make([]float64, len(vectors))
			for j, v := range vectors {
				for k, q := range query {
					scores[j] += float64(q) * float64(v[k])
				}
				if want := reference[i][j]; !(math.Abs(scores[j]-want) <= share) {
					t.Fatalf("score %d,%d got %g want %g", i, j, scores[j], want)
				}
			}
			// Squaring counts the float32 scale and product twice each. Both norm sums,
			// the square root and reciprocal use float64. Float32 squares fit exactly in it.
			if math.Abs(scores[i]-1) > testcheck.MixedRoundingBound(4, 2*len(query)+4, 1) {
				t.Fatalf("not L2 normalized: %g", scores[i])
			}
			if i < len(ranks) {
				matched, swapped := ranks[i][0], ranks[i][1]
				t.Logf("%s %s matched %.5f swapped %.5f", path, ref.Cases[i].Name, scores[matched], scores[swapped])
				if scores[matched] <= scores[swapped] {
					t.Fatal("swapped input won")
				}
			}
		}
	}
}
