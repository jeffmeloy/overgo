//go:build modeltest

package evaluation

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"io/fs"
	"path/filepath"
	"testing"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/inference"
	"overgo/internal/media"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/modeltest"
	"overgo/internal/overgodbtest"
	"overgo/internal/projector"
	"overgo/internal/recipe"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
)

// Read the problem images only. Monet sample IDs differ from their filenames.
// MathNet rows with multiple images cannot enter this single-figure panel.
func visualSources(t *testing.T, roots dataroot.Roots, docs ResearchIndex) artifact.Batch {
	t.Helper()
	archive := testcheck.Must(zip.OpenReader(roots.Dataset("Monet-SFT-125K", "Zebra_CoT_geometry", "images.zip")))(t)
	defer archive.Close()
	figure := func(country string, index uint64, id string) []byte {
		path := roots.Dataset("MathNet", "data", country, "train-00000-of-00001.parquet")
		rows := testcheck.Must(dataset.OpenParquetRows(t.Context(), path, []string{"id", "bytes"}, artifact.MaxContentBytes))(t)
		defer rows.Close()
		row := testcheck.Must(rows.Read(t.Context(), index))(t)
		if row["id"] == nil || *row["id"] != id || row["bytes"] == nil {
			t.Fatalf("missing MathNet figure %s", id)
		}
		return []byte(*row["bytes"])
	}
	batch := artifact.Batch{Key: "research/diagrams"}
	for _, doc := range docs {
		var data []byte
		kind := "image/jpeg"
		switch doc.Name {
		case "0eu5":
			kind = media.PNGMediaType
			data = figure("South_Korea", 7, doc.Name)
		case "0a7r":
			data = figure("Nordic_Mathematical_Olympiad", 34, doc.Name)
		case "zebra-4", "zebra-9":
			name := map[string]string{"zebra-4": "7_0.jpg", "zebra-9": "24_0.jpg"}[doc.Name]
			data = testcheck.Must(fs.ReadFile(archive, name))(t)
		case "8nPMlW5NZSo-Scene-0035":
			kind = media.MP4MediaType
			data = testcheck.Must(artifact.ReadContentFile(roots.Dataset("VidGen", doc.Name+".mp4")))(t)
		default:
			t.Fatal("unknown visual source", doc.Name)
		}
		content := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: kind, Schema: "overgo/research-visual/v1"}.ContentBytes(data))(t)
		if content.Descriptor.ID != doc.Media {
			t.Fatalf("changed visual %s", doc.Name)
		}
		batch.Contents = append(batch.Contents, content)
	}
	return batch
}

// Use only the quoted query. The direct control gets the trusted document
// address without a search. Equal view bytes need just one greedy answer.
func visualInputs(t *testing.T, roots dataroot.Roots, suite GeneratedAnswerSuite) []image.Image {
	t.Helper()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	testcheck.Must(artifact.CommitBatch(ctx, store, visualSources(t, roots, suite.Research)))(t)
	report := visualSearch(t, store, suite)
	direct := map[string]string{}
	testcheck.NoError(t, dataset.ReadSearchCorpus(ctx, store, report.Corpus, func(a dataset.Asset, doc dataset.SearchDocument) error {
		direct[doc.Name] = "local://" + a.Artifact.DigestHex()
		return nil
	}))
	var pictures []image.Image
	for i, doc := range suite.Research {
		// One search and two opens (first hit and direct address). The view
		// budget bounds raw RGBA to about a quarter of a megapixel.
		protocol := agenttool.ResearchProtocol{Corpus: report.Corpus, Index: report.Index, Calls: 3, Context: 1 << 20, Prompt: 2048, Answer: 8, View: true}
		e, manuals, err := agenttool.NewResearchTools(ctx, store, protocol, 0, nil)
		testcheck.NoError(t, err)
		call := func(name, args string) []byte {
			for _, m := range manuals {
				if m.Name == name {
					return testcheck.Must(e.Invoke(ctx, m, json.RawMessage(args)))(t)
				}
			}
			t.Fatal("missing tool", name)
			return nil
		}
		var hits []struct {
			URL    string
			Source dataset.PassageLocator
		}
		testcheck.NoError(t, json.Unmarshal(call("search", fmt.Sprintf(`{"query":%q}`, report.Ranks[i].Query)), &hits))
		if len(hits) == 0 || hits[0].Source != report.Sources[doc.Name][0] {
			t.Fatal("wrong visual source", doc.Name)
		}
		view := func(url string) []byte { return call("view", fmt.Sprintf(`{"url":%q,"frame":0}`, url)) }
		frame := view(hits[0].URL)
		if !bytes.Equal(frame, view(direct[doc.Name])) {
			t.Fatal("direct view differs", doc.Name)
		}
		var result struct{ PNG []byte }
		testcheck.NoError(t, json.Unmarshal(frame, &result))
		img := testcheck.Must(png.Decode(bytes.NewReader(result.PNG)))(t)
		if i < len(suite.Cases) {
			pictures = append(pictures, img)
		} else {
			t.Logf("excluded %s from scoring: video caption has no checked count", doc.Name)
		}
	}
	t.Logf("corpus %s, %d graded stills, %d ungraded clips", report.Corpus, len(pictures), len(suite.Research)-len(pictures))
	return pictures
}

func TestResearchVisualControls(t *testing.T) {
	t.Parallel()
	// Serial. The four conditions share one resident model and projector.
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	suite := visualQuestions(t)
	pictures := visualInputs(t, roots, suite)
	path := filepath.Join(roots.Checkpoints, "overgo-hfconvert", "Qwen3.5-4B-mmproj-bf16-facts-v2.gguf")
	vision := testcheck.Must(projector.OpenSession(ctx, path, projector.OpenOptions{CUDA: true}))(t)
	defer vision.Close()
	loaded := testcheck.Must(servingtest.ResolveActiveGGUFWithPolicy(t, modeltest.Directory(t, "Qwen3.5-4B"), recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyDeviceNative))(t)
	defer loaded.Close()
	r := testcheck.Must(inference.OpenWithProgram(ctx, &loaded, inference.OpenOptions{}))(t)
	defer r.Close()
	t.Logf("worker %s", r.ModelID())
	correct := map[string]int{"no-tools": 0, "text": 0, "neighbour": 0, "search-and-direct": 0}
	for i, q := range suite.Cases {
		ask := func(arm, prompt string, picture image.Image) {
			opts := modelapi.GenerateOptions{MaxNewTokens: q.MaxTokens, DeviceGreedy: true, PlainDecode: true}
			if picture == nil {
				chat := testcheck.Must(r.FormatChatWithOptions([]modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: prompt}}, modelapi.ChatFormatOptions{AddGenerationPrompt: true}))(t)
				opts.PromptTokenIDs = testcheck.Must(r.TokenizeText(chat, true, true))(t)
			} else {
				built := testcheck.Must(vision.BuildImagePrompt(ctx, r, picture, "", prompt, false))(t)
				ids, projection, err := modelapi.CompileProjectedInputs(built, r.Spec().EmbeddingLength)
				testcheck.NoError(t, err)
				opts.PromptTokenIDs, opts.ProjectedInputs = ids, &projection
			}
			ids, _, err := r.Generate(ctx, "", opts)
			testcheck.NoError(t, err)
			if len(ids) <= len(opts.PromptTokenIDs) || len(ids) > len(opts.PromptTokenIDs)+q.MaxTokens {
				t.Fatalf("invalid answer length for %s %s", q.Name, arm)
			}
			answer := ids[len(opts.PromptTokenIDs):]
			if len(answer) > 0 && r.Vocab().IsEOG(answer[len(answer)-1]) {
				answer = answer[:len(answer)-1]
			}
			text := testcheck.Must(r.Vocab().Decode(answer, true))(t)
			_, ok := q.Score(text, suite.Transforms)
			t.Logf("%s %s %q match=%t", q.Name, arm, text, ok)
			if ok {
				correct[arm]++
			}
		}
		ask("no-tools", q.Prompt, nil)
		ask("text", suite.Research[i].Passages[0].Text+"\n"+q.Prompt, nil)
		ask("neighbour", q.Prompt, pictures[i^1])
		ask("search-and-direct", q.Prompt, pictures[i])
	}
	t.Logf("correct of %d per condition %v", len(suite.Cases), correct)
}
