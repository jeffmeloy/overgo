package trainingworkflow

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataset"
	"overgo/internal/hfbpe"
	"overgo/internal/testcheck"
	"overgo/internal/trainingdata"
)

// pinnedExports restores the reference manifest layout. The qualification
// archive at 6dfb8ff6 stores all of fixtures/golden/m6 without generation directories.
func pinnedExports(t *testing.T) (ExportReplay, string, map[string][]byte) {
	t.Helper()
	root := t.TempDir()
	request := ExportReplay{Directory: ".", Tokenizer: ".", Template: referenceTemplate, Manifests: map[string]string{}}
	var pin struct {
		Inventory struct{ Files map[string]string }
	}
	read := func(name string) []byte {
		return testcheck.Must(os.ReadFile(filepath.Join(testcheck.RepoRoot(t), name)))(t)
	}
	testcheck.NoError(t, json.Unmarshal(read("internal/curation/testdata/combine_sharegpt_pin.json"), &pin))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "tokenizer.json"), read("internal/hfbpe/testdata/kimi_tiny.json"), 0600))
	archive := testcheck.Must(zip.OpenReader("testdata/reference_exports/m6.zip"))(t)
	defer archive.Close()
	generations := map[string]string{}
	files := map[string][]byte{}
	for _, file := range archive.File {
		if file.FileInfo().IsDir() {
			continue
		}
		name, relative, _ := strings.Cut(file.Name, "/")
		body := testcheck.Must(fs.ReadFile(&archive.Reader, file.Name))(t)
		files[file.Name] = body
		sum := artifact.SHA256Hex(body)
		if sum != pin.Inventory.Files["fixtures/golden/m6/"+file.Name] {
			t.Fatalf("unpinned file %s: %s", file.Name, sum)
		}
		if relative == "manifest.json" {
			var manifest exportManifest
			testcheck.NoError(t, json.Unmarshal(body, &manifest))
			request.Manifests[name] = sum
			generations[name] = manifest.Generation
		} else {
			relative = filepath.Join("generations", generations[name], relative)
		}
		path := filepath.Join(root, name, relative)
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
		testcheck.NoError(t, os.WriteFile(path, body, 0600))
	}
	return request, root, files
}

// TestFourTrainingReadersMatchM6GroupsAndRoleBoundaries reads each real shard, including the smaller held-out partitions.
func TestFourTrainingReadersMatchM6GroupsAndRoleBoundaries(t *testing.T) {
	t.Parallel()
	request, root, files := pinnedExports(t)
	report := testcheck.Must(request.Read(t.Context(), root))(t)
	tokenizer := testcheck.Must(hfbpe.Load(root))(t)
	encode := func(text string) []int { return testcheck.Must(tokenizer.Encode(text))(t) }
	// The 8:1:1 reference split and Overgo's four release roles are distinct.
	// Count by the first eight digest bytes modulo four, independently of the reader.
	trainViews := map[string]map[string]int{
		"pairs":    {"fit": 16, "development": 15, "comparison": 14, "audit": 21},
		"unpaired": {"fit": 108, "development": 112, "comparison": 97, "audit": 149},
		"rollouts": {"fit": 88, "development": 85, "comparison": 72, "audit": 120},
	}
	var count, desirable int
	for _, kind := range []string{"sft", "pairs", "unpaired", "rollouts"} {
		for _, part := range []string{"train", "validation", "test"} {
			key := "export-" + kind + "/" + part
			shard := kind + "/" + part + ".jsonl"
			if kind == "sft" {
				shard = "openai_messages/" + part + ".jsonl"
			}
			if kind == "pairs" {
				shard = "pairs/" + part + ".rendered.jsonl"
			}
			raw := files["export-"+kind+"/"+shard]
			if len(raw) == 0 {
				t.Fatal(key, "has no reference rows")
			}
			want := exportReading{}
			digest := sha256.New()
			// Reconstruct the reference YAML template literally and mark each reply by
			// counting tokens before and after it. No projection or batching code here.
			add := func(text string, spans [][2]int) {
				ids := encode(text)
				mask := make([]bool, len(ids))
				for _, span := range spans {
					start, end := encode(text[:span[0]]), encode(text[:span[1]])
					if !slices.Equal(ids[:len(start)], start) || !slices.Equal(ids[:len(end)], end) {
						t.Fatalf("%s row %d crosses a token", key, want.Records)
					}
					for i := len(start); i < len(end); i++ {
						mask[i] = true
						want.Targets++
					}
				}
				want.Sequences++
				testcheck.NoError(t, json.NewEncoder(digest).Encode(trainingdata.PreferenceSequence{Tokens: ids, Completion: mask}))
			}
			for line := range bytes.Lines(raw) {
				want.Records++
				var row struct {
					Messages                             []dataset.ChatMessage
					Context                              dataset.FeedbackContext
					Label                                bool
					Rollouts                             []exportRollout
					Prompt, Chosen, Rejected, Completion string
				}
				testcheck.NoError(t, json.Unmarshal(line, &row))
				if kind == "sft" {
					text := ""
					var spans [][2]int
					for _, m := range row.Messages {
						text += "<|" + m.Role + "|>\n"
						start := len(text)
						text += m.Content + "\n"
						if m.Role == "assistant" {
							spans = append(spans, [2]int{start, len(text)})
						}
					}
					add(text, spans)
					continue
				}
				prompt := row.Prompt
				if kind != "pairs" {
					if row.Context.System != nil && *row.Context.System != "" {
						prompt = "<|system|>\n" + *row.Context.System + "\n"
					}
					for _, m := range row.Context.Messages {
						prompt += "<|" + m.Role + "|>\n" + m.Content + "\n"
					}
					prompt += "<|assistant|>\n"
				}
				response := func(full string) { add(full, [][2]int{{len(prompt), len(full)}}) }
				switch kind {
				case "pairs":
					response(row.Chosen)
					response(row.Rejected)
				case "unpaired":
					if row.Label {
						want.Desirable++
					}
					response(prompt + row.Completion + "<|end|>\n")
				case "rollouts":
					for _, r := range row.Rollouts {
						response(prompt + *r.Completion + "<|end|>\n")
					}
				}
			}
			want.MaskDigest = fmt.Sprintf("%x", digest.Sum(nil))
			got := report[key]
			if part == "train" && !maps.Equal(got.FamilyViews, trainViews[kind]) {
				t.Fatalf("%s: reference train is not a fit membership, got %v", key, got.FamilyViews)
			}
			if got.Records != want.Records || got.Desirable != want.Desirable || got.Sequences != want.Sequences || got.Targets != want.Targets || got.MaskDigest != want.MaskDigest || len(got.Declined) != 0 {
				t.Fatalf("%s got %+v, want %+v", key, got, want)
			}
			count += got.Sequences
			desirable += got.Desirable
			delete(report, key)
		}
	}
	if len(report) != 0 || count != 237+2*81+583+2769 || desirable != 116 {
		t.Fatalf("extra partitions %v, sequences %d, desirable %d", report, count, desirable)
	}
	checkBrokenExports(t, request, root, files)
}

// checkBrokenExports checks that a record cannot be assigned twice, change
// context or cross a partition even when its JSON is intact.
func checkBrokenExports(t *testing.T, request ExportReplay, root string, files map[string][]byte) {
	t.Helper()
	reject := func(err error, want string) {
		t.Helper()
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("got %v, want refusal containing %q", err, want)
		}
	}
	partitions := []artifact.HashPartition{{Name: "test", Weight: 1}, {Name: "train", Weight: 8}, {Name: "validation", Weight: 1}}
	line, _, _ := bytes.Cut(files["export-pairs/pairs/train.jsonl"], []byte("\n"))
	var pair exportPair
	testcheck.NoError(t, json.Unmarshal(line, &pair))
	projected := exportProjection{records: []exportRecord{pair.exportRecord}}
	seen, turns := map[string]bool{}, map[string]string{}
	testcheck.NoError(t, projected.checkFamilies("train", 0, partitions, seen, turns))
	reject(projected.checkFamilies("train", 0, partitions, seen, turns), "duplicate")
	reject(projected.checkFamilies("validation", 0, partitions, map[string]bool{}, turns), "belongs in train")
	projected.records[0].ContextKey = strings.Repeat("0", 64)
	reject(projected.checkFamilies("train", 0, partitions, map[string]bool{}, turns), "changed context")
	pair.Context.Messages[0].Content += "!"
	reject(pair.check(), "context key")
	eval, _, _ := bytes.Cut(files["export-sft/openai_messages/eval/eval.jsonl"], []byte("\n"))
	seenText := exportConversations{map[string]string{}, curation.NewOverlapIndex()}
	held := testcheck.Must(readExportConversation(eval, seenText, "eval"))(t)
	_, err := readExportConversation(append([]byte("  "), eval...), seenText, "train")
	reject(err, "in eval")
	held.Messages = append(held.Messages, dataset.ChatMessage{Role: "user", Content: "Continue."}, dataset.ChatMessage{Role: "assistant", Content: "Done."})
	_, err = readExportConversation(testcheck.Must(json.Marshal(held))(t), seenText, "train")
	reject(err, "prefix overlap")
	const shared = "Every page of the old atlas showed a different route across the mountains"
	conversation := func(prompt string) []byte {
		return testcheck.Must(json.Marshal(dataset.Conversation{Messages: []dataset.ChatMessage{
			{Role: "user", Content: prompt}, {Role: "assistant", Content: "OK"},
		}}))(t)
	}
	testcheck.Must(readExportConversation(conversation(shared), seenText, "eval"))(t)
	_, err = readExportConversation(conversation("Read this: "+shared+" and explain."), seenText, "train")
	reject(err, "run overlap")
	testcheck.Must(readExportConversation(conversation("Where are the plains?"), seenText, "train"))(t)

	name := "export-sft"
	manifestPath := filepath.Join(root, name, "manifest.json")
	raw := files[name+"/manifest.json"]
	var manifest exportManifest
	testcheck.NoError(t, json.Unmarshal(raw, &manifest))
	shard := filepath.Join(root, name, manifest.Files["openai_messages/train"].File)
	bad := bytes.Replace(raw, []byte("generations/"+manifest.Generation), []byte("generations/other"), 1)
	testcheck.NoError(t, os.WriteFile(manifestPath, bad, 0600))
	refuse := func(reason string) {
		t.Helper()
		report, err := request.Read(t.Context(), root)
		reject(err, reason)
		if report != nil {
			t.Fatal("published partial report")
		}
	}
	refuse("manifest digest")
	request.Manifests[name] = artifact.SHA256Hex(bad)
	refuse("unexpected generation")
	testcheck.NoError(t, os.WriteFile(manifestPath, raw, 0600))
	request.Manifests[name] = artifact.SHA256Hex(raw)
	testcheck.NoError(t, os.WriteFile(shard, eval, 0600))
	refuse("row count")
	testcheck.NoError(t, os.Remove(shard))
	refuse("train.jsonl")
}
