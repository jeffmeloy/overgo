//go:build modeltest

package evaluation

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/inference"
	"overgo/internal/media"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/modeltest"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/sampling"
	"overgo/internal/servingtest"
	"overgo/internal/speechactivity"
	"overgo/internal/testcheck"
)

// The test-clean shard's first two readers in physical order, then the first
// English emotionQA test row with a recording installed here. The boundary
// table identifies the source utterance, never the transcript or its label.
type recordingPanel struct {
	suite   GeneratedAnswerSuite
	ends    []uint64
	labels  []string
	offsets map[string]uint64
}

func longRecordings(t *testing.T, roots dataroot.Roots) recordingPanel {
	t.Helper()
	panel := recordingPanel{offsets: map[string]uint64{}, suite: GeneratedAnswerSuite{Kind: GeneratedAnswerKind, Source: "LibriSpeech test-clean and Marco LongSpeechQA", Schema: "overgo/long-recordings/v1", Transforms: recordingTransforms}}
	decode := func(raw []byte) []float32 {
		audio, _, err := media.DecodeAudio(t.Context(), raw, 16*uint64(len(raw)))
		testcheck.NoError(t, err)
		if audio.Format.Channels != 1 || audio.Format.SampleRate != 16000 {
			t.Fatal("changed recording format", audio.Format)
		}
		return audio.Samples
	}
	add := func(group string, pcm []float32) {
		calls := recordingWindows(uint64(len(pcm)), func(start, end uint64) {
			wave := testcheck.Must(media.EncodeWAVPCM16(pcm[start:end], 16000))(t)
			id := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, wave))(t)
			name := fmt.Sprintf("%s/%d", group, start/listenWindow+1)
			panel.offsets[name] = start
			panel.suite.Research = append(panel.suite.Research, dataset.SearchDocument{Name: name, Title: name, Media: id, Samples: end - start, Passages: []dataset.Passage{{Label: "recording", Text: "Spoken English", End: end - start}}})
		})
		t.Logf("%s %d samples, %d listen calls", group, len(pcm), calls)
	}
	path := roots.Dataset("librispeech_asr-clean-xet", "clean", "test", "0000.parquet")
	if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex() != "7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0" {
		t.Fatal("changed test-clean shard")
	}
	rows := testcheck.Must(dataset.OpenParquetRows(t.Context(), path, []string{"id", "speaker_id", "text", "audio.bytes"}, 1<<30))(t)
	defer rows.Close()
	var pcm []float32
	for i := range 137 {
		row := testcheck.Must(rows.Read(t.Context(), uint64(i)))(t)
		id, speaker := *row["id"], *row["speaker_id"]
		pcm = append(pcm, decode([]byte(*row["audio.bytes"]))...)
		panel.ends = append(panel.ends, uint64(len(pcm)))
		panel.labels = append(panel.labels, id+" "+speaker)
		// Ask at both ends of each reader, including the last short window.
		switch i {
		case 0, 77, 78, 136:
			panel.suite.Cases = append(panel.suite.Cases, passageLocation(fmt.Sprintf("passage-%d", i), *row["text"], id, speaker))
		}
	}
	add("libri", pcm)
	const track = "LongSpeech_p1/wavs/part_00/001073.wav"
	raw := testcheck.Must(os.ReadFile(roots.Dataset("Marco_Longspeech", track)))(t)
	labels := testcheck.Must(os.ReadFile(roots.Dataset("Marco_Longspeech", "LongSpeechQA", "emotionQA", "test.jsonl")))(t)
	if artifact.SHA256Hex(raw) != "f05c25fdaf9b197cc24e08d03fed884137ef9f2c09c685a8d8d0183f50f1f6cb" || artifact.SHA256Hex(labels) != "fea08c28b8653ccb3be9af7971aaf3b8e9d043b332bc475edff89ab5c05d57a5" {
		t.Fatal("changed LongSpeechQA audio or label")
	}
	add("marco", decode(raw))
	for line := range bytes.Lines(labels) {
		var row struct {
			Messages []struct{ Role, Audio, Content string }
		}
		testcheck.NoError(t, json.Unmarshal(line, &row))
		if len(row.Messages) == 2 && row.Messages[0].Audio == track && row.Messages[0].Role == "user" && row.Messages[1].Role == "assistant" {
			panel.suite.Cases = append(panel.suite.Cases, recordingMood(row.Messages[0].Content, row.Messages[1].Content))
		}
	}
	if len(panel.suite.Cases) != 5 || len(panel.suite.Research) != 15 {
		t.Fatal("changed long recording coverage")
	}
	testcheck.Must(CompileGeneratedAnswer(panel.suite))(t)
	return panel
}

// Each saved ASR run is bound to one exact waveform. Local speaker numbers
// restart with each window. Match a word to the source interval containing
// its midpoint. The index holds no transcript, reference IDs or emotions.
func (p recordingPanel) heard(t *testing.T, roots dataroot.Roots) map[string]string {
	t.Helper()
	ctx := t.Context()
	saved := testcheck.Must(overgodb.OpenReadOnly(dataroot.ForBase(roots.References("research-long")).Store))(t)
	defer saved.Close()
	data := testcheck.Must(os.ReadFile(roots.References("research-long", "runs.json")))(t)
	if artifact.SHA256Hex(data) != "f6430a20002a73ff9e9d3611dc21b3728a73b31cd93b9706433f397abe26769d" {
		t.Fatal("changed alignment run list")
	}
	runs := map[artifact.ID]artifact.ID{}
	testcheck.NoError(t, json.Unmarshal(data, &runs))
	if len(runs) != len(p.suite.Research) {
		t.Fatal("missing recognitions")
	}
	store := overgodbtest.Open(t, t.TempDir())
	var files []artifact.Descriptor
	for _, doc := range p.suite.Research {
		files = append(files, artifact.Descriptor{ID: doc.Media, Size: 44 + 2*doc.Samples})
	}
	testcheck.Must(artifact.CommitBatch(ctx, store, artifact.Batch{Key: "recordings", Artifacts: files}))(t)
	search := testcheck.Must(curation.SearchDocuments(ctx, store, curation.SearchRequest{Documents: p.suite.Research, Queries: []string{"spoken"}}))(t)
	var expected int
	heard := func(ctx context.Context, _ artifact.Reader, run, file artifact.ID, n uint64) ([]recipecontract.AttributedWord, error) {
		words, err := speechactivity.RequireHeardWords(ctx, saved, run, file, n)
		expected = len(words)
		return words, err
	}
	protocol := agenttool.ResearchProtocol{Corpus: search.Corpus, Index: search.Index, Context: 1 << 20, Prompt: 2048, Answer: 24, Calls: len(files), Listen: runs}
	executor, manuals, err := agenttool.NewResearchTools(ctx, store, protocol, listenWindow, heard)
	testcheck.NoError(t, err)
	var listen agenttool.Manual
	for _, m := range manuals {
		if m.Name == "listen" {
			listen = m
		}
	}
	var libri, marco strings.Builder
	counts := map[string]int{}
	for _, doc := range p.suite.Research {
		url := "local://" + search.Sources[doc.Name][0].Revision.DigestHex()
		args := fmt.Appendf(nil, `{"url":%q,"start_sample":0,"end_sample":%d}`, url, doc.Samples)
		result := testcheck.Must(executor.Invoke(ctx, listen, args))(t)
		var words []struct {
			Word     recipecontract.AlignedText
			Speakers []int
		}
		testcheck.NoError(t, json.Unmarshal(result, &words))
		if len(words) != expected {
			t.Fatalf("truncated listen %s: %d/%d", doc.Name, len(words), expected)
		}
		group, _, _ := strings.Cut(doc.Name, "/")
		counts[group] += len(words)
		last := ""
		for _, w := range words {
			label := fmt.Sprint(doc.Name, w.Speakers)
			out := &marco
			if group == "libri" {
				out = &libri
				mid := p.offsets[doc.Name] + (w.Word.Span.Start+w.Word.Span.End)/2
				i, _ := slices.BinarySearch(p.ends, mid+1)
				label = p.labels[i] + " " + label
			}
			if last != label {
				fmt.Fprintf(out, "\n%s:", label)
				last = label
			}
			fmt.Fprint(out, " ", w.Word.Text)
		}
		t.Logf("%s %d words", doc.Name, len(words))
	}
	if counts["libri"] != 2798 || counts["marco"] != 1813 {
		t.Fatal("changed recognition coverage", counts)
	}
	return map[string]string{"libri": libri.String(), "marco": marco.String()}
}

func TestResearchLongRecordingControls(t *testing.T) {
	t.Parallel()
	// Serial. Independent sampler seeds on one resident worker.
	roots := testcheck.Must(dataroot.Resolve())(t)
	panel := longRecordings(t, roots)
	evidence := panel.heard(t, roots)
	loaded := testcheck.Must(servingtest.ResolveActiveGGUFWithPolicy(t, modeltest.Directory(t, "Qwen3.5-4B"), recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyDeviceNative))(t)
	defer loaded.Close()
	r := testcheck.Must(inference.OpenWithProgram(t.Context(), &loaded, inference.OpenOptions{}))(t)
	defer r.Close()
	t.Log("worker", r.ModelID(), "policy", r.RuntimePolicy().ID)
	// The smallest number of clean draws giving an upper bound below 10%.
	runs := int(math.Ceil(math.Log(falseGain) / math.Log(0.9)))
	for i, q := range panel.suite.Cases {
		draw := func(text string, seed int) string {
			chat := testcheck.Must(r.FormatChatWithOptions([]modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: text}}, modelapi.ChatFormatOptions{AddGenerationPrompt: true}))(t)
			ids := testcheck.Must(r.TokenizeText(chat, true, true))(t)
			cfg := r.RuntimePolicy().Serving.Sampling.Config()
			cfg.Seed = int64(i*(runs+1) + seed + 1)
			sampler := testcheck.Must(sampling.New(cfg))(t)
			got, _, err := r.Generate(t.Context(), "", modelapi.GenerateOptions{PromptTokenIDs: ids, PlainDecode: true, Sampler: sampler, MaxNewTokens: q.MaxTokens})
			testcheck.NoError(t, err)
			if len(got) <= len(ids) || len(got) > len(ids)+q.MaxTokens {
				t.Fatal("bad generation", q.Name)
			}
			answer := got[len(ids):]
			if r.Vocab().IsEOG(answer[len(answer)-1]) {
				answer = answer[:len(answer)-1]
			}
			raw := testcheck.Must(r.Vocab().Decode(answer, true))(t)
			return testcheck.Must(r.ParseChatOutput(raw, nil))(t).Content
		}
		keep, upper := recordingScreen(q, runs, draw)
		if !keep {
			t.Log("excluded without tools", q.Name)
			continue
		}
		response := draw("Automatic speaker-attributed transcript:\n"+evidence[q.Group]+"\n"+q.Prompt, runs)
		_, ok := q.Score(response, recordingTransforms)
		t.Logf("%s clean draws %d upper %g response %q match=%t", q.Name, runs, upper, response, ok)
	}
}
