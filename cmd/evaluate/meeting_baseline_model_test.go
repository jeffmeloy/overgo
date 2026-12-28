//go:build modeltest

package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"strings"
	"testing"
	"time"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/evaluation/researchtest"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipecontract"
	"overgo/internal/server"
	"overgo/internal/speechactivity"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

var meetingModels = []string{"Qwen3.5-4B", "DR-Tulu2-4B", "NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_0.gguf"}

type meetingDraw struct {
	Model, Recipe, Policy artifact.ID
	Name                  string
	Arm                   researchtest.MeetingArm
	Request, Prompt       string
	Seed                  int64
	Input                 int
	Output                []tokenizer.TokenID
	Answer                string
	Wall                  time.Duration
}

func meetingSeed(model string, arm researchtest.MeetingArm, name string) int64 {
	digest := sha256.Sum256(fmt.Appendf(nil, "AMI/v1/%s/%d/%s", model, arm, name))
	return int64(binary.BigEndian.Uint64(digest[:]))
}

type meetingInputs struct {
	suite       evaluation.GeneratedAnswerSuite
	text, audio map[string]string
}

// Hold retrieval fixed. The question supplies the locator and sample
// range. Only the recording arm receives recognized words. No reference
// word or human speaker label enters either tool.
func prepareMeetings(t *testing.T, recordings artifact.Reader, runs map[artifact.ID]artifact.ID) meetingInputs {
	t.Helper()
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	policy := testcheck.Must(server.LoadTranscriptionPolicy(roots.File(dataroot.TranscriptionPolicy)))(t)
	store := overgodbtest.Open(t, t.TempDir())
	docs := map[string]dataset.SearchDocument{}
	var names []string
	suite, counts := researchtest.MeetingAudio(t, roots, policy.Inspection, 8, func(doc dataset.SearchDocument, wave []byte) {
		testcheck.Must(artifact.CommitBatch(ctx, store, artifact.Batch{Key: doc.Name, Artifacts: []artifact.Descriptor{{ID: doc.Media, Size: uint64(len(wave))}}}))(t)
		docs[doc.Name] = doc
		names = append(names, doc.Name)
	})
	if counts.Questions != 306 || counts.Selected != 6 || len(docs) != 160 || runs != nil && len(runs) != len(docs) {
		t.Fatalf("unexpected meeting panel %+v", counts)
	}
	search := testcheck.Must(curation.SearchDocuments(ctx, store, curation.SearchRequest{Documents: suite.Research, Queries: names}))(t)
	p := agenttool.ResearchProtocol{Corpus: search.Corpus, Index: search.Index, Context: 8192, Prompt: 2048, Answer: 8, Calls: 2}
	inputs := meetingInputs{suite: suite, text: map[string]string{}, audio: map[string]string{}}
	heard := func(ctx context.Context, _ artifact.Reader, run, media artifact.ID, samples uint64) ([]recipecontract.AttributedWord, error) {
		return speechactivity.RequireHeardWords(ctx, recordings, run, media, samples)
	}
	for _, q := range suite.Cases {
		var name string
		var start, end uint64
		_, err := fmt.Sscanf(q.Prompt, "Listen to %s from sample %d to %d", &name, &start, &end)
		testcheck.NoError(t, err)
		doc, ok := docs[name]
		if !ok || start >= end || end > doc.Samples {
			t.Fatal(q.Name)
		}
		url := "local://" + search.Sources[name][0].Revision.DigestHex()
		if runs != nil {
			run := runs[doc.Media]
			if run.Kind() != artifact.KindRun {
				t.Fatal("missing recording", name)
			}
			p.Listen = map[artifact.ID]artifact.ID{doc.Media: run}
		}
		e, manuals, err := agenttool.NewResearchTools(ctx, store, p, policy.Inspection.MaximumSamples, heard)
		testcheck.NoError(t, err)
		call := func(tool, args string, dst any) {
			for _, m := range manuals {
				if m.Name == tool {
					raw := testcheck.Must(e.Invoke(ctx, m, json.RawMessage(args)))(t)
					testcheck.NoError(t, json.Unmarshal(raw, dst))
					return
				}
			}
			t.Fatal("missing tool", tool)
		}
		var passage []struct{ Text string }
		call("webterminal", fmt.Sprintf(`{"command":"browse %s | head -n 1"}`, url), &passage)
		if len(passage) != 1 || passage[0].Text == "" {
			t.Fatal("missing text result", q.Name)
		}
		inputs.text[q.Name] = passage[0].Text
		if runs != nil {
			var words []struct{ Word recipecontract.AlignedText }
			call("listen", fmt.Sprintf(`{"url":"%s","start_sample":%d,"end_sample":%d}`, url, start, end), &words)
			var text []string
			for _, w := range words {
				text = append(text, w.Word.Text)
			}
			inputs.audio[q.Name] = strings.Join(text, " ")
		}
	}
	t.Log("meeting corpus", search.Corpus, search.Index)
	return inputs
}

func (m meetingInputs) request(arm researchtest.MeetingArm, name, prompt string) string {
	var evidence string
	if arm != researchtest.NoTools {
		evidence = "Meeting notes:\n" + m.text[name] + "\n"
	}
	if arm == researchtest.RecordingJudge {
		evidence += "Automatic transcript of the requested interval:\n" + m.audio[name] + "\n"
	}
	return evidence + prompt
}

type meetingEvidence struct {
	Runs  map[artifact.ID]artifact.ID
	Draws []meetingDraw
}

func (inputs meetingInputs) replay(t *testing.T, draws []meetingDraw) researchtest.MeetingRun {
	type key struct {
		model string
		arm   researchtest.MeetingArm
		name  string
	}
	byKey := map[key]meetingDraw{}
	seeds := map[int64]bool{}
	if len(draws) < len(meetingModels)*len(inputs.suite.Cases)*2 {
		t.Fatal("incomplete screens")
	}
	// Bind observations independently of their position in the capture.
	type binding struct{ name, recipe, policy string }
	models := map[string]binding{
		"model:sha256:731de849206bdc40565de1b8f596c0a4f581e92f2e6711eb542dbe97e8336256": {meetingModels[0], "recipe:sha256:4a604ca8da102c0cf99719995f32558dcdf48ca3f2965219a2367b1c3ca2836d", "profile:sha256:81e264d664763c2d4e6036c5beb598477a1519ffbbf92a69eb08b3d69df3c157"},
		"model:sha256:f2d277126a3bebf79c72443a76d80526102e4a45fde8aead85526a91751a0478": {meetingModels[1], "recipe:sha256:bff55196b4d616866af1aa42c616d3c96b6f339c3e5be70e4f9bc0db2c8eba99", "profile:sha256:e94e6384c7b69a8e9d1ff697221c5ed012cbaed0cb451fb0b1304e8a43be81ea"},
		"model:sha256:3537f85258a7002edb68859604c1319cb4bf33731f0080ebbd0853ffa1bdbd0b": {meetingModels[2], "recipe:sha256:9fa6873047db06b9b8858d62d3a15ddacd79b0eed76aa8fbfbfe11ebfbac2c32", "profile:sha256:c621009eece712868b94ee838d97bed7ee69a8728f57a45906deec7d7e7eb421"},
	}
	for _, d := range draws {
		pin, ok := models[d.Model.String()]
		k := key{pin.name, d.Arm, d.Name}
		if !ok || d.Recipe.String() != pin.recipe || d.Policy.String() != pin.policy || d.Seed != meetingSeed(pin.name, d.Arm, d.Name) || seeds[d.Seed] || byKey[k].Name != "" {
			t.Fatal("missing, repeated or mismatched meeting draw", k)
		}
		if d.Input < 1 || d.Input > 2048 || len(d.Output) < 1 || len(d.Output) > 8 || d.Wall <= 0 || !artifact.ValidHexDigest(d.Prompt) {
			t.Fatal("invalid meeting measurement", k)
		}
		byKey[k] = d
		seeds[d.Seed] = true
	}
	t.Cleanup(func() {
		if len(byKey) != 0 {
			t.Errorf("%d unused meeting draws", len(byKey))
		}
	})
	return func(model string, arm researchtest.MeetingArm, name, prompt string) (string, evaluation.ArmAttempt, error) {
		k := key{model, arm, name}
		d, ok := byKey[k]
		if !ok || d.Request != artifact.SHA256Hex([]byte(inputs.request(arm, name, prompt))) {
			return "", evaluation.ArmAttempt{}, fmt.Errorf("missing or changed request %v", k)
		}
		delete(byKey, k)
		calls := 1
		switch arm {
		case researchtest.NoTools:
			calls = 0
		case researchtest.RecordingJudge:
			calls = 2
		}
		return d.Answer, evaluation.ArmAttempt{OutputTokens: len(d.Output), Card: d.Wall, ToolCalls: calls}, nil
	}
}

// Use the original recognized words. One rejected 30-second CTC decode
// (ES2004a/15, invalid UTF-8) used 20-second windows on the same audio.
// The failed run remains in this store and earns no credit.
func readMeetingInputs(t *testing.T, runs map[artifact.ID]artifact.ID) meetingInputs {
	roots := testcheck.Must(dataroot.Resolve())(t)
	store := testcheck.Must(overgodb.OpenReadOnly(dataroot.ForBase(roots.References("ami-meetings")).Store))(t)
	defer store.Close()
	return prepareMeetings(t, store, runs)
}

// Replay all independent screens before scoring any judged draw. Each
// model used its published sampling policy without a draft. The tools
// were called by the harness, so this measures access to speech evidence,
// not the ability to decide when to invoke a tool.
func TestResearchBaselineOnMeetingTasks(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	raw := testcheck.Must(os.ReadFile(roots.References("ami-meetings", "panel.json")))(t)
	if artifact.SHA256Hex(raw) != "f0bbd7fdbcf0055b135d4f3c348496dd6a19afd794313d9c602e39f9c0a08485" {
		t.Fatal("changed AMI evidence")
	}
	var evidence meetingEvidence
	testcheck.NoError(t, json.Unmarshal(raw, &evidence))
	inputs := readMeetingInputs(t, evidence.Runs)
	panel := testcheck.Must(researchtest.Meetings(inputs.suite, meetingModels, inputs.replay(t, evidence.Draws)))(t)
	groups := map[string]int{}
	for _, q := range panel.Cases {
		groups[q.Group]++
	}
	want := map[string]int{"ES2004a": 37, "ES2004b": 48, "ES2014a": 30, "ES2014b": 65, "IS1009a": 21, "IS1009b": 49}
	if panel.Excluded != 56 || len(panel.Cases) != 250 || !maps.Equal(groups, want) {
		t.Fatalf("changed screens, retained %d questions across %v", len(panel.Cases), groups)
	}
	t.Logf("excluded %d retained %d by meeting %v", panel.Excluded, len(panel.Cases), groups)
	// Independently scored against the original long-recording labels.
	// In all three comparisons only the observed signs among the 64
	// possible meeting flips attained the observed total.
	type result struct {
		text, recording    int
		wins, losses, ties uint64
	}
	expected := []result{{5, 83, 80, 2, 168}, {4, 89, 86, 1, 163}, {0, 76, 76, 0, 174}}
	for i, model := range meetingModels {
		r, ok := panel.Readings[model]
		if !ok || r.Power.Pairs != len(groups) || r.Power.Wins != 6 || r.Reference.Attempts != len(panel.Cases) || r.Candidate.Attempts != len(panel.Cases) {
			t.Fatal("incomplete judged arms", model)
		}
		if r.Reference.ToolCalls != len(panel.Cases) || r.Candidate.ToolCalls != 2*len(panel.Cases) || r.Wins+r.Losses+r.Ties != uint64(len(panel.Cases)) {
			t.Fatal("inconsistent evidence budget", model)
		}
		got := result{r.Reference.Solved, r.Candidate.Solved, r.Wins, r.Losses, r.Ties}
		if got != expected[i] || r.GainTail != 1.0/64 || r.Verdict != "gain" {
			t.Errorf("%s replay %+v tail %g verdict %s", model, got, r.GainTail, r.Verdict)
		}
		t.Logf("%s %+v", model, r)
	}
}
