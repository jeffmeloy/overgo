//go:build modeltest

package main

import (
	"encoding/json"
	"errors"
	"math"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/audioparity"
	"overgo/internal/bookstudio"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/jsonfile"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/speechactivity"
	"overgo/internal/speechrecognition"
	"overgo/internal/speechrecognitiontest"
	"overgo/internal/testcheck"
)

// TestTakeRecognizerInsertionControl uses the two original performances
// in checkShiftedWhisper. Their guides contain the same after-card.wav
// (TestDrama3AgainstLlama) displaced by 30 frames. This measures shift error on paired
// exact words, not absolute phoneme boundaries or held-out accuracy.
func TestTakeRecognizerInsertionControl(t *testing.T) {
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video")
	private, store := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	model := testcheck.Must(artifact.ParseID("model:sha256:1712f360981e18b30efad1e17611d16066549b820da88c0eb7c7b6f6ad39c098"))(t)
	path := overgodbtest.StageModel(t, private, speechrecognitiontest.ModelDirectory(t, model))
	var config struct {
		ModelType string `json:"model_type"`
	}
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(path, "config.json"), &config))
	spec, ok, err := audioparity.RecognizerSpecFor(config.ModelType)
	testcheck.NoError(t, err)
	if !ok || len(spec.Transducer) != 0 {
		t.Fatal("expected the reviewed CTC recognizer")
	}
	var encoder speechrecognition.Declaration
	testcheck.NoError(t, json.Unmarshal(spec.Execution, &encoder))
	profile := testcheck.Must(speechrecognition.NewExecutionProfile(speechrecognition.ExecutionProfile{
		Frontend: spec.Frontend, Grouping: spec.Grouping, Encoder: encoder, BlankToken: spec.Blank, Language: "en",
	}))(t)
	base := speechrecognitiontest.PublishModel(t, store, path, profile)
	if base.Model != model {
		t.Fatal("recognizer weights changed", base.Model)
	}
	timing := testcheck.Must(speechrecognition.NewAlignmentProfile(speechrecognition.AlignmentProfile{
		FrameMapping: "pooled-hop-cells", WordMapping: "whitespace-token-spans", BlankBoundary: "excluded", Confidence: "geometric-mean-target-probability",
	}))(t)
	testcheck.Must(artifact.CommitBatch(ctx, store, testcheck.Must(timing.Batch("take/timing"))(t)))(t)
	definition := testcheck.Must(modelrecipe.AlignmentDefinition(base, timing.ID))(t)
	_, _, err = modelrecipe.PublishCandidate(ctx, store, "take/recipe", definition)
	testcheck.NoError(t, err)
	env := testcheck.Must(runrecord.CurrentEnvironment("cpu", "go-host"))(t)
	testcheck.NoError(t, env.Publish(ctx, store, "take"))
	session := testcheck.Must(speechrecognition.LoadSession(ctx, store, definition.ID, speechJudgeMemoryBytes))(t)
	defer session.Close()
	lease := testcheck.Must(session.Lease(ctx))(t)
	defer lease.Release()
	rate := spec.Frontend.SampleRate
	t.Logf("CPU %s model=%s recipe=%s rate=%d", env.ID, model, definition.ID, rate)
	decode := func(name, pin string) []float32 {
		t.Helper()
		file := filepath.Join(dir, name, "clip.mp4")
		pinShotFixtures(t, map[string]string{file: pin})
		raw := chainDecode(t, file, "-vn", "-ac", "1", "-ar", strconv.Itoa(rate), "-f", "f32le")
		return testcheck.Must(media.DecodeFloat32LE(raw))(t)
	}
	recognize := func(name string, pcm []float32) (bookstudio.TakeSpeech, error) {
		t.Helper()
		wav := testcheck.Must(media.EncodeWAVPCM16(pcm, rate))(t)
		content := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "audio/wav", Schema: "overgo/attachment/v1"}.ContentBytes(wav))(t)
		testcheck.Must(artifact.CommitBatch(ctx, store, artifact.Batch{Key: "take/audio/" + name, Contents: []artifact.Content{content}}))(t)
		source := content.Descriptor.ID
		policy := dataset.AudioInspectionPolicy{MaximumSamples: uint64(len(pcm)), MaximumEncodedBytes: uint64(len(wav)), ClipThreshold: 1,
			Admission: recipecontract.AudioAdmissionPolicy{MinimumChannels: 1, MaximumChannels: 1, MaximumAbsoluteDCOffset: 1}}
		// Leave room for the pooled-hop rounding in timingLogits even
		// when AAC adds a partial final frame. Admission is still exact.
		request := speechactivity.AlignmentRequest{Span: recipecontract.SampleSpan{End: policy.MaximumSamples},
			Timing: speechactivity.WordTiming{WindowSamples: len(pcm) + rate}}
		// Never supply the dialogue to the recognizer or its aligner.
		out, run, err := lease.Align(ctx, wav, dataset.AudioPayloadOrigin{Container: source}, policy, request,
			recipecontract.SpeechRunBinding{Key: "take/read/" + name, CodeCommit: runrecord.RunningCommit(), Environment: env.ID})
		if err != nil {
			return bookstudio.TakeSpeech{}, err
		}
		transcript := testcheck.Must(recipecontract.RequireTranscription(ctx, store, out.Transcription))(t)
		words := testcheck.Must(speechactivity.SavedWordTimes(ctx, store, source, policy.MaximumSamples, transcript.Text))(t)
		if run.Recipe != definition.ID || out.Source.Audio != source || !slices.Equal(words, out.Items) || len(words) == 0 {
			t.Fatal("missing whole-take unconditioned word times", name)
		}
		return bookstudio.TakeSpeech{Text: transcript.Text, Words: words, Samples: policy.MaximumSamples}, nil
	}
	const line = "Nobody had lit the lamp for thirty years."
	script := []string{line}
	originals := [][]float32{
		decode("studio-whisper-30f98825e/early", "a4ff4d41b16c7d9e40a4baebf0affb0546c114ee639e85c027be3f9c98efe6e4"),
		decode("studio-whisper-30f98825e/late", "2fd16ceb1803fc705b79d67bcaf741e9da8012066338cb450e1cc714c23ac02e"),
	}
	var inserted, reference, alarms, unknown int
	var pairs [2]map[int]recipecontract.SampleSpan
	for i, name := range []string{"early", "late"} {
		read, err := recognize(name, originals[i])
		if err != nil {
			t.Errorf("unchanged %s unknown: %v", name, err)
			unknown++
			continue
		}
		score := read.Compare(script)
		matched := len(score.Matches) - score.Deleted - score.Substituted
		if matched+score.Substituted+len(score.Inserted) != len(read.Words) || len(score.Matches) != len(strings.Fields(line)) {
			t.Fatalf("incomplete word accounting %+v: %q", score, read.Text)
		}
		inserted += len(score.Inserted)
		reference += len(score.Matches)
		if len(score.Found) > 0 {
			alarms++
		}
		pairs[i] = map[int]recipecontract.SampleSpan{}
		for j, k := range score.Matches {
			if k >= 0 && strings.EqualFold(strings.TrimSuffix(strings.Fields(line)[j], "."), read.Words[k].Text) {
				pairs[i][j] = read.Words[k].Span
			}
		}
		t.Logf("unchanged %s heard=%q matched=%d deleted=%d substituted=%d inserted=%q times=%v", name, read.Text, matched, score.Deleted, score.Substituted, score.Inserted, read.Words)
	}
	var endpoints int
	var sum, worst float64
	for i, a := range pairs[0] {
		b, ok := pairs[1][i]
		if !ok {
			continue
		}
		for _, d := range []int64{int64(b.Start) - int64(a.Start), int64(b.End) - int64(a.End)} {
			ms := math.Abs(float64(d)*1000/float64(rate) - 30*1000.0/inesFPS)
			endpoints++
			sum += ms
			worst = max(worst, ms)
		}
	}
	t.Logf("unchanged insertions=%d/%d reference words, false alarms=%d/%d readable takes, unknown=%d/%d", inserted, reference, alarms, len(originals)-unknown, unknown, len(originals))
	if endpoints == 0 {
		t.Error("no paired word timestamps to measure")
	} else {
		t.Logf("absolute error against 1250 ms displacement on %d paired endpoints: mean %.2f ms max %.2f ms", endpoints, sum/float64(endpoints), worst)
	}

	// Digital silence is independently known and refused by ASR admission.
	quiet := decode("studio-neutral-5b8dbf9ac/silent", "28bb104813bde3005e15ece95b758e1d8c815dec20dd78e8d54cbe1a8fdac911")
	if len(quiet) == 0 || slices.ContainsFunc(quiet, func(x float32) bool { return x != 0 }) {
		t.Fatal("silent control changed")
	}
	if _, err := recognize("silent", quiet); !errors.Is(err, speechrecognition.ErrAudioAdmissionRefused) {
		t.Fatalf("digital silence admission: %v", err)
	}
	silent := bookstudio.TakeSpeech{Samples: uint64(len(quiet)), Activity: []recipecontract.SampleSpan{}}
	missing := silent.Compare(script).Found
	if len(silent.Compare(nil).Found) != 0 || len(missing) != 1 || missing[0].Code != "missing_speech" {
		t.Fatal("silence misclassified")
	}
	t.Log("digital silence: 0/1 false alarms, 1/1 missing dialogue, excluded from ASR")
	repeated, err := recognize("repeat", slices.Concat(originals[0], originals[0]))
	if err != nil {
		t.Fatalf("repeat control unknown=1/1: %v", err)
	}
	for _, control := range []struct {
		name  string
		lines []string
		want  string
	}{
		{"extra line", script, "extra_words"}, {"both lines", []string{line, line}, ""}, {"no dialogue", nil, "unexpected_speech"},
	} {
		score := repeated.Compare(control.lines)
		miss := control.want != "" && !slices.ContainsFunc(score.Found, func(f bookstudio.Finding) bool { return f.Code == control.want })
		falseAlarm := control.want == "" && len(score.Found) > 0
		t.Logf("%s control heard=%q insertions=%d reference=%d findings=%v missed=%t false_alarm=%t unknown=0/1", control.name, repeated.Text, len(score.Inserted), len(score.Matches), score.Found, miss, falseAlarm)
	}
}
