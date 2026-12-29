//go:build modeltest

package main

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/checked"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/latentmusic"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/servingattempt"
	"overgo/internal/servingtest/activated"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// These are development references. A recognizer can test the requested
// words against the other track, but cannot certify the absence of vocals.
func TestACEStepScorecardQualityAndSpeed(t *testing.T) {
	// Serial: each pair must start with its own empty resident session.
	if _, ok := any(new(latentmusic.Generator)).(interface{ PeakDeviceBytes() (uint64, error) }); !ok {
		t.Fatal("music sessions do not report their device peak")
	}
	ctx := t.Context()
	live := testcheck.Must(dataroot.Resolve())(t)
	data := testcheck.Must(os.ReadFile(filepath.Join(live.References("ace-step-2e59c9d0"), "cases.json")))(t)
	if artifact.SHA256Hex(data) != "75d35b8b3cebd7237b5bf00d4b02895c69ce9e3cd849474f703ef305ca534deb" {
		t.Fatal("changed music controls")
	}
	var cases []struct {
		Name string
		Seed int64
		latentmusic.Blueprint
	}
	testcheck.NoError(t, strictjson.DecodeBytes(data, &cases))
	_, store := activated.Root(t)
	path := live.ResolveModelPath("Ace-Step1.5")
	def := activated.Capability(t, store, path, recipe.TaskAudioGeneration)
	selected := testcheck.Must(modelrecipe.ResolveActiveExecution(ctx, store, def.Model, def.Task, modelrecipe.SessionWarm))(t)
	execute := mediacapability.Catalog()[def.Task].Execute
	release := func() { testcheck.Must(capabilityruntime.ReleaseIdleSessions(ctx))(t) }
	defer release()
	type take struct {
		duration int
		name     string
		mono     []float32
	}
	var takes []take
	for _, seconds := range []int{30, 60} {
		for _, c := range cases {
			release()
			r := map[string]any{
				"caption": c.Caption, "duration": seconds, "seed": c.Seed, "schedule": latentmusic.Turbo,
				"bpm": c.BPM, "keyscale": c.KeyScale, "timesignature": c.TimeSignature, "planner": "sampled",
			}
			if c.Name == "instrumental" {
				r["instrumental"] = true
			} else {
				r["vocal_language"], r["lyrics"] = c.Language, c.Lyrics
			}
			raw := string(testcheck.Must(json.Marshal(r))(t))
			var first artifact.ID
			for _, temperature := range []string{"cold", "warm"} {
				fresh := capabilityruntime.FreshRun(ctx)
				start := time.Now()
				out, err := execute(fresh, store, path, selected, raw)
				elapsed := time.Since(start)
				m, _ := out.(capabilityruntime.Measured)
				t.Logf("%ds %s %s first-output=%s load-time=%s peak-device-memory=%d run=%s error=%v", seconds, c.Name, temperature, elapsed, m.Load, m.PeakDeviceBytes, m.Run, err)
				_, recordErr := servingattempt.RecordWholeOutput(ctx, store, servingattempt.WholeOutput{
					Model: def.Model, Recipe: def.ID, Task: def.Task, Run: m.Run, Started: start, Wall: elapsed, Load: m.Load,
					PeakDeviceBytes: m.PeakDeviceBytes, PeakMeasured: m.PeakMeasured, Cause: err,
				})
				testcheck.NoError(t, err)
				testcheck.NoError(t, recordErr)
				if !m.Run.Valid() || len(m.Phases) == 0 || !m.PeakMeasured || m.PeakDeviceBytes == 0 || (m.Load > 0) != (temperature == "cold") {
					t.Fatalf("expected a measured %s synthesis, phases %v, meter %s", temperature, m.Phases, m.PeakUnread)
				}
				wav := testcheck.Must(mediacapability.OutputContent(capabilityruntime.Unwrap(out)))(t)
				if temperature == "cold" {
					first = wav.Descriptor.ID
					takes = append(takes, take{seconds, c.Name, musicChannels(t, wav, seconds)})
				} else if first != wav.Descriptor.ID {
					t.Fatalf("resident synthesis changed %s to %s", first, wav.Descriptor.ID)
				}
			}
		}
	}
	release()
	card := testcheck.Must(scorecard.Build(ctx, store))(t)
	var cells map[metric.Name]scorecard.Cell
	for _, row := range card.Rows {
		if row.Recipe == def.ID {
			cells = row.Cells
		}
	}
	for _, name := range []metric.Name{metric.FirstOutput, metric.Load, metric.PeakMemory, metric.Failures} {
		cell, ok := cells[name]
		if !ok || !cell.Measured() || (cell.Value > 0) != (name != metric.Failures) {
			t.Errorf("music scorecard %s: %v %g %s", name, ok, cell.Value, cell.Reason)
		}
	}
	if n := cells[metric.Failures].Attempts; n != 2*len(takes) {
		t.Errorf("counted %d attempts for %d pairs", n, len(takes))
	}
	if !cells[metric.Throughput].NotApplicable || cells[metric.Quality].Measured() {
		t.Error("a whole recording is neither token throughput nor held-out quality")
	}
	lyrics := strings.NewReplacer("[Verse]", "", "[Chorus]", "").Replace(cases[0].Lyrics)
	for _, name := range []string{"granite-speech-5.0-470m-turboctc", "nemotron-3.5-asr-streaming-0.6b"} {
		t.Run(name, func(t *testing.T) {
			path := live.ResolveModelPath(name)
			id := testcheck.Must(mediacapability.RecognizerRecipe(path))(t)
			judge := testcheck.Must(mediacapability.OpenRecognizer(ctx, path, speechJudgeMemoryBytes))(t)
			defer func() { testcheck.NoError(t, judge.Close()) }()
			testcheck.NoError(t, judge.BindDevice(ctx, 0))
			t.Log(name, id)
			vocal := make(map[int]int)
			for _, take := range takes {
				heard := testcheck.Must(listenToTake(ctx, judge, take.mono, 48000))(t)
				edits, words := evaluation.SpokenWords(lyrics, heard)
				t.Logf("%ds %s lyric edits %d/%d, heard %q", take.duration, take.name, edits, words, heard)
				// The pinned vocal precedes its control. Require the words to
				// match better than both silence and the same-length instrumental.
				if take.name == "vocal" {
					vocal[take.duration] = edits
				} else if vocal[take.duration] >= min(words, edits) {
					t.Errorf("%ds vocal indistinguishable from controls by lyric edits", take.duration)
				}
			}
		})
	}
}

func musicChannels(t *testing.T, wav artifact.Content, seconds int) []float32 {
	t.Helper()
	const rate = 48000
	frames := seconds * rate
	audio, _, err := media.DecodeAudio(t.Context(), wav.Data, uint64(2*frames))
	testcheck.NoError(t, err)
	if audio.Format.SampleRate != rate || audio.Format.Channels != 2 || len(audio.Samples) != 2*frames || !checked.AllFinite32(audio.Samples) {
		t.Fatal("expected complete finite 48 kHz stereo", audio.Format, len(audio.Samples))
	}
	var sum, squares [2]float64
	var rails [2]int
	low, high := media.StoredPCM16(-1), media.StoredPCM16(1)
	mono := make([]float32, frames)
	for i, s := range audio.Samples {
		sum[i%2] += float64(s)
		squares[i%2] += float64(s) * float64(s)
		if s == low || s == high {
			rails[i%2]++
		}
		mono[i/2] += s / 2
	}
	for ch := range sum {
		mean := sum[ch] / float64(frames)
		rms := math.Sqrt(max(0, squares[ch]/float64(frames)-mean*mean))
		t.Logf("%s channel %d AC RMS=%g, PCM16 extrema=%d/%d", wav.Descriptor.ID, ch, rms, rails[ch], frames)
		// A constant decoder offset survives PCM encoding. Require signal
		// above one PCM16 quantization step after removing the offset.
		if rms <= float64(1-high) || rails[ch] != 0 {
			t.Errorf("silent or full-scale music channel %d", ch)
		}
	}
	return mono
}
