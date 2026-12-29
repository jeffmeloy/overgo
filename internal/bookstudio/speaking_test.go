package bookstudio

import (
	"bytes"
	"crypto/sha256"
	"encoding/csv"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// Offscreen stems under bookstudio, keyed by project and stem ID. v8..11
// are dcc_v*_validation/master.json (v8 under project/), v14 is
// dcc_v14_painterly/master_rebuild_2/proj-20261224-055534-625f5d/project.json.
// Its 17 WAVs match v12 and master_rebuild byte for byte. resume, v3b and
// v11q are monkeys_paw_v14/writer/proofread projects 074247-50987c,
// 143447-da01a7 and 042807-39dfe1. Omit v3b's exact copy of resume stem 1.
// Line SHA256 covers lowercase letters and digits joined by single spaces
// between runs. Keep only the word count and the figures, including AM.
// media.DecodeAudio: mono 44100 Hz. Count exact zero samples at either
// end and separately 10 ms windows below -50 dBFS RMS inwards from each
// edge. Every project duration matched whole PCM within rounding. Quiet
// travels with the recording. The mixer's offset and tail are separate.
type voiceStem struct {
	project, voice, line, figures string
	words, expanded               int
	seconds                       float64
}

// Compare the writer and the fit at the stored recordings' sample rate.
const stemSampleRate = 44100

func storedStems(t *testing.T) []voiceStem {
	data := testcheck.Must(os.ReadFile("testdata/voice_stems.csv"))(t)
	if fmt.Sprintf("%x", sha256.Sum256(data)) != "1ac02003d267d6461a65f5bc713dfd7efac7e2344c0d2d835875ac6f152c8269" {
		t.Fatal("stored stem measurements changed")
	}
	rows := testcheck.Must(csv.NewReader(bytes.NewReader(data)).ReadAll())(t)[1:]
	// Two different v8 lines claim the same audio. Neither is a labelled observation.
	copies := map[string]int{}
	for _, r := range rows {
		copies[r[11]]++
	}
	var stems []voiceStem
	var quiet []int
	zeros, slow := 0, 0
	for _, r := range rows {
		n := func(i int) int { return testcheck.Must(strconv.Atoi(r[i]))(t) }
		zeros = max(zeros, n(6)+n(7))
		quiet = append(quiet, n(8)+n(9))
		seconds := float64(n(5)) / stemSampleRate
		if float64(n(3))/seconds < limitsNow().NarratedWordsPerSecond.Value*limitsNow().WordsAskedFor.Value {
			slow++
		}
		if copies[r[11]] != 1 {
			continue
		}
		// The English readings in the fixture are independent of the writer.
		extra := len(strings.Fields(r[12])) - len(strings.Fields(r[4]))
		stems = append(stems, voiceStem{r[0], r[2], r[10], r[4], n(3), n(3) + extra, seconds})
	}
	slices.Sort(quiet)
	if len(rows) != 133 || len(stems) != 131 || slow != 32 || zeros != 4 || quiet[len(quiet)/2] != 7056 {
		t.Fatalf("%d candidates, %d labelled, %d slow, max zero samples %d, median quiet %d", len(rows), len(stems), slow, zeros, quiet[len(quiet)/2])
	}
	return stems
}

// Fit seconds = offset + slope * words by least squares. A negative
// intercept would give short lines time back, so refit through zero.
type voiceFit struct{ n, x, y, xx, xy float64 }

func (f *voiceFit) add(s voiceStem) {
	x, y := float64(s.expanded), s.seconds
	f.n++
	f.x += x
	f.y += y
	f.xx += x * x
	f.xy += x * y
}

func (f voiceFit) estimate() (offset, rate float64) {
	slope := (f.n*f.xy - f.x*f.y) / (f.n*f.xx - f.x*f.x)
	offset = (f.y - slope*f.x) / f.n
	if offset < 0 {
		return 0, f.xx / f.xy
	}
	return offset, 1 / slope
}

type timingError struct {
	n, over, beyond, missed int
	absolute                float64
}

func (e *timingError) add(actual, predicted float64) {
	e.n++
	e.absolute += math.Abs(actual - predicted)
	if room := limitsNow().talkSeconds(); actual > room && predicted <= room {
		e.missed++
	}
	if actual > predicted {
		e.over++
	}
	if actual > predicted/limitsNow().WordsAskedFor.Value {
		e.beyond++
	}
}

func (e timingError) String() string {
	return fmt.Sprintf("%d lines, %.3fs MAE, %d over, %d over allowance, %d missed continuation overruns", e.n, e.absolute/float64(e.n), e.over, e.beyond, e.missed)
}

func TestVoiceSpeakingDurationMatchesStoredRecordings(t *testing.T) {
	t.Parallel()
	system := Voice{ID: "voice-system-ai", Profile: "Overly enthusiastic booming male game-show host announcer, slick and mockingly cheerful", Sample: "Welcome, Crawler! Welcome to Level One!"}
	s := Script{Voices: []Voice{system, {ID: "voice-narrator", Tells: true}, {ID: "voice-broadcast-announcer"}}}
	pieces := func(v, line string) []piece {
		o := outliner{script: &s, talk: map[int][]Talk{1: {{Voice: v, Line: line}}}}
		return o.pieces(stretch{paragraphs: []Paragraph{{Number: 1, Text: line}}}, false)
	}
	// Only v10 and v11 share the v14 system reference WAV
	// bc21619ce71b0f497f4c3916a1a16c4fe6d8e115f4d519acc31c165fabf32a19.
	// v8/9 have different references. The other book's narrators likewise
	// share an ID but not the voice. Keep them as a fallback control.
	stems := storedStems(t)
	fit := map[string]voiceFit{}
	trained := map[string]bool{}
	held := map[string][]voiceStem{}
	for _, r := range stems {
		if r.figures != "" {
			words := r.expanded - r.words + len(strings.Fields(r.figures))
			var seconds float64
			for _, p := range pieces("voice-narrator", r.figures) {
				seconds += p.seconds
			}
			if math.Round(seconds*stemSampleRate) != math.Round(float64(words)/1.85*stemSampleRate) {
				t.Errorf("%q takes %d spoken words, got %.2f", r.figures, words, seconds*1.85)
			}
		}
		switch r.project {
		case "v10", "v11":
			f := fit[r.voice]
			f.add(r)
			fit[r.voice] = f
			trained[r.line] = true
		case "v14":
			held[r.voice] = append(held[r.voice], r)
		case "resume", "v3b", "v11q":
			held["other book"] = append(held["other book"], r)
		}
	}
	var allBefore, allAfter timingError
	for _, group := range []string{"system-ai", "broadcast-announcer", "narrator", "other book"} {
		f := fit[group]
		var before, figures, fitted, after timingError
		for _, r := range held[group] {
			if trained[r.line] {
				t.Fatalf("%s overlaps training", r.line)
			}
			text := strings.TrimSpace(strings.Repeat("word ", r.words-len(strings.Fields(r.figures))) + r.figures)
			var got float64
			for _, p := range pieces("voice-"+r.voice, text) {
				got += p.seconds
			}
			old := float64(r.words) / 1.85
			expanded := float64(r.expanded) / 1.85
			before.add(r.seconds, old)
			figures.add(r.seconds, expanded)
			want := expanded
			if f.n > 0 {
				offset, rate := f.estimate()
				candidate := offset + float64(r.expanded)/rate
				fitted.add(r.seconds, candidate)
				if group == "system-ai" {
					want = candidate
				}
			}
			if math.Round(got*stemSampleRate) != math.Round(want*stemSampleRate) {
				t.Errorf("%s %s: writer %.6f seconds, want %.6f", group, r.line, got, want)
			}
			after.add(r.seconds, got)
			allBefore.add(r.seconds, old)
			allAfter.add(r.seconds, got)
		}
		t.Logf("%s: before %s, figures %s, writer %s", group, before, figures, after)
		if f.n > 0 {
			offset, rate := f.estimate()
			t.Logf("fit on %.0f: %.3f + words/%.6f, held %s", f.n, offset, rate, fitted)
		}
		if group == "system-ai" && (f.n != 13 || before.n != 5 || before.beyond != 3 || after.beyond != 1 || after.absolute >= figures.absolute) {
			t.Error("system voice must improve both error and overruns")
		}
		if after.absolute > before.absolute || after.beyond > before.beyond || after.over > before.over || after.missed > before.missed {
			t.Error("regressed", group)
		}
	}
	t.Logf("all held: before %s, writer %s", allBefore, allAfter)
	if allAfter.n != 45 || allBefore.over != 25 || allBefore.beyond != 11 || allAfter.beyond != 9 || allAfter.missed != 6 {
		t.Fatal("unexpected held overruns")
	}
	// One long quotation crosses the limit only after expanding the time.
	line := strings.Repeat("wait ", 18) + "2:23 AM."
	divided := pieces(system.ID, line)
	if len(divided) != 2 || divided[0].talk.Line+" "+divided[1].talk.Line != line || divided[1].talk.Line != "2:23 AM." {
		t.Fatalf("lost or split a clock reading: %+v", divided)
	}
	t.Run("writer", func(t *testing.T) { checkWriterBudget(t, system) })
}

// The selected voice affects both what the writer asks for and what
// fits. A line supplied by the book survives the writer's answer verbatim.
func checkWriterBudget(t *testing.T, system Voice) {
	system.ID, system.Tells = "speaker", true
	scene := Scene{Shots: []Shot{{}}}
	s := Script{Voices: []Voice{system}}
	line := strings.Repeat("wait ", 15) + "2:23 AM."
	check := func(budget int, want float64) {
		t.Helper()
		if ask := s.assignment(&scene, 0); !strings.Contains(ask, fmt.Sprintf("at most %d words", budget)) {
			t.Errorf("wrong word allowance: %s", ask)
		}
		shot := s.apply(Shot{Talk: []Talk{{Voice: "speaker", Line: line}}}, &clipAnswer{}, false, false)
		if len(shot.Beats) != 1 || shot.Beats[0].Line != line || shot.Seconds != want {
			t.Errorf("got %+v, want unchanged line in %.1f seconds", shot, want)
		}
	}
	check(18, 13.5)
	s.Voices[0].Preset = "another"
	check(20, 12)
	s.Voices[0].Preset = ""
	s.Voices[0].Profile = "another"
	check(20, 12)
}
