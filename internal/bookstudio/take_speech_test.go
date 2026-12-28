package bookstudio

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipecontract"
	"overgo/internal/testcheck"
)

func TestTakeSpeechFindsUnscriptedWords(t *testing.T) {
	t.Parallel()
	type span = recipecontract.SampleSpan
	quiet := []span{}
	said := []span{{Start: 10, End: 50}, {Start: 40, End: 70}}
	words := []recipecontract.AlignedText{
		{Text: "Keep", Span: span{Start: 15, End: 32}},
		{Text: "going", Span: span{Start: 42, End: 64}},
	}
	for _, tc := range []struct {
		name        string
		lines       []string
		text        string
		activity    []span
		timed       []recipecontract.AlignedText
		code, extra string
	}{
		{"silence", nil, "", quiet, nil, "", ""},
		{"missing", []string{"Come here."}, "", quiet, nil, "missing_speech", ""},
		{"empty read", nil, "", nil, nil, "sound_unknown", ""},
		{"conflicting read", nil, "Hello", quiet, nil, "sound_unknown", "hello"},
		{"unreadable speech", []string{"Hello!"}, "", said, nil, "sound_unknown", ""},
		{"speech without words", nil, "", said, nil, "unexpected_speech", ""},
		{"unrequested words", nil, "Good morning", nil, nil, "unexpected_speech", "good morning"},
		{"all lines", []string{"Keep.", "Going!"}, "Keep going", said, words, "", ""},
		{"overlapping intervals", []string{"Keep going"}, "Keep going", []span{{Start: 34, End: 50}, {Start: 9, End: 38}, {Start: 42, End: 70}}, words, "", ""},
		{"separate voice", []string{"Keep going"}, "Keep going", append(slices.Clone(said), span{Start: 70, End: 90}), words, "unexpected_speech", ""},
		{"outside take", []string{"Keep going"}, "Keep going", []span{{Start: 40, End: 101}}, words, "sound_unknown", ""},
		{"stale words", []string{"Keep going"}, "Keep moving", said, words, "sound_unknown", ""},
		{"scripted repeat", []string{"Wait.", "Wait."}, "Wait wait", said, nil, "", ""},
		{"repeat", []string{"Wait."}, "Wait wait", said, nil, "extra_words", "wait"},
		{"multiple additions", []string{"Keep.", "Going."}, "Well keep on going now", said, nil, "extra_words", "well on now"},
		{"substitution", []string{"Keep going"}, "Keep moving", said, nil, "", ""},
		{"spelling", []string{"We're leaving to-night!"}, "we’re leaving tonight", said, nil, "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before := slices.Clone(tc.activity)
			got := (TakeSpeech{Text: tc.text, Words: tc.timed, Activity: tc.activity, Samples: 100}).Compare(tc.lines)
			if !slices.Equal(tc.activity, before) || strings.Join(got.Inserted, " ") != tc.extra || (tc.code == "" && len(got.Found) != 0) || (tc.code != "" && (len(got.Found) != 1 || got.Found[0].Code != tc.code)) {
				t.Fatalf("comparison %+v, want %q and extra %q", got, tc.code, tc.extra)
			}
		})
	}
	t.Run("narration is mixed later", func(t *testing.T) {
		m := newServed(t)
		film := river()
		film.Models.Listen = "ears"
		film.Retakes = 1
		id := m.create(film).ID
		testcheck.NoError(t, m.run(id, Checking))
		got := m.film(id)
		if len(got.Takes["b"]) != 1 || len(got.Takes["c"]) != 1 || m.count("/v1/audio/transcriptions") != 3 {
			t.Fatalf("unnecessary reads or retakes: %+v", got.Takes)
		}
		for _, shot := range []string{"b", "c"} {
			take := got.Takes[shot][0]
			if !slices.Equal(take.Checked, []string{"frames", "sound"}) || len(take.Found) != 1 || take.Found[0].Code != "unexpected_speech" || take.faults() != 0 {
				t.Fatalf("%s: %+v", shot, take)
			}
		}
		op := testcheck.Must(OperationNamed("film"))(t)
		report := testcheck.Must(op.Do(t.Context(), m.Studio, []byte(fmt.Sprintf(`{"film":%q,"faults":true}`, id))))(t).(TakeReport)
		var checked, affected int
		for _, g := range report.Groups["size"] {
			c := g.Codes["unexpected_speech"]
			checked += c.Checked
			affected += c.Affected
		}
		if checked != 3 || affected != 2 {
			t.Fatalf("findings: %+v", report)
		}
	})
	t.Run("a legacy dialogue check gets sound only", func(t *testing.T) {
		m := newServed(t)
		film := river()
		film.Models.Listen = "ears"
		shot := &film.Script.Scenes[0].Shots[0]
		film.Takes = map[string][]Take{shot.ID: {{Clip: m.keep(clip(t, 24, 1, 0), "video/mp4"), Checked: []string{"frames", "listen"}}}}
		steps := film.checking(shot, &film.Takes[shot.ID][0])
		if len(steps) != 1 {
			t.Fatalf("pending checks: %v", steps)
		}
		m.heard = "nobody is coming back tomorrow"
		record := testcheck.Must(steps[0].do(t.Context(), m.Studio, &film, func(string) {}))(t)
		testcheck.NoError(t, record(&film))
		take := film.Takes[shot.ID][0]
		if !slices.Equal(take.Checked, []string{"frames", "listen", "sound"}) || len(take.Found) != 1 || take.Found[0].Code != "extra_words" || len(film.checking(shot, &take)) != 0 {
			t.Fatal(take)
		}
	})
	t.Run("no transcript is not silence", func(t *testing.T) {
		m := newServed(t)
		m.heard = ""
		film := river()
		film.Models.Listen = "ears"
		read := func(id artifact.ID) ([]Finding, error) {
			findings, _, err := m.inspectTake(t.Context(), "listen", &film, &film.Script.Scenes[0], 0, id)
			return findings, err
		}
		got := testcheck.Must(read(m.keep(clip(t, 24, 1, 0), "video/mp4")))(t)
		if len(got) != 1 || got[0].Code != "sound_unknown" {
			t.Fatal(got)
		}
		quiet := testcheck.Must(read(m.keep(clip(t, 24, 1, 24), "video/mp4")))(t)
		if !slices.ContainsFunc(quiet, func(f Finding) bool { return f.Code == "missing_speech" }) || m.count("/v1/audio/transcriptions") != 1 {
			t.Fatal(quiet)
		}
	})
	t.Run("unknown and unchecked", func(t *testing.T) {
		group := SummarizeTakes("", 0, []TakeObservation{
			{Checked: []string{"listen"}},
			{Checked: []string{"sound"}, Found: []Finding{{Code: "sound_unknown"}}},
			{Checked: []string{"sound"}, Found: []Finding{{Code: "extra_words"}}},
		}).Groups["size"]["unknown"]
		if group.Codes["sound_unknown"] != (faultCount{Checked: 2, Affected: 1, Findings: 1}) || group.Codes["extra_words"] != (faultCount{Checked: 1, Affected: 1, Findings: 1}) || group.Codes["unexpected_speech"].Checked != 1 {
			t.Fatal(group)
		}
	})
}
