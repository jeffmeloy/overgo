package bookstudio

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// Check the two public-domain chapters against the separately reviewed v14
// assignments. Replay only the unresolved speaker decisions. The text, order,
// exclusions, shot splits and final review all go through the native writer.
func TestScriptAgainstSource(t *testing.T) {
	t.Parallel()
	t.Run("lighting", testScriptLightingAndNegatedCamera)
	t.Run("portraits", testPortraitAndNotes)
	t.Run("continuations", testPromptCompiler)
	for _, tc := range []struct {
		file                       string
		names                      []string
		paragraphs, spoken, silent int
	}{
		// W. W. Jacobs, The Monkey's Paw, part I. Ledger 4bef9121 through P066.
		{"testdata/paw.json", []string{"Mr. White", "Mrs. White", "Herbert White", "Sergeant-Major Morris"}, 66, 76, 0},
		// Mark Twain, The Adventures of Tom Sawyer, Project Gutenberg #74,
		// chapter I. Text e9eecfcf and ledger ceff2942, including the footnote.
		{"testdata/tom.json", []string{"Aunt Polly", "Tom", "Sid", "The New Boy"}, 110, 78, 6},
	} {
		t.Run(tc.file, func(t *testing.T) {
			var ref struct {
				Text   string
				Quotes []struct {
					Paragraph     int
					Speaker, Line string
				}
			}
			testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(tc.file))(t), &ref))
			book := testcheck.Must(ReadBook(ref.Text))(t)
			if len(book.Chapters) != 1 || len(book.Chapters[0].Paragraphs) != tc.paragraphs || len(ref.Quotes) != tc.spoken+tc.silent {
				t.Fatal("chapter or reference changed")
			}
			part := book.Chapters[0].Paragraphs
			s := &Script{}
			for _, name := range tc.names {
				id := slug(name)
				s.Characters = append(s.Characters, Character{ID: id, Name: name})
				s.Voices = append(s.Voices, Voice{ID: id, Of: id})
			}
			named := s.speakerNames()
			var open []string
			type spokenWord struct {
				paragraph     int
				speaker, text string
			}
			var expected []spokenWord
			var excluded []UnspokenQuote
			n := 0
			for _, p := range part {
				for i, at := range p.quotes() {
					if n >= len(ref.Quotes) {
						t.Fatalf("extra quotation at paragraph %d", p.Number)
					}
					q := ref.Quotes[n]
					n++
					text := p.Text[at[0]:at[1]]
					if p.Number != q.Paragraph || plainWords(text) != plainWords(q.Line) {
						t.Fatalf("quote %d at paragraph %d: %q, want %d %q", n, p.Number, text, q.Paragraph, q.Line)
					}
					if named[p.saidAs(at)] == "" {
						open = append(open, q.Speaker)
					}
					if q.Speaker == "" {
						excluded = append(excluded, UnspokenQuote{p.Number, i + 1, text})
					} else {
						for word := range strings.FieldsSeq(plainWords(q.Line)) {
							expected = append(expected, spokenWord{p.Number, q.Speaker, word})
						}
					}
				}
			}
			if n != len(ref.Quotes) || len(excluded) != tc.silent {
				t.Fatalf("%d quotes, %d excluded", n, len(excluded))
			}
			answers := &model{t: t, answers: map[string][]string{}}
			for chunk := range slices.Chunk(open, 40) {
				var rows []string
				for i, id := range chunk {
					rows = append(rows, fmt.Sprintf(`{"quote":%d,"who":%q}`, i+1, id))
				}
				key := opening(talkRules)
				answers.answers[key] = append(answers.answers[key], `{"quotes":[`+strings.Join(rows, ",")+`]}`)
			}
			o := outliner{script: s, talk: map[int][]Talk{}, ask: answers.ask, say: func(string) {}}
			testcheck.NoError(t, o.hear(t.Context(), part))
			if !slices.Equal(excluded, s.Unspoken) {
				t.Fatalf("unspoken %v, want %v", s.Unspoken, excluded)
			}
			scene := Scene{Chapter: 1}
			var got []spokenWord
			for _, piece := range o.pieces(stretch{chapter: 1, paragraphs: part}) {
				line := piece.talk
				if line.Line == "" {
					continue
				}
				if strings.ContainsAny(line.Line, "_*[]") {
					t.Errorf("printed markup in speech at paragraph %d: %q", piece.Number, line.Line)
				}
				for word := range strings.FieldsSeq(plainWords(line.Line)) {
					got = append(got, spokenWord{piece.Number, line.Who, word})
				}
				scene.Shots = append(scene.Shots, Shot{Beats: []Beat{{Who: line.Who, Line: line.Line}}})
			}
			if len(got) != len(expected) {
				t.Fatalf("%d words, want %d", len(got), len(expected))
			}
			for i, word := range got {
				if word != expected[i] {
					t.Fatalf("word %d: %+v, want %+v", i, word, expected[i])
				}
			}
			t.Logf("%d words from %d spoken quotations, %d unspoken", len(got), tc.spoken, len(excluded))
			s.Scenes = []Scene{scene}
			if found := s.reviewBook(book); len(found) != tc.silent {
				t.Fatalf("unexpected review: %v", found)
			}
			scene.Shots[0].Beats[0].Line = ""
			if !slices.ContainsFunc(s.reviewBook(book), func(f Finding) bool { return f.Code == "book_dialogue" }) {
				t.Error("lost opening line passed review")
			}
		})
	}
}

func testPortraitAndNotes(t *testing.T) {
	t.Parallel()
	for raw, want := range map[string]string{
		"İnes <THINK>first <think>nested</think> second</THINK> listens.": "İnes listens.",
		"<think>notes</think> Only action.":                               "Only action.",
		"Only action.<think>unfinished":                                   "Only action.",
		"notes</think> Only action.":                                      "Only action.",
		"Hold <Subject 1> here.":                                          "Hold <Subject 1> here.",
	} {
		answer := clipAnswer{Action: raw}
		trim(reflect.ValueOf(&answer), "")
		if got := answer.Action; got != want {
			t.Errorf("%q became %q, want %q", raw, got, want)
		}
	}
	s := crossing()
	s.Characters[1].Look = "a boy in a gray coat, carrying the lantern"
	f := Film{Script: *s}
	portrait := testcheck.Must(f.pictureRequest(Picture{Of: "tomas"}))(t)
	if strings.Contains(portrait.Prompt, "lantern") || !strings.Contains(portrait.Prompt, "gray coat") {
		t.Error(portrait.Prompt)
	}
	sc := &s.Scenes[0]
	sc.Shots[2].Action = "Thinking process: decide what happens next."
	for _, code := range []string{"spoiler_prop_in_look", "reasoning_leaked"} {
		if !slices.ContainsFunc(s.Review(), func(f Finding) bool { return f.Code == code }) {
			t.Errorf("review missed %s", code)
		}
	}
	sc.Shots[2].Action = "Tomas stands up."
	for _, i := range []int{0, 2} {
		b := testcheck.Must(s.Brief(sc, i))(t)
		if strings.Contains(b.Prompt, "carrying the lantern") != (i == 0) || !strings.Contains(b.Prompt, "gray coat") {
			t.Error(b.Prompt)
		}
	}
}

func testScriptLightingAndNegatedCamera(t *testing.T) {
	t.Parallel()
	// Negated camera move instructions ("never moves closer", "does not push in") must not false-positive
	// moves_in_before_a_continuation, while real push-in instructions still trigger it.
	for _, tc := range []struct {
		camera string
		want   bool
	}{
		{"static camera holds the frame and never moves closer", false},
		{"locked tripod shot that does not push in", false},
		{"camera holds steady without moving closer", false},
		{"camera slowly pushes closer toward the table", true},
		{"camera eases in on Mr. White", true},
	} {
		script := crossing()
		sc := &script.Scenes[0]
		sc.Shots[0].Camera = tc.camera
		got := slices.ContainsFunc(script.reviewShot(sc, 0), func(f Finding) bool { return f.Code == "moves_in_before_a_continuation" })
		if got != tc.want {
			t.Errorf("review camera %q = %v, want %v", tc.camera, got, tc.want)
		}
	}
	// Lighting continuity across scenes in the same room/chapter preserves the established light (a54dcc73).
	s := &Script{
		Characters: []Character{{ID: "mr-white", Name: "Mr. White", Look: "older man"}},
		Places:     []Place{{ID: "parlour", Name: "Laburnum Villa Parlour", Look: "small parlour"}},
		Scenes: []Scene{
			{
				ID: "ch1-sc1", Chapter: 1, Place: "parlour",
				Shots: []Shot{{
					ID: "ch1-sc1-sh01", Light: "warm hearth firelight and oil lamp glow",
					Cast:   []Cast{{Who: "mr-white"}},
					Places: []Position{{Who: "mr-white", Place: "by the hearth"}},
				}},
			},
			{
				ID: "ch1-sc2", Chapter: 1, Place: "parlour",
				Shots: []Shot{{
					ID: "ch1-sc2-sh01", Opens: ByCut,
					Cast:   []Cast{{Who: "mr-white"}},
					Events: []string{"Mr. White listens"},
				}},
			},
		},
	}
	reply := `{"landmarks":[{"id":"hearth","place":"left wall"}],"light":"","up_and_down":"","shots":[{"camera":"static wide shot","light":"","in_view":["hearth"],"things":[],"opening":{"size":"wide","side":"front","subject":"parlour"},"closing":{"size":"wide","side":"front","subject":"parlour"},"at":[{"who":"mr-white","place":"by the hearth","held_by":""}],"readable":[]}]}`
	ask := func(context.Context, string, string, map[string]any, ...string) (string, error) { return reply, nil }
	o := outliner{ask: ask, say: func(string) {}, script: s, anew: map[string]bool{}}
	testcheck.NoError(t, o.stage(t.Context(), &s.Scenes[1], stretch{
		chapter: 1, place: "parlour", people: []string{"mr-white"},
		paragraphs: []Paragraph{{Number: 12, Text: "Mr. White listened by the fire."}},
		follows:    true,
	}))
	if got := s.Scenes[1].Shots[0].Light; got != "warm hearth firelight and oil lamp glow" {
		t.Fatalf("inherited parlour light = %q, want warm hearth firelight and oil lamp glow", got)
	}
}
