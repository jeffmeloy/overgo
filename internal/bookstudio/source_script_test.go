package bookstudio

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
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
	t.Run("casting", testCastingAfterTruncation)
	t.Run("incomplete-cast", testIncompleteCast)
	t.Run("writer-run", testWriterRun)
	t.Run("attributions", testSourceAttributions)
	t.Run("shot-history", testShotHistory)
	t.Run("speech-only", testSpeechAlone)
	t.Run("portraits", testPortraitAndNotes)
	t.Run("continuations", testPromptCompiler)
	for _, tc := range []struct {
		file                       string
		names                      []string
		paragraphs, spoken, silent int
		introduced                 []int // the preceding paragraph names the speaker in this cast
	}{
		// W. W. Jacobs, The Monkey's Paw, part I. Ledger 4bef9121 through P066.
		{"testdata/paw.json", []string{"Mr. White", "Mrs. White", "Herbert White", "Sergeant-Major Morris"}, 66, 76, 0, nil},
		// Mark Twain, The Adventures of Tom Sawyer, Project Gutenberg #74,
		// chapter I. Text e9eecfcf and ledger ceff2942, including the footnote.
		{"testdata/tom.json", []string{"Aunt Polly", "Tom", "Sid", "The New Boy"}, 110, 78, 6, []int{52, 63, 88, 93}},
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
					if q.Speaker != "" && named[p.saidAs(at)] == "" && !(i == 0 && slices.Contains(tc.introduced, p.Number)) {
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
			// Replay in groups of eight, the size of the live dialogue questions.
			for chunk := range slices.Chunk(open, 8) {
				var rows []string
				for i, id := range chunk {
					rows = append(rows, fmt.Sprintf(`{"quote":%d,"who":%q}`, i+1, id))
				}
				key := opening(talkRules)
				answers.answers[key] = append(answers.answers[key], `{"quotes":[`+strings.Join(rows, ",")+`]}`)
			}
			left := len(open)
			ask := func(ctx context.Context, system, text string, schema map[string]any, pics ...string) (string, error) {
				// Later exchanges refer back to the father and son in
				// the opening. Keep the whole passage through the last batch.
				for _, p := range []Paragraph{part[0], part[len(part)-1]} {
					if !strings.Contains(text, fmt.Sprintf("[%d] ", p.Number)) {
						t.Fatalf("speaker question with %d labels left lacks paragraph %d", left, p.Number)
					}
				}
				// The first batch ends on “Nothing.” The next exchange
				// identifies the boy answering his aunt. Keep it as
				// context, without asking the model to label it twice.
				if tc.silent > 0 && left == len(open) && (!strings.Contains(text, "His aunt Polly stood") || strings.Contains(text, "(9)")) {
					t.Fatal("the opening exchange lost its context or asked for extra answers")
				}
				want := min(8, left)
				items := schema["properties"].(inOrder)[0].Shape
				if items["minItems"] != want || items["maxItems"] != want {
					t.Fatalf("expected exactly %d speaker entries, got %v", want, items)
				}
				left -= want
				return answers.ask(ctx, system, text, schema, pics...)
			}
			o := outliner{script: s, talk: map[int][]Talk{}, ask: ask, say: func(string) {}}
			testcheck.NoError(t, o.hear(t.Context(), part))
			if !slices.Equal(excluded, s.Unspoken) {
				t.Fatalf("unspoken %v, want %v", s.Unspoken, excluded)
			}
			scene := Scene{Chapter: 1}
			var got []spokenWord
			for _, piece := range o.pieces(stretch{chapter: 1, paragraphs: part}, false) {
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

func testShotHistory(t *testing.T) {
	t.Parallel()
	s := crossing()
	sc := &s.Scenes[0]
	sc.Shots[0].Source = "Ines had promised to wait for him."
	sc.Shots[0].Action = "Ines lifts the lantern."
	sc.Shots[1].Source = "The bell rang.\n\nHe stood."
	sc.Shots[1].Closes = "Tomas still sits beside the post."
	sc.Shots[2].Source = "He stood.\n\nHe called out."
	sc.Shots[2].Talk = []Talk{{Who: "tomas", Line: "Wait!"}}
	sc.Shots = append(sc.Shots, Shot{ID: "later", Source: "The ferry sank.", Action: "The boat capsizes."})
	if first := s.assignment(sc, 0); strings.Contains(first, "The bell rang.") || strings.Contains(first, "The ferry sank.") {
		t.Fatal("the first shot saw later prose")
	}
	check := func(prompt string) {
		t.Helper()
		before, current, ok := strings.Cut(prompt, "CURRENT SHOT")
		if !ok || !strings.Contains(current, "He stood.") || !strings.Contains(current, "tomas: Wait!") {
			t.Fatal("the assignment lost its own prose or lines")
		}
		for _, want := range []string{"Ines had promised", "Ines lifts the lantern.", "ines: Nobody is coming back.", "The bell rang.", "speaker: The last ferry leaves at nine.", "Tomas still sits beside the post."} {
			if !strings.Contains(before, want) || strings.Contains(current, want) {
				t.Errorf("misplaced history %q in %s", want, prompt)
			}
		}
		if strings.Contains(before, "He stood.") || strings.Contains(prompt, "The ferry sank.") || strings.Contains(prompt, "The boat capsizes.") {
			t.Error("an overlapping paragraph or future shot entered the history")
		}
	}
	check(s.assignment(sc, 2))
	// A cut to a new scene still needs the preceding exchange.
	next := Scene{ID: "sc2", Chapter: 1, Place: "jetty", Shots: sc.Shots[2:]}
	sc.Shots = sc.Shots[:2]
	s.Scenes = append(s.Scenes, next)
	check(s.assignment(&s.Scenes[1], 0))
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
		if strings.Contains(b.Prompt, "carrying the lantern") || strings.Contains(b.Prompt, "gray coat") ||
			strings.Contains(b.Prompt, "the lantern from <Picture") != (i == 0) {
			t.Error(b.Prompt)
		}
	}
}

func testSpeechAlone(t *testing.T) {
	t.Parallel()
	s := crossing()
	sc := &s.Scenes[0]
	shot := &sc.Shots[1]
	shot.Source = "“Mate,” replied the son.\n\n“Listen,” bawled Ines, with sudden and unexpected force; “the bell is ringing.”"
	shot.Talk = []Talk{{Who: "tomas", Line: "Mate."}, {Who: "ines", Line: "Listen, the bell is ringing."}}
	shot.Action, shot.Beats, shot.Points = "", nil, nil
	ask := func(context.Context, string, string, map[string]any, ...string) (string, error) {
		return "", fmt.Errorf("asked for action in a staged exchange")
	}
	testcheck.NoError(t, s.write(t.Context(), ask, nil, sc, 1, ""))
	if shot.Action == "" || len(shot.Beats) != 2 || shot.Beats[0].Who != "tomas" || shot.Beats[1].Who != "ines" ||
		!slices.Equal(shot.says(), []string{"Mate.", "Listen, the bell is ringing."}) || shot.Beats[0].Does != "" || shot.Beats[1].Does != "" ||
		shot.Beats[0].Tone != "" || shot.Beats[1].Tone != "bawled with sudden and unexpected force" {
		t.Fatalf("speech changed or gained an action: %+v", shot)
	}
	shot.Source = "“Mate,” Tomas whispered.\n\n“Listen,” she said softly, “the bell is ringing.”"
	testcheck.NoError(t, s.write(t.Context(), ask, nil, sc, 1, ""))
	if shot.Beats[0].Tone != "whispered" || shot.Beats[1].Tone != "softly" {
		t.Errorf("speaker or neutral tag in delivery: %+v", shot.Beats)
	}
	s.character("tomas").Aliases = []string{"the young sailor"}
	shot.Source = "“Mate,” the young sailor replied.\n\n“Listen,” whispered the young sailor softly, “the bell is ringing.”"
	shot.Talk[1].Who = "tomas"
	testcheck.NoError(t, s.write(t.Context(), ask, nil, sc, 1, ""))
	if shot.Beats[0].Tone != "" || shot.Beats[1].Tone != "whispered softly" {
		t.Errorf("delivery with a cast alias: %+v", shot.Beats)
	}
	for _, text := range []string{"“Listen,” Ines said, lifting her hand.", "Ines nodded. “Listen.”", "“Wait!”\n\nHe turned.", "A notice on the door.",
		"“Wait,” said the young sailor, lifting his hand.", "The young sailor waved. “Wait!”", "“Wait,” said the young sailor and left."} {
		shot.Source = text
		if err := s.write(t.Context(), ask, nil, sc, 1, ""); err == nil || !strings.Contains(err.Error(), "asked for action") {
			t.Errorf("lost the action of %q", text)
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
	// At a different time the room has no established light. Repeating
	// an empty answer cannot make a usable shot, even after all retries.
	night := *s
	night.Scenes = []Scene{{Chapter: 2, Place: "parlour", Shots: []Shot{{Cast: []Cast{{Who: "mr-white"}}}}}}
	reader := outliner{ask: ask, say: func(string) {}, script: &night, anew: map[string]bool{}}
	dark := stretch{chapter: 2, place: "parlour", people: []string{"mr-white"}, paragraphs: []Paragraph{{13, "The fire had gone out."}}}
	if err := reader.stage(t.Context(), &night.Scenes[0], dark); err == nil || !strings.Contains(err.Error(), "no light") {
		t.Fatalf("accepted unresolved light: %v", err)
	}
	reader.ask = func(_ context.Context, _, about string, _ map[string]any, _ ...string) (string, error) {
		if strings.Contains(about, "no light") {
			return strings.Replace(reply, `"light":""`, `"light":"darkness, the fire is out"`, 1), nil
		}
		return reply, nil
	}
	testcheck.NoError(t, reader.stage(t.Context(), &night.Scenes[0], dark))
	if got := night.Scenes[0].Shots[0].Light; got != "darkness, the fire is out" {
		t.Fatalf("retried night lighting = %q", got)
	}
	// The live stage plan held a wide frame followed by a static
	// medium frame. Using the previous closing as the new opening
	// made the reviewer see a push-in on three successive attempts.
	wide := framingAnswer{"wide", "front", "parlour"}
	medium := framingAnswer{"medium", "front", "mr-white"}
	rows := stageAnswer{Light: "Same as the previous scene.", Shots: []rowAnswer{
		{Camera: "wide, static", Opening: wide, Closing: wide},
		{Camera: "medium, static", Opening: medium, Closing: medium, Light: "as in previous shot"},
		{Camera: "medium, static", Opening: medium, Closing: medium, Light: "moonlight through the window, the lamp is out"},
	}}
	sc := Scene{Shots: []Shot{{Opens: ByCut}, {Opens: InTake}, {Opens: InTake}}}
	light := s.Scenes[1].Shots[0].Light
	staged := rows.apply(s, &sc, nil, light, nil)
	if staged.Shots[0].Light != light || staged.Shots[1].Light != light || staged.Shots[2].Light != rows.Shots[2].Light {
		t.Errorf("shot lighting = %q, %q, %q", staged.Shots[0].Light, staged.Shots[1].Light, staged.Shots[2].Light)
	}
	if staged.Shots[1].Opens != ByCut || staged.opening(1) != Framing(medium) || !staged.continues(2) || len(s.reviewPlan(staged, 1)) != 0 {
		t.Fatalf("static framing change: %+v", staged.Shots)
	}
	// The writer also puts the camera direction after the subject. A
	// stationary subject alone says nothing about camera movement.
	for camera, wantCut := range map[string]bool{
		"medium view of the room from the front, still": true,
		"Still.":                           true,
		"camera pushes closer":             false,
		"tracks past a man standing still": false,
		"push in, still":                   false,
	} {
		rows.Shots[1].Camera = camera
		staged = rows.apply(s, &sc, nil, "", nil)
		moving := slices.ContainsFunc(s.reviewPlan(staged, 1), func(f Finding) bool { return f.Code == "moves_in_before_a_continuation" })
		if (staged.Shots[1].Opens == ByCut) != wantCut || moving == wantCut {
			t.Errorf("camera %q, opens %s, move reported %t, want cut %t", camera, staged.Shots[1].Opens, moving, wantCut)
		}
	}
}

func cutoffWriter(t *testing.T, calls *int, answer func(int) any) *httptest.Server {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Temperature *float64
			TopP        *float64 `json:"top_p"`
			TopK        *int     `json:"top_k"`
			Penalty     *float64 `json:"presence_penalty"`
			Template    struct {
				Thinking *bool `json:"enable_thinking"`
			} `json:"chat_template_kwargs"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
			return
		}
		// The server selects the model's sampling for the requested mode.
		if req.Temperature != nil || req.TopP != nil || req.TopK != nil || req.Penalty != nil {
			t.Error("writer overrode model sampling")
		}
		if req.Template.Thinking == nil || *req.Template.Thinking {
			t.Error("writer must explicitly request direct JSON, even on the first attempt")
		}
		*calls++
		n := *calls
		finish := "stop"
		if n == 1 {
			finish = "length"
		}
		body, err := json.Marshal(answer(n))
		if err != nil {
			t.Error(err)
			return
		}
		if err := json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"finish_reason": finish, "message": map[string]string{"content": string(body)}}}}); err != nil {
			t.Error(err)
		}
	}))
	t.Cleanup(server.Close)
	return server
}

func testCastingAfterTruncation(t *testing.T) {
	t.Parallel()
	// The live writer used all six attempts on the same 4096-token limit.
	// The direct answer fit but omitted the narrator. It still needs review.
	actor := person{Name: "Mr. White (Silas White)", Description: "host, seen: true, speaks: true, tells: false", Seen: true, Speaks: true,
		Look: "old man with a grey beard", Voice: "elderly. Tone: nervous. Sample: Hark at the wind.", Sample: "Hark at the wind."}
	narrator := person{Name: "Narrator", Tells: true, Voice: "calm", Sample: "The fire burned brightly."}
	var requested int
	server := cutoffWriter(t, &requested, func(n int) any {
		reply := peopleAnswer{People: []person{actor, narrator}}
		if n == 2 || n == 3 {
			reply.People = reply.People[:1]
			reply.People[0].Tells = n == 3
		}
		if n == 4 {
			// The first live cast copied a clipped wardrobe description
			// into the portrait. A complete JSON object can still do this.
			reply.People[0].Description = "old man with a grey beard in a dark coat and brown trou"
			reply.People[0].Look = reply.People[0].Description
		}
		return reply
	})
	studio := Studio{Client: server.Client(), Server: server.URL}
	ask := studio.Chat("writer")
	o := outliner{script: &Script{}, ask: ask, say: func(string) {}}
	testcheck.NoError(t, o.cast(t.Context(), []Paragraph{{1, "“I hear the wind,” said Mr. White."}}))
	if len(o.script.Characters) != 1 || o.script.Characters[0].Name != "Mr. White" || o.script.teller() == nil || o.script.teller().Of != "" {
		t.Errorf("cast %+v", o.script)
	}
	if c := o.script.character("mr-white"); c == nil || c.Description != "host" || o.script.voice(c.ID).Profile != "elderly" {
		t.Errorf("cast notes or a voice sample leaked into the description: %+v", o.script)
	}
	testcheck.Must(ask(t.Context(), "another", "question", map[string]any{}))(t)
	testcheck.Must(studio.Chat("writer")(t.Context(), "a new", "operation", map[string]any{}))(t)
	if requested != 7 {
		t.Errorf("got %d requests, want five casting attempts and two independent questions", requested)
	}
}

// A complete JSON answer left the second actor's portrait empty and left
// out the storyteller six times. The first retry must address both.
func TestCastReportsAllOmissions(t *testing.T) {
	t.Parallel()
	part := []Paragraph{{1, "The pilot met the apprentice. “Come in,” said the pilot."}}
	actors := []person{
		{Name: "The Pilot", Seen: true, Speaks: true, Look: "A woman in a navy jacket", Voice: "Low and warm", Sample: "Come in."},
		{Name: "The Apprentice", Seen: true, Description: "A new recruit"},
	}
	calls := 0
	o := outliner{script: &Script{}, ask: func(_ context.Context, _, about string, _ map[string]any, _ ...string) (string, error) {
		calls++
		if calls > 1 {
			_, correction, _ := strings.Cut(about, "WHAT HAS TO CHANGE IN IT:")
			for _, want := range []string{"The Apprentice", "look", "clothing", "narrator", "tells"} {
				if !strings.Contains(correction, want) {
					t.Errorf("missing %q in correction %q", want, correction)
				}
			}
			actors[1].Look = "A young man in a grey shirt and blue trousers"
			actors = append(actors, person{Name: "Narrator", Tells: true, Voice: "Gentle", Sample: "The pilot met the apprentice."})
		}
		return string(testcheck.Must(json.Marshal(peopleAnswer{People: actors}))(t)), nil
	}}
	testcheck.NoError(t, o.cast(t.Context(), part))
	s := o.script
	if calls != 2 || len(s.Characters) != 2 || s.Characters[0].Look != actors[0].Look || s.Characters[1].Look != actors[1].Look ||
		s.Characters[1].Description != actors[1].Description || s.teller() == nil || s.teller().Of != "" {
		t.Fatalf("cast after %d requests: %+v", calls, s)
	}
}

func testIncompleteCast(t *testing.T) {
	t.Parallel()
	const clipped = "elderly woman in a dark green skirt and black satin sl"
	answer := peopleAnswer{People: []person{
		{Name: "Mrs. White", Seen: true, Description: clipped, Look: clipped},
		{Name: "Narrator", Tells: true, Voice: "calm", Sample: "The fire burned brightly."},
	}}
	raw := string(testcheck.Must(json.Marshal(answer))(t))
	calls := 0
	o := outliner{script: &Script{}, ask: func(_ context.Context, _, about string, _ map[string]any, _ ...string) (string, error) {
		calls++
		if calls == 2 && !strings.Contains(about, "Mrs. White has the same description and look") {
			t.Error("retry did not name the copied portrait")
		}
		return raw, nil
	}}
	err := o.cast(t.Context(), []Paragraph{{1, "Mrs. White sat by the fire."}})
	if err == nil || !strings.Contains(err.Error(), "Mrs. White has the same description and look") || calls != 2*limitsNow().Answers.count() || len(o.script.Characters)+len(o.script.Voices) != 0 {
		t.Errorf("repeated incomplete cast after %d answers: %v, script %+v", calls, err, o.script)
	}
}

func testWriterRun(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	f := river()
	f.Models.Write = "writer"
	for i := range f.Script.Scenes[0].Shots {
		f.Script.Scenes[0].Shots[i].Action = ""
	}
	film := testcheck.Must(m.Create(t.Context(), f, ""))(t)
	var calls int
	m.Server = cutoffWriter(t, &calls, func(int) any { return json.RawMessage(written) }).URL
	testcheck.NoError(t, m.run(film.ID, Writing))
	if calls < 3 {
		t.Errorf("expected a retry and a second shot, got %d requests", calls)
	}
	for _, shot := range m.film(film.ID).Script.Scenes[0].Shots {
		if shot.Action == "" {
			t.Errorf("shot %s is unwritten", shot.ID)
		}
	}
}

func testSourceAttributions(t *testing.T) {
	t.Parallel()
	s := Script{Characters: []Character{
		{ID: "m", Name: "Sergeant-Major Morris"},
		{ID: "w", Name: "Mrs. White"},
		{ID: "h", Name: "Herbert White", Description: "son of Mr. and Mrs. White", Look: "dark blue jacket"},
	}}
	for _, c := range s.Characters {
		s.Voices = append(s.Voices, Voice{ID: c.ID, Of: c.ID})
	}
	// A live casting pass reversed two entries. Speaker assignment
	// should see the same question whichever order they were returned in.
	var prompts []string
	reader := outliner{script: &s, talk: map[int][]Talk{}, say: func(string) {}}
	reader.ask = func(_ context.Context, _, question string, _ map[string]any, _ ...string) (string, error) {
		prompts = append(prompts, question)
		return `{"quotes":[{"quote":1,"who":"w"}]}`, nil
	}
	for range 2 {
		testcheck.NoError(t, reader.hear(t.Context(), []Paragraph{{1, "“Hello, Herbert.”"}, {2, "Mrs. White put down the phone."}, {3, "Morris arrived."}}))
		slices.Reverse(s.Voices)
	}
	if len(prompts) != 2 || prompts[0] != prompts[1] {
		t.Fatal("the dialogue request depends on casting order")
	}
	if !strings.Contains(prompts[0], "Herbert White, son of Mr. and Mrs. White") || strings.Contains(prompts[0], "dark blue jacket") {
		t.Fatal("speaker assignment needs the family relationship without the portrait")
	}
	turn := Paragraph{Text: "“When?” Herbert replied: “Today.”"}
	if turn.saidAs(turn.quotes()[0]) != "" || turn.saidAs(turn.quotes()[1]) != "herbert" {
		t.Fatal("assigned a question to the person answering it")
	}
	part := []Paragraph{
		{1, "Mrs. White said, “Tut, tut!”"},
		{2, "“I did,” said the sergeant-major, and his glass tapped against his strong teeth."},
		{3, "“If we leave,” said Herbert, as the door closed behind their guest, “we shall miss it.”"},
		{4, "Mrs. White asked, “When?” Herbert replied, “Today.”"},
		{5, "“Wait,” Herbert said, “for me.”"},
		{6, "“Hurry,” bawled Herbert, on his way out; “we are late.”"},
	}
	o := outliner{script: &s, talk: map[int][]Talk{}, say: func(string) {}, ask: func(context.Context, string, string, map[string]any, ...string) (string, error) {
		return "", fmt.Errorf("asked for a speaker named in the passage")
	}}
	testcheck.NoError(t, o.hear(t.Context(), part))
	sc := Scene{Chapter: 1}
	for i, want := range [][]string{{"w"}, {"m"}, {"h"}, {"w", "h"}, {"h"}, {"h"}} {
		lines := o.talk[i+1]
		if len(lines) != len(want) {
			t.Fatalf("paragraph %d got %+v", i+1, lines)
		}
		for j, line := range lines {
			if line.Who != want[j] {
				t.Errorf("paragraph %d: %+v", i+1, line)
			}
			sc.Shots = append(sc.Shots, Shot{Beats: []Beat{{Who: line.Who, Line: line.Line}}})
		}
	}
	s.Scenes = []Scene{sc}
	book := Book{Chapters: []Chapter{{Paragraphs: part}}}
	if got := s.reviewBook(book); len(got) > 0 {
		t.Fatal(got)
	}
	sc.Shots[0].Beats[0].Who = "h"
	if got := s.reviewBook(book); len(got) != 1 || !strings.Contains(got[0].Detail, "Mrs. White") {
		t.Errorf("wrong on-screen voice passed: %v", got)
	}
	s.Characters = append(s.Characters, Character{ID: "other", Name: "Sergeant-Major Lewis"})
	if s.speakerNames()[part[1].saidAs(part[1].quotes()[0])] != "" {
		t.Fatal("rank shared by two characters selected one")
	}
}
