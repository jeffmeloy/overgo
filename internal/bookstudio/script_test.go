package bookstudio

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestABookIsReadAtItsHeadingsAndBlankLines(t *testing.T) {
	t.Parallel()
	book := testcheck.Must(ReadBook("A TITLE\nby someone\n\nI.\n\nFirst\nparagraph.\n\nPart two was worse.\n\n## The end\nLast one.\n"))(t)
	want := Book{Chapters: []Chapter{
		{Title: "I.", Paragraphs: []Paragraph{{2, "First paragraph."}, {3, "Part two was worse."}}},
		{Title: "The end", Paragraphs: []Paragraph{{4, "Last one."}}},
	}}
	if !reflect.DeepEqual(book, want) {
		t.Errorf("got %+v", book)
	}
	// Editorial markers can stand between speeches. Even a quoted caption
	// belongs to the illustration. A notice or a character quoting it still counts.
	marked := testcheck.Must(ReadBook("[Illustration]\n\n[ILLUSTRATION: The intercom announced “At the gate.”]\n\n[Warning! The gate is open.]\n\n“[Illustration],” said Ines."))(t).Chapters[0].Paragraphs
	if len(marked) != 4 || marked[0].Text != "[Illustration]" || marked[3].Number != 4 || len(marked[0].quotes()) != 0 || len(marked[1].quotes()) != 0 ||
		len(marked[2].quotes()) != 1 || len(marked[3].quotes()) != 1 || strings.Contains(numbered(marked[:2]), " NOTICE") {
		t.Fatalf("illustrations changed the book or its speech: %s", numbered(marked))
	}
	lines := testcheck.Must(ReadBook("Every line\nis a paragraph\nhere."))(t)
	if c := lines.Chapters[0]; len(c.Paragraphs) != 3 || c.Title != "Chapter 1" || len(c.parts(4)) != 2 {
		t.Errorf("got %+v in %d parts", c, len(c.parts(4)))
	}
	if _, err := ReadBook("Chapter 1\n\n"); err == nil {
		t.Error("a book without text was read")
	}
	for words, notice := range map[string]bool{
		"Warning! The hatch is open.": true, "[Level up: Rope]": true, "THE LAST FERRY LEAVES AT NINE": true, "This is an automated message.": true,
		"He took the warning badly.": false, "I ran.": false, "STOP": false,
	} {
		if isNotice(words) != notice {
			t.Errorf("isNotice(%q) = %v", words, !notice)
		}
	}
}

func TestALineIsWhatTheActorSays(t *testing.T) {
	t.Parallel()
	for from, want := range map[string]string{
		`"Run," I said, turning round. "Now."`:     "Run, Now.",
		"Narrator: The ferry was gone.":            "The ferry was gone.",
		"_Look_ _here_ at file_name and a_b_c.[*]": "Look here at file_name and a_b_c.",
		"(silent)": "",
		"So I called her up and she said she was fine": "So I called her up and she said she was fine.",
		"“I hardly think he will come,”":               "I hardly think he will come.",
		"But you promised—":                            "But you promised—",
	} {
		if got := spokenLine(from); got != want {
			t.Errorf("spokenLine(%q) = %q, want %q", from, got, want)
		}
	}
}

func TestAVoiceIsDescribedWithoutWhatItSays(t *testing.T) {
	t.Parallel()
	for from, want := range map[string]string{
		`34-year-old woman, low; 'I have crossed it.'`:                 "34-year-old woman, low",
		`Adult man, flat. "Attention, the last ferry leaves at nine."`: "Adult man, flat",
		`Adult man, flat. "Attention, the last ferry`:                  "Adult man, flat",
		`Adult man. "The last ferry has left." Flat and tired`:         "Adult man. Flat and tired",
		`Boy of 12 with a "river" drawl, quick`:                        `Boy of 12 with a "river" drawl, quick`,
		`Old man, a '50s ferry announcer, warm`:                        `Old man, a '50s ferry announcer, warm`,
		`Old woman, a clipped "city"`:                                  `Old woman, a clipped "city"`,
	} {
		if got := described(from); got != want {
			t.Errorf("described(%q) = %q, want %q", from, got, want)
		}
	}
}

func TestEveryLimitSaysWhatItComesFrom(t *testing.T) {
	t.Parallel()
	numbers := reflect.ValueOf(productionLimits)
	check := func(name string, l limit) {
		if l.Value == 0 || l.Why == "" {
			t.Errorf("%s: %+v", name, l)
		}
	}
	for i := range numbers.NumField() {
		field := numbers.Field(i)
		if field.Kind() == reflect.Slice {
			for j := range field.Len() {
				v := field.Index(j)
				check(v.FieldByName("Profile").String(), v.FieldByName("Rate").Interface().(limit))
			}
		} else {
			check(numbers.Type().Field(i).Name, field.Interface().(limit))
		}
	}
	for _, look := range looksNow() {
		if look.Name == "" || look.Medium == "" || !strings.HasPrefix(look.Style(), look.Medium+"; ") {
			t.Errorf("the look %q is %q", look.Name, look.Style())
		}
	}
}

// crossing is a script with nothing wrong in it: a take of two shots in which Ines speaks, and one with narration.
func crossing() *Script {
	medium := Framing{"medium", "front", "ines"}
	shot := func(id, opens string, beats ...Beat) Shot {
		return Shot{ID: id, Opens: opens, Seconds: 9, Cast: []Cast{{Who: "tomas"}, {Who: "ines", Outfit: "coat"}}, Action: "The two wait.", Light: "pale fog", Camera: "still camera",
			Sound: "water", Beats: beats, Places: []Position{{Who: "ines", Place: "beside the post"}, {Who: "tomas", Place: "on the bench"}}, Opening: medium, Closing: medium, Closes: "Ines looks at the river"}
	}
	s := &Script{
		Title: "Crossing", Look: Look{Medium: "ink drawing"},
		Characters: []Character{
			{ID: "ines", Name: "Ines", Look: "a woman of 34", Outfits: []Outfit{{"night", []string{"white nightshirt"}, "a woman in a nightshirt"}, {"coat", []string{"green coat", "black boots"}, "a woman in a green coat"}}},
			{ID: "tomas", Name: "Tomas", Look: "a boy of 12"},
		},
		Voices:   []Voice{{ID: "ines", Name: "Ines", Of: "ines", Tells: true}, {ID: "tomas", Name: "Tomas", Of: "tomas"}, {ID: "speaker", Name: "the loudspeaker"}},
		Places:   []Place{{ID: "jetty", Name: "the jetty", Look: "a jetty in fog", Outdoors: true}},
		Props:    []Prop{{ID: "lantern", Name: "the lantern", Look: "a brass lantern"}},
		Points:   []StoryPoint{{ID: "point-1", Told: "announced", Summary: "The last ferry leaves."}},
		Chapters: []string{"Chapter 1"},
		Scenes: []Scene{{ID: "sc1", Chapter: 1, Place: "jetty", Shots: []Shot{
			shot("a", ByCut, Beat{Who: "ines", Does: "lifts the lantern", Line: "Nobody is coming back."}),
			shot("b", InTake, Beat{Who: "ines", Does: "turns"}, Beat{Who: "ines", Line: "The last ferry leaves at nine.", Voice: "speaker"}),
			shot("c", ByCut, Beat{Who: "tomas", Does: "stands up"}),
		}}},
	}
	s.Scenes[0].Shots[0].Props = []string{"lantern"}
	s.Scenes[0].Shots[1].Points = []string{"point-1"}
	return s
}

func TestABriefSendsWhatThePromptNumbers(t *testing.T) {
	t.Parallel()
	s := crossing()
	s.Places[0].Look = "a jetty in bright midday sun"
	s.Look.Light = "coastal sunlight"
	scene := &s.Scenes[0]
	scene.Shots[0].Light = "blue twilight"
	first := testcheck.Must(s.Brief(scene, 0))(t)
	if want := []Picture{{Of: "tomas"}, {"ines", "coat"}, {Of: "jetty"}, {Of: "lantern"}}; !slices.Equal(first.Pictures, want) || !slices.Equal(first.Voices, []string{"ines"}) {
		t.Errorf("sends %v and %v", first.Pictures, first.Voices)
	}
	for _, want := range []string{
		"<Subject 2> is Ines from <Picture 2>.", "<Subject 4> is the lantern from <Picture 4>", "] The two wait.",
		"still camera outdoors at <Subject 3>", "Lighting continuity: blue twilight", "<Subject 2> lifts the lantern",
		"<d>[English] Nobody is coming back.</d>", "By the closing frame, Ines looks at the river, in a medium view, waist up, of Ines from the front. Hold the final 1.5 seconds",
	} {
		if !strings.Contains(first.Prompt, want) {
			t.Errorf("the prompt lacks %q:\n%s", want, first.Prompt)
		}
	}
	for _, leak := range []string{"midday sun", "coastal sunlight", "green coat", "boy of 12", "inside <Subject"} {
		if strings.Contains(first.Prompt, leak) {
			t.Errorf("unwanted %q in shot prompt", leak)
		}
	}
	second := testcheck.Must(s.Brief(scene, 1))(t)
	if !strings.Contains(second.Prompt, "outdoors at <Subject 3>") || strings.Contains(second.Prompt, "room ambience") {
		t.Error("outdoor continuation moved indoors")
	}
	for _, want := range []string{
		"During the opening 0.917s", "Continuing seamlessly from Ines looks at the river with", "closed on, a medium view, waist up, of Ines from the front,",
		"<Subject 2> turns. No one speaks.", "water. Pure ambient environmental foley only.",
	} {
		if !strings.Contains(second.Prompt, want) {
			t.Errorf("the prompt lacks %q:\n%s", want, second.Prompt)
		}
	}
	if third := testcheck.Must(s.Brief(scene, 2))(t); !strings.Contains(third.Prompt, "By the closing frame, Ines looks at the river.\n") {
		t.Errorf("a shot that nothing continues is told a view to end on:\n%s", third.Prompt)
	}
	if len(second.Voices) > 0 || strings.Contains(second.Prompt, "leaves at nine") {
		t.Errorf("H3 is told a line that is recorded apart:\n%s", second.Prompt)
	}
	scene.Shots[2].Prompt = "<Subject 1> stands up. <Picture 9>"
	if _, err := s.Brief(scene, 2); err == nil || !strings.Contains(err.Error(), "<Picture 9>") {
		t.Errorf("a prompt for a picture that is not sent: %v", err)
	}
	scene.Shots[2].Prompt = "<Subject 1> stands up."
	if brief := testcheck.Must(s.Brief(scene, 2))(t); brief.Prompt != scene.Shots[2].Prompt {
		t.Errorf("a person's prompt became %q", brief.Prompt)
	}
}

func TestTheReviewFindsWhatWouldGoWrong(t *testing.T) {
	t.Parallel()
	if found := crossing().Review(); len(found) > 0 {
		t.Fatalf("a script with nothing wrong: %v", found)
	}
	recounted := crossing()
	recounted.Scenes[0].Shots[1].Beats[1].Line = "When the bell rang, she asked me to leave."
	if found := recounted.Review(); len(found) > 0 {
		t.Errorf("narration that tells what someone asked: %v", found)
	}
	plain := crossing()
	plain.Characters[0].Look = "a woman of 34 in a white nightshirt"
	for i := range plain.Scenes[0].Shots {
		plain.Scenes[0].Shots[i].Cast[1].Outfit, plain.Scenes[0].Shots[i].Action = "", "She waits in her nightshirt."
	}
	if found := plain.Review(); len(found) > 0 {
		t.Errorf("who has no outfit on wears what the look says: %v", found)
	}
	take := crossing()
	next := take.Scenes[0].Shots[1]
	next.Beats, next.Points = nil, nil
	take.Scenes[0].Shots = slices.Insert(take.Scenes[0].Shots, 2, slices.Repeat([]Shot{next}, 40)...)
	if found := take.Review(); len(found) > 0 {
		t.Errorf("a take of 42 shots: %v", found)
	}
	long := strings.TrimSpace(strings.Repeat("word ", 45)) + "."
	cases := []struct {
		code  string
		stops bool
		spoil func(s *Script, first, second *Shot)
	}{
		{"cannot_be_drawn", true, func(s *Script, first, _ *Shot) { first.Cast[1].Outfit = "gown" }},
		{"cannot_be_drawn", true, func(s *Script, _, _ *Shot) { s.Scenes[0].Place = "moon" }},
		{"cannot_be_drawn", true, func(s *Script, _, _ *Shot) { s.Voices = s.Voices[1:] }},
		{"too_much_to_send", true, func(s *Script, first, _ *Shot) { first.Props = slices.Repeat([]string{"lantern"}, 9) }},
		{"voice_of_nobody", true, func(s *Script, _, _ *Shot) { s.Voices[2].Of = "ghost" }},
		{"not_in_the_shot", true, func(s *Script, first, _ *Shot) { first.Beats[0].Who = "ghost" }},
		{"nobody_says_it", true, func(s *Script, _, second *Shot) { second.Beats[1].Who, second.Beats[1].Voice = "", "" }},
		{"no_such_voice", true, func(s *Script, _, second *Shot) { second.Beats[1].Voice = "ghost" }},
		{"book_in_the_line", false, func(s *Script, first, _ *Shot) { first.Beats[0].Line = "Nobody, she said, is coming." }},
		{"said_before", false, func(s *Script, first, second *Shot) { second.Beats[1].Line = first.Beats[0].Line }},
		{"longer_than_a_clip", true, func(s *Script, first, _ *Shot) { first.Beats[0].Line = long }},
		{"longer_than_a_clip", true, func(s *Script, _, second *Shot) { second.Seconds = 15 }},
		{"shorter_than_a_clip", false, func(s *Script, _, second *Shot) { second.Beats, second.Seconds = second.Beats[:1], 4 }},
		{"too_much_happens", false, func(s *Script, first, _ *Shot) { first.Events = make([]string, 4) }},
		{"spoken_and_narrated", false, func(s *Script, _, second *Shot) { second.Beats[0].Line = "Nine." }},
		{"continues_nothing", true, func(s *Script, first, _ *Shot) { first.Opens = InTake }},
		{"moves_in_before_a_continuation", false, func(s *Script, first, _ *Shot) { first.Camera = "The camera pushes in" }},
		{"moves_in_before_a_continuation", false, func(s *Script, first, _ *Shot) { first.Camera = "It holds, then eases very slowly closer to her face" }},
		{"moves_in_before_a_continuation", false, func(s *Script, first, _ *Shot) { first.Closing.Size, first.Opening.Size = "close", "medium" }},
		{"someone_is_gone", false, func(s *Script, _, second *Shot) { second.Cast = second.Cast[1:] }},
		{"clothes_change_in_a_take", true, func(s *Script, _, second *Shot) { second.Cast[1].Outfit = "night" }},
		{"nobody_says_where", false, func(s *Script, first, _ *Shot) { first.Places = first.Places[1:] }},
		{"wrong_clothes", false, func(s *Script, first, _ *Shot) { first.Action = "She waits in her thin nightshirt." }},
		{"wrong_clothes", false, func(s *Script, first, _ *Shot) {
			first.Cast, first.Action = first.Cast[1:], "She waits barefoot."
			s.Scenes[0].Shots[1].Cast = first.Cast
		}},
		{"asks_for_readable_text", false, func(s *Script, first, _ *Shot) { first.Action = "A sign reading CLOSED hangs there." }},
		{"light_on_a_body", false, func(s *Script, first, _ *Shot) { first.Action = "The flame on her face moves." }},
		{"cut_inside_a_shot", false, func(s *Script, first, _ *Shot) { first.Camera = "Cut to the river" }},
		{"voice_in_the_picture", false, func(s *Script, first, _ *Shot) { first.Sound = "narration over wind" }},
		{"film_effect", false, func(s *Script, first, _ *Shot) { first.Light = "flickering lamp" }},
		{"film_effect", false, func(s *Script, _, _ *Shot) { s.Places[0].Look = "a flickering jetty" }},
		{"negative_wording", false, func(s *Script, _, _ *Shot) { s.Characters[1].Look = "a boy without shoes" }},
		{"picture_of_more_than_a_person", false, func(s *Script, _, _ *Shot) { s.Characters[1].Look = "a boy holding a cat" }},
		{"prompt_without_the_line", false, func(s *Script, first, _ *Shot) { first.Prompt = "<Subject 2> waits." }},
		{"point_left_out", false, func(s *Script, _, second *Shot) { second.Points = nil }},
		{"point_not_heard", false, func(s *Script, _, second *Shot) { second.Beats = second.Beats[:1] }},
		{"point_not_heard", false, func(s *Script, _, second *Shot) {
			s.Points = append(s.Points, StoryPoint{ID: "point-2", Told: "spoken", Summary: "Nobody waits."})
			second.Points = append(second.Points, "point-2")
		}},
		{"point_recited", false, func(s *Script, _, second *Shot) { second.Beats[1].Line = "The last ferry leaves!" }},
		{"not_of_the_book", false, func(s *Script, first, _ *Shot) { first.Source = "She said what she had said to everybody that night." }},
		{"said_by_another", false, func(s *Script, first, _ *Shot) { first.Source = `"Nobody is coming back," said Tomas.` }},
		{"said_by_another", false, func(s *Script, first, _ *Shot) { first.Source = `Rain. "Nobody is coming back." Tomas whispered.` }},
		{"said_in_the_book", false, func(s *Script, first, second *Shot) {
			second.Source = `"The last ferry leaves at nine," she said.`
			s.Voices[0].Tells, s.Voices[2].Tells = false, true
		}},
	}
	for _, c := range cases {
		s := crossing()
		shots := s.Scenes[0].Shots
		c.spoil(s, &shots[0], &shots[1])
		found := s.Review()
		at := slices.IndexFunc(found, func(f Finding) bool { return f.Code == c.code })
		if at < 0 || found[at].Stops != c.stops || found[at].Detail == "" || found[at].Fix == "" {
			t.Errorf("%s is not found: %v", c.code, found)
		} else if (len(Stops(found)) > 0) != c.stops {
			t.Errorf("%s: stops %v", c.code, Stops(found))
		}
	}
}

// The light of four shots ended "in the corners and a h", where its 400 letters were used up.
func TestATextThatRanOutOfLettersEndsAtAClause(t *testing.T) {
	t.Parallel()
	const most = 400 // a light's
	full := func(text string) string { return text + strings.Repeat("x", most-len(text)) }
	for given, want := range map[string]string{
		full("From the lamp, and dim in the corners, a h"): "From the lamp, and dim in the corners",
		full("From the lamp and a h"):                      "From the lamp and a",
		"From the lamp, and a h":                           "From the lamp, and a h",
		full("From the lamp, beside Mr. Gray and h"):       "From the lamp",
	} {
		answer := stageAnswer{Light: given}
		if trim(reflect.ValueOf(&answer), ""); answer.Light != want {
			t.Errorf("%q became %q, want %q", given, answer.Light, want)
		}
	}
}

func TestAStoryWithoutPeopleCastsNobody(t *testing.T) {
	t.Parallel()
	for ids, want := range map[string]string{"ines": `"cast":{"items":{"enum":["ines"],"type":"string"},"maxItems":6`, "": `"cast":{"items":{"type":"string"},"maxItems":0`} {
		schema := string(testcheck.Must(json.Marshal(shapeOf(reflect.TypeFor[shotAnswer](), "", map[string][]string{"cast": strings.Fields(ids)}, nil)))(t))
		if !strings.Contains(schema, want) {
			t.Errorf("with the characters %q the schema lacks %s: %s", ids, want, schema)
		}
	}
}

func TestAServersModelIsAskedForJSON(t *testing.T) {
	t.Parallel()
	replies := []string{
		`{"choices":[{"message":{"reasoning_content":"separate","content":"{}"}}]}`,
		`{"choices":[{"finish_reason":"length","message":{"content":"{}"}}],"usage":{"completion_tokens":8193}}`,
		`{"choices":[{"finish_reason":"length","message":{"content":"{"}}]}`,
		`{"choices":[{"finish_reason":"content_filter","message":{"content":"{}"}}]}`,
		`{"choices":[]}`,
	}
	var got struct {
		Model     string `json:"model"`
		Remaining bool   `json:"use_remaining_context"`
		MaxTokens *int   `json:"max_tokens"`
		Template  struct {
			Thinking *bool `json:"enable_thinking"`
		} `json:"chat_template_kwargs"`
		ResponseFormat struct {
			JSONSchema struct {
				Schema json.RawMessage `json:"schema"`
			} `json:"json_schema"`
		} `json:"response_format"`
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if len(replies) == 0 || r.URL.Path != "/v1/chat/completions" || r.Header.Get("Authorization") != "Bearer key" {
			http.Error(w, "no model is loaded", http.StatusServiceUnavailable)
			return
		}
		testcheck.NoError(t, json.NewDecoder(r.Body).Decode(&got))
		testcheck.Must(io.WriteString(w, replies[0]))(t)
		replies = replies[1:]
	}))
	defer server.Close()
	st := Studio{Client: server.Client(), Server: server.URL, Key: "key"}
	ask := st.Chat("qwen")
	schema := shapeOf(reflect.TypeFor[framingAnswer](), "", map[string][]string{"sizes": {"wide"}, "sides": {"front"}, "subjects": {"b", "a", "b"}}, nil)
	if answer := testcheck.Must(ask(context.Background(), "rules", "about", schema))(t); answer != "{}" || got.Model != "qwen" || got.Template.Thinking == nil || *got.Template.Thinking || !got.Remaining || got.MaxTokens != nil {
		t.Errorf("answered %q as %+v", answer, got)
	}
	want := `{"additionalProperties":false,"properties":{"size":{"enum":["wide"],"type":"string"},"side":{"enum":["front"],"type":"string"},"subject":{"enum":["a","b"],"type":"string"}},"required":["size","side","subject"],"type":"object"}`
	if sent := string(got.ResponseFormat.JSONSchema.Schema); sent != want {
		t.Errorf("the schema is %s", sent)
	}
	for _, reason := range []string{"the answer was cut off at 8193 tokens", "the answer was cut off", "qwen ended the answer with content_filter", "qwen gave no answer", "no model is loaded"} {
		if _, err := ask(t.Context(), "rules", "about", schema); err == nil || !strings.HasSuffix(strings.TrimSpace(err.Error()), reason) {
			t.Errorf("got %v, want %q", err, reason)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := ask(ctx, "rules", "about", schema); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled writer returned %v", err)
	}
}

func testPromptCompiler(t *testing.T) {
	t.Parallel()
	s := crossing()
	s.Characters[1].Look = "a boy in a dark wool coat, single figure on a clean neutral grey studio backdrop"
	s.Characters = append(s.Characters, Character{ID: "morris", Name: "Sergeant-Major Morris", Look: "tall burly soldier in dress uniform, clean neutral gray studio backdrop"})
	scene := &s.Scenes[0]
	scene.Shots[0].Layout = "jetty: dark timber planks running into fog."
	scene.Shots[0].Places = []Position{
		{Who: "tomas", Place: "standing by the post", Posture: "standing by the post"},
	}
	// Shot 1 continues shot 0: tomas is already on screen, morris enters newly.
	scene.Shots[1].Layout = "jetty: dark timber planks running into fog."
	scene.Shots[1].Cast = append(scene.Shots[1].Cast, Cast{Who: "morris"})
	scene.Shots[1].Places = []Position{
		{Who: "tomas", Place: "still by the post", Posture: "slumped"},
		{Who: "morris", Place: "at the gate", Posture: "standing tall"},
	}

	first := testcheck.Must(s.Brief(scene, 0))(t)
	if strings.Contains(first.Prompt, "studio backdrop") {
		t.Errorf("portrait studio boilerplate leaked into subject_definitions:\n%s", first.Prompt)
	}
	summaryPart, _, _ := strings.Cut(first.Prompt, "\n\nretention_analysis:")
	if strings.Contains(summaryPart, "pale fog ink drawing") {
		t.Errorf("style/light duplicated inside summary section:\n%s", summaryPart)
	}
	if strings.Contains(first.Prompt, "standing by the post, standing by the post") {
		t.Errorf("duplicate Place==Posture emitted:\n%s", first.Prompt)
	}
	if !strings.Contains(first.Prompt, "After speaking, lips remain closed in quiet ambient silence.") {
		t.Errorf("short spoken shot missing quiet-tail guard:\n%s", first.Prompt)
	}

	second := testcheck.Must(s.Brief(scene, 1))(t)
	if strings.Contains(second.Prompt, "studio backdrop") {
		t.Errorf("entrant brought a portrait background: %s", second.Prompt)
	}
	if strings.Contains(second.Prompt, "jetty: dark timber planks running into fog.") {
		t.Errorf("continuation shot repeated full Layout:\n%s", second.Prompt)
	}
	if strings.Contains(second.Prompt, "still by the post") {
		t.Errorf("continuation shot re-emitted already-present actor position:\n%s", second.Prompt)
	}
	if !strings.Contains(second.Prompt, "at the gate, standing tall") {
		t.Errorf("continuation shot dropped newly entering actor position:\n%s", second.Prompt)
	}
	if !strings.Contains(second.Prompt, "All characters keep their mouths closed in quiet ambient atmosphere.") {
		t.Errorf("silent continuation shot missing closed-mouths guard:\n%s", second.Prompt)
	}
}
