package bookstudio

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/sampling"
	"overgo/internal/testcheck"
)

// ferry is a story that opens ahead of itself: Ines is on the jetty in her coat before she wakes in her nightclothes.
const ferry = `THE LAST CROSSING
by nobody

Chapter 1

I stood on the jetty in my green coat, and the ferry was gone.

It had begun an hour earlier.

I woke in the boathouse in my nightshirt. Tomas was at the window.

"The bell," he said, "it is ringing by itself."

I put on my green coat and took the lantern.

Chapter 2

ATTENTION ALL PASSENGERS. THE LAST FERRY LEAVES AT NINE.

"Run!" Tomas shouted. We ran down to the jetty.`

// model is a language model whose answers are written here. Each question takes the next answer to its rules.
type model struct {
	t       *testing.T
	answers map[string][]string
	asked   []string
	said    []string // what the run told whoever listens
	book    string   // the story it is asked about: the ferry's when empty
}

func (m *model) ask(_ context.Context, rules, about string, schema map[string]any, _ ...string) (string, error) {
	// Overgo makes a grammar of each schema: a shape it cannot take would stop the first question of a real run.
	testcheck.Must(sampling.JSONSchemaToGrammar(testcheck.Must(json.Marshal(schema))(m.t)))(m.t)
	first, _, _ := strings.Cut(rules, "\n")
	m.asked = append(m.asked, about)
	left := m.answers[first]
	if len(left) == 0 {
		return "", fmt.Errorf("nothing is written for %q", first)
	}
	m.answers[first] = left[1:]
	return left[0], nil
}

func opening(rules string) string {
	first, _, _ := strings.Cut(rules, "\n")
	return first
}

const (
	inView  = `"in_view":["wet_planks","post"],"things":[],"opening":{"size":"wide","side":"front","subject":"ines"},"closing":{"size":"medium","side":"side","subject":"ines"},"readable":[]`
	written = `{"action":"She waits beside the post.","beats":[{"who":"ines","does":"waits","feels":"calm","line":"","voice":"","tone":""}],"people":[{"who":"ines","place":"","posture":"standing"}],"sound":"wind","closes":"Ines stands beside the post"}`
)

func stageRow(at ...string) string {
	var places []string
	for _, who := range at {
		places = append(places, fmt.Sprintf(`{"who":%q,"place":"beside the post"}`, who))
	}
	return `{"camera":"still camera","light":"pale fog",` + inView + `,"at":[` + strings.Join(places, ",") + `]}`
}

func stageOf(rows ...string) string {
	return `{"landmarks":[{"id":"the post","place":"at the end of the jetty, beside Tomas"},{"id":"bell","place":"on the wall, brightly lit"}],"light":"from the left","up_and_down":"","shots":[` + strings.Join(rows, ",") + `]}`
}

func ferryModel(t *testing.T) *model {
	return &model{t: t, answers: map[string][]string{
		opening(peopleRules): {
			`{"title":"The Last Crossing","people":[{"name":"Ines","description":"a ferry hand","seen":true,"speaks":true,"animal":false,"tells":true,"look":"a woman of 34 in a green coat","voice":"34-year-old woman, low; 'I have crossed it.'","tone":"dry","sample":"I have crossed this river more often than I have slept."},
			  {"name":"Tomas","description":"her brother","seen":true,"speaks":true,"animal":false,"tells":false,"look":"a boy of 12","voice":"12-year-old boy, quick","tone":"eager","sample":"Nobody ever believes me about the bell."}]}`,
			`{"title":"","people":[{"name":"Harbour Speaker","description":"the loudspeaker","seen":false,"speaks":true,"animal":false,"tells":false,"look":"","voice":"adult man, flat","tone":"cold","sample":"Attention, the last ferry leaves at nine."}]}`,
		},
		opening(outfitRules): {
			// The first answer has the coat in both, as models do when a story opens with it.
			`{"outfits":[{"name":"night","paragraph":2,"garments":["white nightshirt","green coat"],"put_on":[],"look":"a woman in a nightshirt and a coat"},{"name":"coat","paragraph":6,"garments":["white nightshirt","green coat"],"put_on":["green coat"],"look":"a woman in a green coat"}]}`,
			`{"outfits":[{"name":"night","paragraph":2,"garments":["white nightshirt"],"put_on":[],"look":"a woman in a nightshirt"},{"name":"coat","paragraph":6,"garments":["white nightshirt","green coat"],"put_on":["green coat"],"look":"a woman in a green coat"}]}`,
		},
		opening(placeRules): {
			`{"places":[{"name":"The Jetty","first":3,"outdoors":true,"ahead":true,"people":["ines"],"look":"an empty jetty in flickering light"},{"name":"Boathouse","first":3,"outdoors":false,"ahead":false,"people":["ines","tomas"],"look":"a wooden room"}]}`,
			`{"places":[{"name":"the jetty","first":7,"outdoors":true,"ahead":false,"people":["ines"],"look":"another look of it"},{"name":"The Path","first":8,"outdoors":true,"ahead":false,"people":["tomas"],"look":"a path"},{"name":"The Jetty (After the Bell)","first":8,"outdoors":true,"ahead":false,"people":["tomas"],"look":"a third look of it"}]}`,
		},
		opening(pointRules): {
			`{"points":[{"paragraph":2,"told":"narrated","summary":"The ferry is gone."},{"paragraph":5,"told":"spoken","summary":"The bell rings by itself."}]}`,
			`{"points":[{"paragraph":7,"told":"announced","summary":"The last ferry leaves at nine."}]}`,
		},
		opening(shotRules): {
			`{"title":"Gone","shots":[{"first":3,"events":["Ines looks at the water"],"cast":["ines"],"continues":false}]}`,
			`{"title":"The bell","shots":[{"first":3,"events":["Ines wakes"],"cast":["ines","tomas"],"continues":false},{"first":5,"events":["Tomas points"],"cast":["ines"],"continues":true},{"first":6,"events":["Ines takes the lantern from Tomas"],"cast":["ines"],"continues":true}]}`,
			`{"title":"Too late","shots":[{"first":7,"events":["They run"],"cast":["ines","tomas"],"continues":true},{"first":8,"events":["Ines stops"],"cast":["ines"],"continues":true}]}`,
		},
		opening(stageRules): {
			stageOf(stageRow("ines")),
			// The first shot is continued, so its camera keeps its distance.
			stageOf(strings.NewReplacer("wide", "medium", "pale fog", "empty").Replace(stageRow("ines", "tomas")), stageRow("ines", "tomas"), strings.Replace(stageRow("ines", "tomas"), "pale fog", "", 1)),
			stageOf(stageRow("ines", "tomas"), stageRow("ines")),
		},
	}}
}

func outlined(t *testing.T, m *model) *Script {
	return testcheck.Must(Outline(context.Background(), testcheck.Must(ReadBook(cmp.Or(m.book, ferry)))(t), Wishes{Look: Look{Medium: "ink drawing"}, Notes: "The coat is green."}, m.ask, func(line string) { m.said = append(m.said, line) }))(t)
}

// changes are what the questions after the first say has to change in the answer before them: of each, the first sentence
// of every line.
func changes(asked []string) []string {
	var all []string
	for _, q := range asked[1:] {
		_, change, _ := strings.Cut(q, "WHAT HAS TO CHANGE IN IT:\n")
		var lines []string
		for line := range strings.SplitSeq(change, "\n") {
			sentence, _, _ := strings.Cut(line, ". ")
			lines = append(lines, sentence)
		}
		all = append(all, strings.Join(lines, "; "))
	}
	return all
}

// sceneOf is the one scene a stretch is divided into, which it puts into the script as Outline does before it plans it.
func (o *outliner) sceneOf(t *testing.T, each stretch) *Scene {
	scenes := testcheck.Must(o.divide(context.Background(), each, map[int][]string{}))(t)
	if len(scenes) != 1 {
		t.Fatalf("%d scenes for %d shots", len(scenes), each.shots)
	}
	o.script.Scenes = append(o.script.Scenes, scenes[0].scene)
	return &scenes[0].scene
}

// writeAll has every shot written that is not, as the steps of a film do it one by one, and counts them.
func (s *Script) writeAll(ask Ask) (int, error) {
	written := 0
	for i := range s.Scenes {
		for n := range s.Scenes[i].Shots {
			if s.Scenes[i].Shots[n].Action != "" {
				continue
			}
			if err := s.write(context.Background(), ask, nil, &s.Scenes[i], n, ""); err != nil {
				return written, err
			}
			written++
		}
	}
	return written, nil
}

func TestABookBecomesPlannedShots(t *testing.T) {
	t.Parallel()
	m := ferryModel(t)
	s := outlined(t, m)
	var got []string
	for _, scene := range s.Scenes {
		for n, shot := range scene.Shots {
			got = append(got, fmt.Sprintf("%s %s %s %v %v %s", shot.ID, scene.Place, shot.Opens, shot.Cast, shot.Points, s.framing(scene.opening(n), scene.Place)))
		}
	}
	want := []string{
		// The jetty of the opening is the one of the second chapter, and she already has the coat on.
		"ch1-sc1-sh01 the-jetty fade [{ines coat}] [point-1] a wide view that takes in the place around Ines from the front",
		"ch1-sc2-sh01 boathouse dissolve [{ines night} {tomas }] [] a medium view, waist up, of Ines from the front",
		"ch1-sc2-sh02 boathouse take [{ines night} {tomas }] [point-2] a medium view, waist up, of Ines from the side",
		// Her clothes change, so the take ends whatever the model wants.
		"ch1-sc2-sh03 boathouse cut [{ines coat} {tomas }] [] a wide view that takes in the place around Ines from the front",
		"ch2-sc1-sh01 the-jetty fade [{ines coat} {tomas }] [point-3] a wide view that takes in the place around Ines from the front",
		"ch2-sc1-sh02 the-jetty cut [{ines coat}] [] a wide view that takes in the place around Ines from the front",
	}
	if !slices.Equal(got, want) {
		t.Errorf("got:\n%s\nwant:\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
	if s.Title != "The Last Crossing" || len(s.Places) != 2 || s.teller().ID != "ines" || s.voice("harbour-speaker").Of != "" {
		t.Errorf("title %q, places %v, voices %v", s.Title, s.Places, s.Voices)
	}
	if layout := s.Scenes[0].Shots[0].Layout; layout != "the post: at the end of the jetty. wet planks." {
		t.Errorf("the layout names what is not in view, or misses what is: %q", layout)
	}
	// The scene's light, until something changes it.
	if in := s.Scenes[1].Shots; in[0].Light != "from the left" || in[1].Light != "pale fog" || in[2].Light != "pale fog" {
		t.Errorf("the light of the boathouse is %q, %q, %q", in[0].Light, in[1].Light, in[2].Light)
	}
	divided := slices.IndexFunc(m.asked, func(q string) bool { return strings.Contains(q, "BEFORE: the film starts here") })
	if q := m.asked[divided]; !strings.Contains(q, "CAST:\n- ines: ") || strings.Contains(q, "- tomas: ") {
		t.Errorf("a scene is offered someone who is not there: %s", q)
	}
	// "He" at the start of a scene is whoever the paragraph before it names. Another chapter is another matter.
	for _, before := range []string{"BEFORE: (told ahead of its time) Ines looks at the water. Its last paragraph: I stood on the jetty in my green coat, and the ferry was gone.\n", "BEFORE: Ines takes the lantern from Tomas\n"} {
		if !slices.ContainsFunc(m.asked, func(q string) bool { return strings.Contains(q, before) }) {
			t.Errorf("no scene is told %q", before)
		}
	}
	if sounds := s.voice("ines").Profile; sounds != "34-year-old woman, low" {
		t.Errorf("a voice is described with what it says: %q", sounds)
	}
	if look := s.place("the-jetty").Look; look != "an empty jetty in steady light" {
		t.Errorf("a place is described with what H3 draws badly: %q", look)
	}
	// The model is told why its first list of clothes was not taken, and what the director wants.
	if again := m.asked[2]; !strings.Contains(again, `"night" has the coat, which is put on later, in paragraph 6`) || !strings.HasPrefix(again, "THE DIRECTOR'S NOTES") {
		t.Errorf("the second question about clothes: %s", again)
	}
	if places := m.asked[3]; !strings.Contains(places, `Paragraph 3 says "hour earlier"`) {
		t.Errorf("the places are asked for without the jump in time: %s", places)
	}
}

func TestWhatTheReviewWouldFindIsAskedForAgain(t *testing.T) {
	t.Parallel()
	const point = `{"paragraph":2,`
	for reason, spoil := range map[string]struct{ rules, was, is string }{
		`The look of Tomas: it says "holding"`:                                               {peopleRules, "a boy of 12", "a boy of 12 holding a rope"},
		`The look of Tomas: it says "vintage"`:                                               {peopleRules, "a boy of 12", "a boy of 12 in a vintage coat"},
		`The look of The Jetty: it says "without boats"`:                                     {placeRules, "flickering light", "flickering light, without boats"},
		`The look of The Jetty names Ines`:                                                   {placeRules, "flickering light", "flickering light, where Ines waits"},
		`nobody is at "Boathouse", and its paragraphs name Tomas`:                            {placeRules, `["ines","tomas"]`, `[]`},
		"the list was full after 16 points, the last of paragraph 5: list the six to twelve": {pointRules, point, strings.Repeat(point+`"told":"seen","summary":"Fog."},`, limitsNow().PointsAtOnce.count()-2) + point},
	} {
		m := ferryModel(t)
		answers := m.answers[opening(spoil.rules)]
		m.answers[opening(spoil.rules)] = slices.Insert(answers, 0, strings.Replace(answers[0], spoil.was, spoil.is, 1))
		outlined(t, m)
		if !slices.ContainsFunc(m.asked, func(q string) bool { return strings.Contains(q, reason) }) {
			t.Errorf("not asked again because %s: %q", reason, m.said)
		}
	}
}

// A model said that someone wears a morning dress from the second chapter on, and they had it on in the first evening.
func TestClothesAreWornFromThePartThatNamesThem(t *testing.T) {
	t.Parallel()
	m := &model{t: t, answers: map[string][]string{opening(outfitRules): {
		`{"outfits":[{"name":"scarf","paragraph":9,"garments":["coat","scarf"],"put_on":["scarf"],"look":"a woman in a coat and a scarf"}]}`,
		`{"outfits":[{"name":"coat","paragraph":8,"garments":["coat"],"put_on":[],"look":"a woman in a coat"},{"name":"scarf","paragraph":9,"garments":["coat","scarf"],"put_on":["scarf"],"look":"a woman in a coat and a scarf"}]}`,
	}}}
	o := &outliner{script: &Script{Characters: []Character{{ID: "ines", Name: "Ines"}}}, ask: m.ask, say: func(string) {}, changes: map[string][]change{}}
	testcheck.NoError(t, o.dress(context.Background(), []Paragraph{{Number: 7, Text: "Morning came."}, {Number: 8, Text: "Ines wore her coat."}, {Number: 9, Text: "Ines put on a scarf."}}))
	for paragraph, want := range map[int]string{6: "", 7: "coat", 8: "coat", 9: "scarf"} {
		if got := o.wears("ines", paragraph); got != want {
			t.Errorf("at paragraph %d she wears %q, want %q", paragraph, got, want)
		}
	}
	if !strings.Contains(m.asked[1], "they put on scarf in paragraph 9: begin the list with an entry") {
		t.Errorf("not asked for what she wore before: %s", m.asked[1])
	}
}

// A cat that every other paragraph named was left out of the people, and drawn without a picture.
func TestWhoIsNamedOftenIsAskedAfterOnce(t *testing.T) {
	t.Parallel()
	ines := `{"title":"","people":[{"name":"Ines","description":"","seen":true,"speaks":false,"animal":false,"tells":true,"look":"a woman","voice":"woman","tone":"","sample":"So it was."}]}`
	m := &model{t: t, answers: map[string][]string{opening(peopleRules): {ines, ines}}}
	o := &outliner{script: &Script{}, ask: m.ask, say: func(string) {}}
	testcheck.NoError(t, o.cast(context.Background(), []Paragraph{{Number: 1, Text: "Ines sat, and Ines called Ines. In came Pilot. She fed Pilot, and Pilot’s dish was full, which I’m sure I’m glad I’m told."}, {Number: 2, Text: "Over the water lay Lisbon."}}))
	if len(m.asked) != 2 || !strings.Contains(m.asked[1], "the paragraphs often name Pilot: whoever") {
		t.Errorf("asked %q", m.asked)
	}
}

// A narrator who says nothing aloud has a voice all the same, and who tells the story is settled by the first part of the book.
func TestOneVoiceTellsTheStory(t *testing.T) {
	t.Parallel()
	m := ferryModel(t)
	people := m.answers[opening(peopleRules)]
	silent := `{"name":"The Narrator","description":"tells the story","seen":false,"speaks":false,"animal":false,"tells":true,"look":"","voice":"","tone":"","sample":""}`
	first := strings.Replace(strings.Replace(people[0], `"tells":true`, `"tells":false`, 1), `]}`, ","+silent+`]}`, 1)
	m.answers[opening(peopleRules)] = []string{
		first,
		strings.Replace(first, `"look":"","voice":"","tone":"","sample":""`, `"look":"","voice":"60-year-old man, warm","tone":"calm","sample":"This is how it was."`, 1),
		strings.Replace(people[1], `"tells":false`, `"tells":true`, 1),
	}
	s := outlined(t, m)
	var tell []string
	for _, voice := range s.Voices {
		if voice.Tells {
			tell = append(tell, voice.ID)
		}
	}
	if !slices.Equal(tell, []string{"the-narrator"}) || s.voice("harbour-speaker") == nil {
		t.Errorf("the story is told by %v, among %+v", tell, s.Voices)
	}
	why := "The Narrator speaks, tells the story or is not seen: give them a voice and a sample"
	if !strings.Contains(m.asked[1], why) || m.said[1] != "asked again: "+why {
		t.Errorf("asked again without the reason: %s, or without saying so: %q", m.asked[1], m.said)
	}
	if !slices.ContainsFunc(m.asked, func(q string) bool { return strings.Contains(q, "The Narrator tells the story.\n\nPARAGRAPHS") }) {
		t.Error("the second part is read without knowing who tells the story")
	}
}

func TestShotsAreWrittenUntilTheReviewFindsNothing(t *testing.T) {
	t.Parallel()
	m := ferryModel(t)
	s := outlined(t, m)
	narrated := strings.Replace(written, `"line":"","voice":"","tone":""`, `"line":"\"The ferry was gone,\" I said, sadly.","voice":"ines","tone":"flat"`, 1)
	dated := strings.Replace(narrated, "She waits", "Under a flickering vintage lamp and an analog sign she waits", 1)
	m.answers[opening(clipRules)] = []string{dated, strings.Replace(narrated, "She waits", "Under a flickering vintage lamp she waits", 1), dated}
	m.asked = nil
	if n, err := s.writeAll(m.ask); err == nil || n != 1 {
		t.Fatalf("%d shots written before the model had nothing more to say: %v", n, err)
	}
	shot := s.Scenes[0].Shots[0]
	if shot.Action != "Under a steady vintage lamp she waits beside the post. Everyone's lips stay closed." || shot.Beats[0].Line != "The ferry was gone." || shot.Places[0].Posture != "standing" {
		t.Errorf("the answer with the least wrong was not kept: %+v", shot)
	}
	if again := m.asked[1]; !strings.Contains(again, "YOUR LAST ANSWER") || !strings.Contains(again, `it says "analog"`) || !strings.Contains(m.asked[0], "narrated: The ferry is gone.") {
		t.Errorf("asked again without the reason: %s", again)
	}
	m.answers[opening(clipRules)] = slices.Repeat([]string{written}, 20)
	m.asked = nil
	testcheck.Must(s.writeAll(m.ask))(t)
	for i := range s.Scenes {
		for n := range s.Scenes[i].Shots {
			testcheck.Must(s.Brief(&s.Scenes[i], n))(t)
		}
	}
}

// What the plan of a scene fixes is asked of the plan again, and not of whoever writes the shot.
func TestAPlanIsMendedBeforeItsShotsAreWritten(t *testing.T) {
	t.Parallel()
	for reason, spoil := range map[string]func(string) string{
		`it says "sign reading FULL"`: func(plan string) string {
			return strings.Replace(plan, "at the end of the jetty", "on the wall, a sign reading FULL", 1)
		},
		"shot 1: The camera moves in": func(plan string) string { return strings.Replace(plan, "still camera", "slow push in", 1) },
	} {
		m := ferryModel(t)
		plans := m.answers[opening(stageRules)]
		m.answers[opening(stageRules)] = slices.Insert(plans, 1, spoil(plans[1]))
		s := outlined(t, m)
		if found := s.reviewPlan(&s.Scenes[1], 0); len(found) > 0 {
			t.Errorf("the plan keeps what was found in it: %v", found)
		}
		if !slices.ContainsFunc(m.asked, func(q string) bool { return strings.Contains(q, "SHOT 1. cast") && strings.Contains(q, reason) }) {
			t.Errorf("the plan is not asked again because %s", reason)
		}
		s.Scenes[1].Shots[0].Camera = "slow push in on a sign reading FULL"
		m.answers[opening(clipRules)] = []string{written}
		m.asked = nil
		testcheck.NoError(t, s.write(context.Background(), m.ask, nil, &s.Scenes[1], 0, ""))
		if len(m.asked) != 1 {
			t.Errorf("a shot was asked for %d times over what its writer cannot change", len(m.asked))
		}
	}
}

func TestAPersonHasAShotRewritten(t *testing.T) {
	t.Parallel()
	m := ferryModel(t)
	s := outlined(t, m)
	m.answers[opening(clipRules)] = slices.Repeat([]string{written}, 20)
	testcheck.Must(s.writeAll(m.ask))(t)
	s.Scenes[0].Shots[0].Seconds, s.Scenes[0].Shots[0].Points, s.Scenes[1].Shots[1].Points = 11, nil, nil
	m.answers[opening(clipRules)] = []string{strings.Replace(written, "waits", "kneels", 1)}
	m.asked = nil
	testcheck.NoError(t, s.Rewrite(context.Background(), m.ask, "ch1-sc1-sh01", "Let her kneel."))
	if shot := s.Scenes[0].Shots[0]; shot.Action != "She kneels beside the post." || shot.Seconds != 11 {
		t.Errorf("rewritten as %+v", shot)
	}
	if !strings.Contains(m.asked[0], "She waits beside the post.") || !strings.Contains(m.asked[0], "Let her kneel.") {
		t.Errorf("asked without the shot or the wish: %s", m.asked[0])
	}
	moved := strings.Replace(written, `"place":""`, `"place":"at the boathouse door"`, 1)
	m.answers[opening(clipRules)] = []string{moved, moved}
	testcheck.NoError(t, s.Rewrite(context.Background(), m.ask, "ch1-sc1-sh01", "Put her at the boathouse door."))
	testcheck.NoError(t, s.Rewrite(context.Background(), m.ask, "ch1-sc2-sh02", "Put her at the boathouse door."))
	if at := s.Scenes[0].Shots[0].Places[0]; at.Place != "at the boathouse door" {
		t.Errorf("she is still %s", at.Place)
	}
	if at := s.Scenes[1].Shots[1].Places[0]; at.Place != "beside the post" {
		t.Errorf("she starts %s, and the take she is in left her beside the post", at.Place)
	}
	if err := s.Rewrite(context.Background(), m.ask, "ch9", "x"); err == nil {
		t.Error("a shot that is not there was rewritten")
	}
}

func TestAnAnswerThatCannotBeUsedIsAnError(t *testing.T) {
	t.Parallel()
	refuse := func(*pointAnswer) error { return errors.New("not this") }
	q := question[pointAnswer]{rules: pointRules, choices: map[string][]string{"tellings": keys(tellings)}, check: refuse}
	m := &model{t: t, answers: map[string][]string{opening(pointRules): slices.Repeat([]string{`{"points":[]}`, `not JSON`, `{"points":[]}`}, 2)}}
	if _, err := q.put(context.Background(), m.ask); err == nil || !strings.Contains(err.Error(), "no usable answer in 6: not this") {
		t.Errorf("got %v", err)
	}
	if !strings.Contains(m.asked[1], "not this") || m.asked[3] != m.asked[0] {
		t.Errorf("the model is not told what was wrong, or is not asked anew: %q", m.asked)
	}
	// One that could be better is taken in the end, and the run says what is still wrong with it.
	q.check = func(*pointAnswer) error { return better{errors.New("say more")} }
	q.say = func(line string) { m.said = append(m.said, line) }
	m.answers[opening(pointRules)] = slices.Repeat([]string{`{"points":[]}`}, 3)
	if _, err := q.put(context.Background(), m.ask); err != nil || m.said[len(m.said)-1] != "taken as it is: say more" {
		t.Errorf("an answer that could be better: %v, and the run says %q", err, m.said)
	}
}

// A number of a model is held to what its question is about twice. The grammar that Overgo makes of the question's schema
// leaves the model no other, and an answer from elsewhere is refused before anything is read by its numbers: a shot at
// paragraph 5000 ended the server, an outfit at one was worn from the beginning of its part, and a place whose second entry
// came too early was left without a paragraph.
func TestANumberOfAnAnswerIsOneOfItsQuestions(t *testing.T) {
	t.Parallel()
	const end = 256 // the token that ends an answer; every byte is one before it
	pieces := make([][]byte, end+1)
	for i := range end {
		pieces[i] = []byte{byte(i)}
	}
	vocabulary := testcheck.Must(sampling.NewGBNFVocabulary(pieces, []int{end}, nil))(t)
	// writes is why a model that is held to a schema cannot write a text as its whole answer.
	writes := func(schema map[string]any, text string) error {
		source := testcheck.Must(sampling.JSONSchemaToGrammar(testcheck.Must(json.Marshal(schema))(t)))(t)
		grammar := testcheck.Must(vocabulary.Compile(source, "root", sampling.GBNFLazyOptions{}))(t)
		sampler := testcheck.Must(sampling.New(sampling.Config{Temperature: 0.7, TopK: 20, TopP: 0.8, GBNF: grammar}))(t)
		for _, b := range []byte(text) {
			if err := sampler.AcceptToken(int(b)); err != nil {
				return err
			}
		}
		return sampler.AcceptToken(end)
	}
	people := []Character{{ID: "ines", Name: "Ines", Look: "a woman of 34"}, {ID: "tomas", Name: "Tomas", Look: "a boy of 12"}}
	part := []Paragraph{{Number: 3, Text: "Ines wore a coat."}, {Number: 4, Text: "Tomas waited."}, {Number: 5, Text: "Ines put on a scarf."}, {Number: 6, Text: "The bell rang."}}
	const place = `{"name":%q,"first":%d,"outdoors":false,"ahead":false,"people":["ines","tomas"],"look":"a wooden room"}`
	for name, asks := range map[string]struct {
		rules, answer string // the answer with a number of its second entry open
		put           func(o *outliner) error
	}{
		"places": {placeRules, `{"places":[` + fmt.Sprintf(place, "The Boathouse", 3) + "," + strings.Replace(place, "%q", `"The Loft"`, 1) + `]}`,
			func(o *outliner) error { _, err := o.places(context.Background(), 1, part); return err }},
		"points": {pointRules, `{"points":[{"paragraph":3,"told":"seen","summary":"Fog."},{"paragraph":%d,"told":"seen","summary":"Rain."}]}`,
			func(o *outliner) error { return o.points(context.Background(), part, map[int][]string{}) }},
		"outfits": {outfitRules, `{"outfits":[{"name":"coat","paragraph":3,"garments":["green coat","scarf"],"put_on":[],"look":"a woman in a green coat"},{"name":"scarf","paragraph":%d,"garments":["green coat","scarf"],"put_on":["scarf"],"look":"a woman in a coat and a scarf"}]}`,
			func(o *outliner) error { return o.dress(context.Background(), part) }},
		"shots": {shotRules, `{"title":"Fog","shots":[{"first":3,"events":["Ines waits"],"cast":["ines"],"continues":false,"leaves":[]},{"first":%d,"events":["Tomas nods"],"cast":["tomas"],"continues":false,"leaves":[]}]}`,
			func(o *outliner) error {
				_, err := o.divide(context.Background(), stretch{chapter: 1, place: "room", people: []string{"ines", "tomas"}, paragraphs: part, shots: 2}, map[int][]string{})
				return err
			}},
	} {
		for number, one := range map[int]bool{5: true, 6: true, 2: false, 7: false, 0: false, -5: false, 5000: false} {
			answer := fmt.Sprintf(asks.answer, number)
			taken := false
			o := &outliner{say: func(string) {}, changes: map[string][]change{}, anew: map[string]bool{}, script: &Script{Characters: people, Places: []Place{{ID: "room", Name: "The Room"}}},
				ask: func(_ context.Context, _, _ string, schema map[string]any, _ ...string) (string, error) {
					taken = writes(schema, answer) == nil
					return answer, nil
				}}
			if err := asks.put(o); (err == nil) != one || taken != one || err != nil && !strings.Contains(err.Error(), "paragraph") {
				t.Errorf("%s: a number of %d for the paragraphs 3 to 6: a model can write it %t, and the answer gives %v", name, number, taken, err)
			}
		}
	}
	// The second jetty comes before the path that is named after it. Joined first, the path was a place without a paragraph.
	o := &outliner{say: func(string) {}, script: &Script{Characters: people}, ask: func(context.Context, string, string, map[string]any, ...string) (string, error) {
		return `{"places":[` + fmt.Sprintf(place, "The Boathouse", 3) + "," + fmt.Sprintf(place, "The Jetty", 4) + "," + fmt.Sprintf(place, "The Jetty", 6) + "," + fmt.Sprintf(place, "The Path", 4) + `]}`, nil
	}}
	if found, err := o.places(context.Background(), 1, part); err == nil || !strings.Contains(err.Error(), "places are in the order of the paragraphs") {
		t.Errorf("places out of their order: %v, %+v", err, found)
	}
}

func TestShotsGoWhereTheBookNeedsThem(t *testing.T) {
	t.Parallel()
	prose := func(words int) []Paragraph { return []Paragraph{{Text: strings.Repeat("word ", words)}} }
	stretches := []stretch{{paragraphs: prose(10)}, {paragraphs: prose(400)}, {paragraphs: prose(3000)}}
	if got := shotsFor(stretches, 0); !slices.Equal(got, []int{1, 3, 19}) {
		t.Errorf("for the whole book: %v", got)
	}
	if got := shotsFor(stretches, 100); !slices.Equal(got, []int{1, 7, 47}) {
		t.Errorf("for more shots than the book fills: %v", got)
	}
	if got := shotsFor(stretches, 5); !slices.Equal(got, []int{1, 1, 3}) {
		t.Errorf("for five shots: %v", got)
	}
}

// A picture of someone out of view was sent with every shot, and H3 was told to show them. Who acts out of view, and two in one
// chair, are asked for again.
func TestAShotHasWhoeverTheCameraSees(t *testing.T) {
	t.Parallel()
	two := Shot{Opens: ByCut, Cast: []Cast{{Who: "ines"}, {Who: "old-tomas"}}}
	s := &Script{Characters: []Character{{ID: "ines", Name: "Ines Duarte"}, {ID: "old-tomas", Name: "Old Tomas"}}, Scenes: []Scene{{Shots: []Shot{two, two}}}}
	for i, row := range []struct {
		opens, event, ines, tomas string
		cast                      int
		found                     []string
	}{
		{InTake, "Ines sings", "in the chair", "in the armchair, out of view", 1, nil},
		{InTake, "Old Tomas sings", "in the chair", "off-screen, on the left", 2, []string{"acts_out_of_view"}},
		{InTake, "Old Tomas sits down", "in the chair, beside old-tomas", "out of view at first, then in the picture", 2, nil},
		{ByCut, "Ines sings to Old Tomas", "in the chair", "", 2, nil},
		{ByCut, "They sing", "sitting in the chair-left", "in chair-left, out of breath", 2, []string{"one_seat"}},
		{ByCut, "They sing", "in the chair by the fire", "in the chair by the door", 2, nil},
		{ByCut, "They sing", "in a chair at the table", "in a chair at the table", 2, nil},
	} {
		scene := &s.Scenes[0]
		scene.Shots[1].Opens, scene.Shots[1].Events = row.opens, []string{row.event}
		answer := stageAnswer{Shots: []rowAnswer{{At: []whereAnswer{{Who: "ines", Place: "at the door"}, {Who: "old-tomas", Place: "at the door"}}}, {At: []whereAnswer{{Who: "ines", Place: row.ines}, {Who: "old-tomas", Place: row.tomas}}}}}
		planned := answer.apply(s, scene, []Cast{{Who: "ines"}, {Who: "old-tomas"}}, "", nil)
		shot := planned.Shots[1]
		var found []string
		for _, f := range s.reviewPlan(planned, 1) {
			found = append(found, f.Code)
		}
		if len(shot.Cast) != row.cast || !slices.Equal(found, row.found) || shot.Opens == InTake != (row.opens == InTake && row.cast == 2) {
			t.Errorf("row %d: %d people, opened by a %s, and found %v", i, len(shot.Cast), shot.Opens, found)
		}
		if i == 2 && shot.Places[0].Place != "in the chair, beside Old Tomas" {
			t.Errorf("she is %s", shot.Places[0].Place)
		}
	}
	s.Characters = append(s.Characters, Character{ID: "ana-duarte", Name: "Ana Duarte"}, Character{ID: "captain", Name: "Captain Ines-Maria Stone"})
	for event, want := range map[string][2]bool{
		"Ines waits": {true, true}, "They wait for Ines Duarte": {true, false}, "The pilot waits": {}, "Duarte waits": {},
		"Ines’s lantern shines": {true, false}, "The lantern is Ines's, lit": {true, false}, "old tomas pulls Ana": {}, "Old Tomas pulls Ines' sleeve": {true, false},
	} {
		if named, acts, _ := s.part(&Shot{Events: []string{event}}, "ines"); named != want[0] || acts != want[1] {
			t.Errorf("in %q she is named %t and acts %t", event, named, acts)
		}
	}
	for event, want := range map[string]bool{"Stone nods": true, "captain ines-maria stone nods": true, "Ana climbs the stone steps": false, "The captain nods": true} {
		if named, _, _ := s.part(&Shot{Events: []string{event}}, "captain"); named != want {
			t.Errorf("%q names Captain Stone: %t", event, named)
		}
	}
	// A first word that two names begin with is neither's: "The captain nods" put both captains into the shot, one of them
	// not of the scene, and "Captain Reis nods" named Captain Stone. "The visitor" is whoever does what an event begins
	// with, also a cast of that one word; later in it "the rose" is a flower, which named Rose Gray.
	castOf := func(names string) *Script {
		cast := &Script{}
		for name := range strings.SplitSeq(names, ", ") {
			cast.Characters = append(cast.Characters, Character{ID: slug(name), Name: name})
		}
		return cast
	}
	for _, row := range []struct {
		cast, who, event string
		named, acts      bool
	}{
		{"Captain Stone, Captain Reis", "captain-stone", "The captain nods", false, false},
		{"Captain Stone, Captain Reis", "captain-reis", "The captain nods", false, false},
		{"Captain Stone, Captain Reis", "captain-stone", "Captain Reis nods", false, false},
		{"Captain Stone, Captain Reis", "captain-reis", "Captain Reis nods", true, true},
		{"Captain Stone, captain reis", "captain-stone", "Captain waits for Reis", false, false},
		{"Ines, Rose Gray", "rose-gray", "Ines puts the rose in a vase", false, false},
		{"Ines, Rose Gray", "rose-gray", "Rose puts it in a vase", true, true},
		{"Ines, Captain Stone", "captain-stone", "Ines hands the captain a rope", false, false},
		{"Ines, Captain Stone", "captain-stone", "The captain's lantern shines", true, false},
		{"Visitor", "visitor", "The visitor takes the cup", true, true},
		{"Visitor", "visitor", "The visitor nods", true, true},
		{"Visitor", "visitor", "Ines hands the visitor a cup", false, false},
		{"Visitor from the Harbour", "visitor-from-the-harbour", "The visitor nods", true, true},
		{"Visitor, Visitor from the Harbour", "visitor", "The visitor nods", false, false},
		{"Visitor, Visitor from the Harbour", "visitor-from-the-harbour", "The visitor nods", false, false},
		// The whole name of one is not the other whose name it holds: a Visitor who had left was back in the shot.
		{"Visitor, Visitor from the Harbour", "visitor", "Visitor from the Harbour nods", false, false},
		{"Visitor, Visitor from the Harbour", "visitor-from-the-harbour", "Visitor from the Harbour nods", true, true},
		{"Visitor, Visitor from the Harbour", "visitor", "Visitor nods", true, true},
		{"Visitor, Visitor from the Harbour", "visitor", "Visitor from the Harbour, Visitor and Ines nod", true, false},
		// An event that begins with somebody is theirs whatever follows in it, also their name with its capitals.
		{"Mr. Gray, Harbour-Master Stone", "harbour-master-stone", "The Harbour-Master comes back in and Mr. Gray looks at the Harbour-Master", true, true},
		// A first word that says what somebody is like begins a sentence as any word does, and calls nobody.
		{"Ines, Old Tomas", "old-tomas", "Old newspapers lie on the table", false, false},
		{"Ines, Old Tomas", "old-tomas", "Old Tomas sits by the fire", true, true},
		// "The" before a whole name of several words is that name.
		{"Ines, Old Man", "old-man", "The old man comes back in", true, true},
		{"Ines, Old Man", "old-man", "The old man's hat lies on the floor", true, false},
		// A name that has a possessive in it is read in the event as it is written.
		{"Tomas, Tomas's Mother", "tomass-mother", "Tomas's mother calls him from the door", true, true},
		{"Tomas, Tomas's Mother", "tomass-mother", "Ines waves to Tomas's mother", true, false},
	} {
		if named, acts, _ := castOf(row.cast).part(&Shot{Events: []string{row.event}}, row.who); named != row.named || acts != row.acts {
			t.Errorf("with %s in the cast, %q names %s %t, who acts %t", row.cast, row.event, row.who, named, acts)
		}
	}
	// Two of one name are both called by it: neither's name is taken out of an event as the other's.
	twins := &Script{Characters: []Character{{ID: "tomas", Name: "Tomas"}, {ID: "tomas-2", Name: "Tomas"}}}
	if named, acts, _ := twins.part(&Shot{Events: []string{"Tomas nods"}}, "tomas-2"); !named || !acts {
		t.Errorf(`with two of the name Tomas, "Tomas nods" names the second %t, who acts %t`, named, acts)
	}
	// Later in an event "the visitor" is he where the plan calls him so: an event of its scenes begins with "The visitor".
	// Read only where an event begins with it, "Tomas asks the visitor if he has brought bad news" named nobody, and the
	// man who is asked was in no shot that did not list him. An event that has it later calls nobody so.
	const visitor = "visitor-from-the-harbour"
	called := castOf("Tomas, Visitor from the Harbour")
	asked := &Shot{Events: []string{"Tomas asks the visitor if he has brought bad news"}}
	called.Scenes = []Scene{{Shots: []Shot{*asked}}}
	if named, _, _ := called.part(asked, visitor); named {
		t.Errorf("%q names him in a plan with no event that begins with him", asked.Events[0])
	}
	called.Scenes[0].Shots = append(called.Scenes[0].Shots, Shot{Events: []string{"The visitor bows slightly"}})
	named, acts, _ := called.part(asked, visitor)
	if called.shows(asked, []string{"tomas"}, []string{"tomas", visitor}, map[string]bool{}); !named || acts || !asked.has(visitor) {
		t.Errorf("a plan that calls him the visitor: %q names him %t, who acts %t, and its cast is %v", asked.Events[0], named, acts, asked.Cast)
	}
	// Who has not left and begins an event as "The visitor" is in the shot, listed or not, and of the scene's people or not.
	comes := &Shot{Events: []string{"The visitor takes the cup"}}
	if called.shows(comes, []string{"tomas"}, []string{"tomas"}, map[string]bool{}); !comes.has(visitor) {
		t.Errorf("%q with a cast that does not list him: %v", comes.Events[0], comes.Cast)
	}
	// A room is called by its name in its look, and a rose bush is no landmark of Rose Gray's: the places question was
	// asked again for "the kitchen" with a Kitchen Maid in the cast, and for "Old beams" with an Old Tomas.
	for look, want := range map[string]bool{"A stove and a scrubbed table in the kitchen": false, "A stove, and Kitchen Maid at the table": true, "Old beams under a low ceiling": false} {
		found := castOf("Ines, Kitchen Maid, Old Tomas").reviewPlace("The Kitchen", look)
		if slices.ContainsFunc(found, func(f Finding) bool { return f.Code == "picture_of_more_than_a_place" }) != want {
			t.Errorf("the look %q names somebody: %t, in %v", look, !want, found)
		}
	}
	// Neither is a thing that an id calls "the rose". A chair that is named after her is hers.
	for id, want := range map[string]string{"the-rose-bush": "", "the-rose": "", "vase with the rose": "", "chair-rose": "Rose Gray"} {
		if got := castOf("Ines, Rose Gray").sitter(id); got != want {
			t.Errorf("the landmark %q is named after %q", id, got)
		}
	}
	for place, want := range map[string]bool{
		"inside the house, out of view": true, "standing off-camera": true, "out of sight": true, "in the hall out of view": true, "out of frame (not visible)": true,
		"in the armchair, legs out of frame": false, "half out of view behind the door": false, "off-camera left (shoulder visible)": false,
		"in the armchair, one foot out of frame": false, "at the foot of the stairs, which rise out of frame": false, "Not visible in this shot": true, "at the back out of view": true,
		"out of frame at the foot of the stairs": true, "standing off-frame to the left": true, "no longer visible": true, "hidden from view behind the door": true,
		"in the armchair, his legs and feet are out of frame": false, "at the foot of the stairs, which lead up and out of frame": false,
		"by the hearth, watching the door out of frame": false, "barely visible in the dark corner": false, "not clearly visible in the gloom": false,
		"in the armchair, his legs stretched far out of frame": false, "by the hearth, turning to someone out of view": false,
		"standing at the foot of the stairs out of frame": true, "in the hall, watching from out of view": true, "listening out of view": true,
		"in the armchair by the fire, looking off-screen toward the door": false, "at the left edge of frame, half of his body out of frame": false,
		"on the stairs, starting up them out of view": true, "off-screen, coming back in through the front door": false, "out of frame, returning from the kitchen": false,
		"not present in this shot": true, "has left the room": true, "no longer in frame": true, "not yet in the room": true, "behind the camera": true,
		"on the right-hand side out of frame": true, "on her knees by the bed out of frame": true, "listening at the door out of view": true,
		"half way up the stairs out of view": true, "out of frame, returning to the kitchen": true, "watching the door from out of frame": true,
		"by the hearth; Tomas out of frame": false, "by the hearth, talking to Ines, who is out of frame": false, "in the armchair, then goes out of view": false,
		"at the table, reaching for the lamp out of frame": false, "back to the camera, features not visible": false, "at the left edge, half of him out of frame": false,
		"walking in from off-screen": false, "beyond the picture window, in the garden": false,
		"in the hall, out-of-frame": true, "outside of the frame, on the porch": true, "not present": true, "has left": true,
	} {
		if unseen(place) != want {
			t.Errorf("%q is out of view: %t", place, !want)
		}
	}
}

// A cat was carried out of one scene and was not in the next, whose paragraphs do not name it. A woman stood in the street
// before the picture of her room.
func TestWhoIsCarriedAndWhoGoesOut(t *testing.T) {
	t.Parallel()
	s := &Script{Characters: []Character{{ID: "ines", Name: "Ines"}, {ID: "pilot", Name: "Pilot"}, {ID: "tomas", Name: "Tomas"}, {ID: "visitor", Name: "Visitor from the Harbour"}, {ID: "mr-reis", Name: "Mr. Reis"}},
		Places: []Place{{ID: "room", Name: "The Room"}, {ID: "street", Name: "The Street", Outdoors: true, Landmarks: []Landmark{{ID: "kerb", Place: "along the street"}}}},
		Scenes: []Scene{{Chapter: 1, Shots: []Shot{{Places: []Position{{Who: "ines", Place: "on the snowy street"}, {Who: "pilot", Place: "held in Ines’s left arm"}}}}}}}
	carrying := &outliner{script: s, carried: []carry{{who: "pilot", by: "ines"}}}
	for _, row := range []struct {
		chapter int
		here    string
		want    []string
	}{{1, "ines", []string{"ines", "pilot"}}, {1, "tomas", []string{"tomas"}}, {2, "ines", []string{"ines"}}} {
		if got := carrying.held(stretch{chapter: row.chapter, people: []string{row.here}}); !slices.Equal(got, row.want) {
			t.Errorf("with %s in chapter %d: %v", row.here, row.chapter, got)
		}
	}
	for place, want := range map[string]bool{"standing on the snowy sidewalk, facing the camera": true, "in the garden": true, "barefoot on the snowy sidewalk": true, "at the window, looking across the street": false, "at the window, watching the children in the yard": false, "in the garden room": false,
		"in the garden at first, then entering through the back door": false, "on the street side of the room": false, "on the pavement, returning from the shops": true} {
		if outdoors(place) != want {
			t.Errorf("%q is outdoors: %t", place, !want)
		}
	}
	for place, want := range map[string]bool{"room": true, "street": false} {
		s.Scenes[0].Place = place
		if got := slices.ContainsFunc(s.reviewShot(&s.Scenes[0], 0), func(f Finding) bool { return f.Code == "outdoors_in_a_room" }); got != want {
			t.Errorf("on the street in the %s: found %t", place, got)
		}
	}
	// Who has gone when a shot ends is what the division says: its events are not read for it. "The visitor" is the one
	// whose name begins with that word.
	parted := &model{t: t, answers: map[string][]string{opening(shotRules): {`{"title":"The door","shots":[{"first":1,"events":["Ines watches as Tomas leaves"],"cast":["ines","tomas"],"continues":false,"leaves":["tomas"]}]}`}}}
	dividing := &outliner{ask: parted.ask, say: func(string) {}, script: &Script{Characters: s.Characters, Places: s.Places}}
	scene := dividing.sceneOf(t, stretch{chapter: 1, place: "room", people: []string{"ines", "tomas"}, paragraphs: []Paragraph{{Number: 1, Text: "Tomas left."}}, shots: 1})
	if !slices.Equal(scene.Shots[0].Leaves, []string{"tomas"}) || !strings.Contains(parted.asked[0], "\nGONE: nobody\n") {
		t.Errorf("who has left: %v after %s", scene.Shots[0].Leaves, parted.asked[0])
	}
	// The scene after it is told so. The room's people are offered to every scene of it, and a guest who had gone stood by the
	// door through two of them. Who has left is in a shot again when an event begins with them, or its cast lists them: the
	// first answer that only lists them is asked about. To be talked about is not to be there.
	shotOf := func(event, cast, leaves string) string {
		return `{"first":1,"events":["` + event + `"],"cast":[` + cast + `],"continues":false,"leaves":[` + leaves + `]}`
	}
	answerOf := func(shots ...string) string {
		for i := range shots {
			shots[i] = strings.Replace(shots[i], `"first":1`, fmt.Sprintf(`"first":%d`, i+2), 1)
		}
		return `{"title":"After","shots":[` + strings.Join(shots, ",") + `]}`
	}
	const both, she = `"ines","tomas"`, `"ines"`
	talked := shotOf("Ines talks about Tomas", she, "")
	stays := answerOf(talked, shotOf("Ines waits", both, `"tomas"`), shotOf("Ines hands Tomas the lamp", she, ""), shotOf("Tomas comes back in", she, she), shotOf("Tomas waits", both, ""))
	parted.answers[opening(shotRules)] = []string{answerOf(talked, shotOf("Ines waits", both, ""), shotOf("Ines goes out", she, she), shotOf("The lamp burns", she, "")), stays, stays}
	after := stretch{chapter: 1, place: "room", people: []string{"ines", "tomas"}, shots: 5, follows: true}
	for n := range 5 {
		after.paragraphs = append(after.paragraphs, Paragraph{Number: n + 2, Text: "She waited by the lamp for a while."})
	}
	parted.asked = nil
	scene = dividing.sceneOf(t, after)
	if len(parted.asked) != 3 || !strings.Contains(parted.asked[0], "\nGONE: tomas\n") {
		t.Fatalf("the scene after somebody left is asked %d times: %q", len(parted.asked), parted.asked)
	}
	for _, want := range []string{
		`shot 2 has Tomas in its cast, who left before these paragraphs. When they are there again, begin an entry of its events with "Tomas"; when they are not, leave them out of its cast`,
		`shot 4 has Ines in its cast, and shot 3 has them in its leaves. When they come back, begin an entry of the events of shot 4 with "Ines"; when they have gone, leave them out of its cast; when they stayed, take them out of those leaves`,
	} {
		if !strings.Contains(parted.asked[1], want) {
			t.Errorf("asked again without %q: %s", want, parted.asked[1])
		}
	}
	if all := strings.Join(parted.asked, "\n"); strings.Contains(all, "shot 1 has") || strings.Contains(all, "shot 1 names") {
		t.Errorf("asked about somebody who is talked about: %s", all)
	}
	// The second answer has Tomas in the leaves of shot 2 and in an event of shot 3, whose cast is without him: when he
	// stayed he is in no shot from there on, and when he has gone he is talked about. That is asked once as well, and is
	// another question than the one about a cast, which he has had.
	if _, change, _ := strings.Cut(parted.asked[2], "WHAT HAS TO CHANGE IN IT:\n"); change != `shot 2 has Tomas in its leaves, and an event of shot 3 names them. When they have gone and are only talked about, leave both as they are; when they are still there, take them out of the leaves of shot 2; when they come back, begin an entry of the events of shot 3 with "Tomas"; when they go out in shot 3, list them in its cast and its leaves, and take them out of the leaves of shot 2` {
		t.Errorf("asked about somebody in the leaves whom a later event names: %s", change)
	}
	var casts []string
	for _, shot := range scene.Shots {
		who := ""
		for _, member := range shot.Cast {
			who += member.Who + " "
		}
		casts = append(casts, who+"leaves "+strings.Join(shot.Leaves, " "))
	}
	if want := []string{"ines leaves ", "ines tomas leaves tomas", "ines leaves ", "ines tomas leaves ines", "ines tomas leaves "}; !slices.Equal(casts, want) {
		t.Errorf("who is in the shots after somebody left: %q", casts)
	}
	// Who left stays away through the scenes of the room that follow it until a shot has them again, and not past a scene
	// that begins anew, another chapter, or what is told ahead. Where the others were last is replayed with it. The room
	// whose lamp has gone out is a second place by the rules of the places, and the same room: a guest who had left by
	// lamplight was offered to every shot of the dark one. In the street nobody has left and nobody was anywhere, nor in
	// the room by day or by night, which is another time: who went to bed by night was in no shot of the morning.
	lights := append(slices.Clip(s.Places), Place{ID: "room-in-darkness", Name: "The Room in Darkness"}, Place{ID: "room-in-the-dark", Name: "The Room in the Dark"},
		Place{ID: "room-by-day", Name: "The Room by Day"}, Place{ID: "room-by-night", Name: "The Room by Night"})
	const lamp = "ines: by the lamp"
	for _, row := range []struct {
		each    stretch
		anew    bool
		chapter int // of the second scene
		back    bool
		want    bool
		was     string // where Ines was last
	}{
		{after, false, 1, false, true, lamp}, {after, true, 1, false, false, ""}, {after, false, 1, true, false, lamp},
		{stretch{chapter: 1, place: "room", people: after.people}, false, 1, false, false, ""},
		{stretch{chapter: 2, place: "room", people: after.people, follows: true}, false, 1, false, false, ""},
		{stretch{chapter: 2, place: "room", people: after.people, follows: true}, false, 2, false, false, ""},
		{stretch{chapter: 1, place: "room", people: []string{"ines"}, follows: true}, false, 1, false, false, lamp},
		{stretch{chapter: 1, place: "room-in-darkness", people: after.people, follows: true}, false, 1, false, true, lamp},
		{stretch{chapter: 1, place: "room-in-the-dark", people: after.people, follows: true}, false, 1, false, true, lamp},
		{stretch{chapter: 1, place: "room-in-darkness", people: after.people, follows: true}, true, 1, false, false, ""},
		{stretch{chapter: 2, place: "room-in-darkness", people: after.people, follows: true}, false, 1, false, false, ""},
		{stretch{chapter: 1, place: "street", people: after.people, follows: true}, false, 1, false, false, ""},
		{stretch{chapter: 1, place: "room-by-day", people: after.people, follows: true}, false, 1, false, false, ""},
		{stretch{chapter: 1, place: "room-by-night", people: after.people, follows: true}, false, 1, false, false, ""},
	} {
		second := Shot{Cast: []Cast{{Who: "ines"}}, Events: []string{"Ines talks about Tomas"}}
		if row.back {
			second.Cast = append(second.Cast, Cast{Who: "tomas"})
		}
		replay := &outliner{anew: map[string]bool{"b": row.anew}, script: &Script{Characters: s.Characters, Places: lights, Scenes: []Scene{
			{ID: "a", Chapter: 1, Place: "room", Shots: []Shot{{Cast: []Cast{{Who: "ines"}, {Who: "tomas"}}, Places: []Position{{Who: "ines", Place: "by the lamp"}}, Events: []string{"Tomas goes"}, Leaves: []string{"tomas"}}}},
			{ID: "b", Chapter: row.chapter, Place: "room", Shots: []Shot{second}}}}}
		if was, away := replay.gone(replay.script.Scenes, row.each); away["tomas"] != row.want || len(away) > 1 || was["ines"] != row.was {
			t.Errorf("gone in the %s of chapter %d, following %t, anew %t, after chapter %d, back %t: %v, and they were %v", row.each.place, row.each.chapter, row.each.follows, row.anew, row.chapter, row.back, away, was)
		}
	}
	// The dark room goes on from the lit one, and no room goes on from the dark one: who went to bed in the dark is in the
	// room by day.
	for _, row := range []struct {
		before, now string
		want        bool
	}{{"room", "room", true}, {"room", "room-in-darkness", true}, {"room-in-darkness", "room", false}, {"room-in-darkness", "room-by-day", false}, {"room", "street", false}} {
		if got := (&Script{Places: lights}).oneRoom(row.before, row.now); got != row.want {
			t.Errorf("the %s goes on from the %s: %t", row.now, row.before, got)
		}
	}
	before := []Scene{{ID: "a", Chapter: 1, Place: "room", Shots: []Shot{{Leaves: []string{"tomas"}}}}}
	if _, away := (&outliner{script: &Script{}}).gone(before, stretch{chapter: 2, place: "room", people: after.people, follows: true}); len(away) != 0 {
		t.Errorf("gone in the chapter before: %v", away)
	}
	// An answer that talks about somebody who has left is right as it is, and so is one that begins an event with them: also
	// after its own leaves, where shot 5 names Tomas, who came back in shot 4 and is in it.
	quiet := &model{t: t, answers: map[string][]string{opening(shotRules): {answerOf(talked, shotOf("Tomas comes back in", both, ""), shotOf("Tomas goes out", both, `"tomas"`), shotOf("Tomas comes back in", she, ""), shotOf("Ines hands Tomas the lamp", she, ""))}}}
	scene = (&outliner{ask: quiet.ask, say: func(string) {}, script: &Script{Characters: s.Characters, Places: s.Places, Scenes: before}}).sceneOf(t, after)
	if len(quiet.asked) != 1 || !strings.Contains(quiet.asked[0], "\nGONE: tomas\n") || scene.Shots[0].has("tomas") || !scene.Shots[1].has("tomas") || !scene.Shots[4].has("tomas") {
		t.Errorf("somebody who has left is talked about: %+v after %d questions", scene.Shots[0].Cast, len(quiet.asked))
	}
	// The first scene of the room in another light is told who left it in the light before.
	dark := after
	dark.place, dark.shots = "room-in-darkness", 1
	darkened := &model{t: t, answers: map[string][]string{opening(shotRules): {`{"title":"Dark","shots":[` + talked + `]}`}}}
	scene = (&outliner{ask: darkened.ask, say: func(string) {}, script: &Script{Characters: s.Characters, Places: lights, Scenes: before}}).sceneOf(t, dark)
	if !strings.Contains(darkened.asked[0], "PLACE: The Room in Darkness: ") || !strings.Contains(darkened.asked[0], "\nGONE: tomas\n") || scene.Shots[0].has("tomas") {
		t.Errorf("who left the room before its lamp went out: %+v after %s", scene.Shots[0].Cast, darkened.asked[0])
	}
	// Each who has left is asked about once, and not the scene: the second answer lists the visitor, whom the first did not
	// list, and is asked about him alone. Ines is in the leaves of shot 3 and in an event of shot 4: asked once too, not
	// again for shot 5, and not about Tomas in shot 1, who left before these paragraphs and is talked about. Tomas is asked
	// about for shot 2 and for shot 3, which both only list him: asked about for the first of them alone, an answer that
	// took him out of that one cast was taken with him in the casts after it.
	const three, he = `"ines","tomas","visitor"`, `"tomas"`
	listing := func(cast string) string {
		return answerOf(talked, shotOf("Ines waits", cast, ""), shotOf("Ines goes out", both, she), shotOf("Tomas waves to Ines", he, ""), shotOf("Tomas calls Ines", he, ""))
	}
	guests := &model{t: t, answers: map[string][]string{opening(shotRules): {listing(both), listing(three), listing(three)}}}
	later := after
	later.people = []string{"ines", "tomas", "visitor"}
	left := []Scene{{ID: "a", Chapter: 1, Place: "room", Shots: []Shot{{Leaves: []string{"tomas", "visitor"}}}}}
	scene = (&outliner{ask: guests.ask, say: func(string) {}, script: &Script{Characters: s.Characters, Places: s.Places, Scenes: left}}).sceneOf(t, later)
	if len(guests.asked) != 3 || !strings.Contains(guests.asked[0], "\nGONE: tomas, visitor\n") {
		t.Fatalf("two who have left, listed in one answer after the other, are asked about %d times: %q", len(guests.asked), guests.asked)
	}
	for n, want := range []string{
		`shot 2 has Tomas in its cast, who left before these paragraphs. When they are there again, begin an entry of its events with "Tomas"; when they are not, leave them out of its cast` + "\n" +
			`shot 3 has Tomas in its cast, who left before these paragraphs. When they are there again, begin an entry of its events with "Tomas"; when they are not, leave them out of its cast` + "\n" +
			`shot 3 has Ines in its leaves, and an event of shot 4 names them. When they have gone and are only talked about, leave both as they are; when they are still there, take them out of the leaves of shot 3; when they come back, begin an entry of the events of shot 4 with "Ines"; when they go out in shot 4, list them in its cast and its leaves, and take them out of the leaves of shot 3`,
		`shot 2 has Visitor from the Harbour in its cast, who left before these paragraphs. When they are there again, begin an entry of its events with "Visitor from the Harbour"; when they are not, leave them out of its cast`,
	} {
		if _, change, _ := strings.Cut(guests.asked[n+1], "WHAT HAS TO CHANGE IN IT:\n"); change != want {
			t.Errorf("answer %d is to change: %s", n+1, change)
		}
	}
	if !scene.Shots[1].has("visitor") || scene.Shots[3].has("ines") {
		t.Errorf("who is in the shots of an answer that stayed as it was: %+v", scene.Shots)
	}
	// The same holds for who left in a shot of the answer: every later shot that only lists them has its line. Each row is
	// an answer that stays as it is, and the first sentence of every line of what has to change, question by question.
	// Tomas, who left before these paragraphs, has not left again in a shot that has him in its leaves and not in it: when
	// a later event names him he is talked about, which is asked of nobody, and when a later cast lists him he is asked
	// about as somebody who left before. In the fourth row the answer that stays says he is in shot 1, so he leaves in
	// shot 2, and the event of shot 3 that names him is asked about. Ines, who was there, has left in such a shot.
	waits, door := shotOf("Ines waits", both, ""), shotOf("The door closes behind Tomas", she, he)
	for n, row := range []struct{ shots, again []string }{
		{[]string{shotOf("Tomas goes out", both, he), waits, waits}, []string{"shot 2 has Tomas in its cast, and shot 1 has them in its leaves; shot 3 has Tomas in its cast, and shot 1 has them in its leaves"}},
		{[]string{door, talked}, nil},
		{[]string{door, waits}, []string{"shot 2 has Tomas in its cast, who left before these paragraphs"}},
		{[]string{waits, door, talked}, []string{"shot 1 has Tomas in its cast, who left before these paragraphs", "shot 2 has Tomas in its leaves, and an event of shot 3 names them"}},
		{[]string{shotOf("Tomas comes back in", he, she), shotOf("Tomas calls Ines", he, "")}, []string{"shot 1 has Ines in its leaves, and an event of shot 2 names them"}},
	} {
		same := &model{t: t, answers: map[string][]string{opening(shotRules): slices.Repeat([]string{answerOf(row.shots...)}, limitsNow().Answers.count())}}
		short := after
		short.paragraphs, short.shots = after.paragraphs[:len(row.shots)], len(row.shots)
		(&outliner{ask: same.ask, say: func(string) {}, script: &Script{Characters: s.Characters, Places: s.Places, Scenes: before}}).sceneOf(t, short)
		if again := changes(same.asked); !slices.Equal(again, row.again) {
			t.Errorf("row %d is to change: %q", n, again)
		}
	}
	// An answer that is refused has put no question: its shots are out of order, and the next one is asked about Tomas.
	// Its second shot starts three past the last paragraph, and the stretch holds nothing after that one: such an answer
	// was read past the paragraphs before its order was checked, and the run ended there.
	after.paragraphs = slices.Clip(after.paragraphs)
	ordered := answerOf(shotOf("Ines waits", both, ""), shotOf("The lamp burns", she, ""))
	refused := &model{t: t, answers: map[string][]string{opening(shotRules): {strings.Replace(ordered, `"first":3`, `"first":9`, 1), ordered, ordered}}}
	(&outliner{ask: refused.ask, say: func(string) {}, script: &Script{Characters: s.Characters, Places: s.Places, Scenes: before}}).sceneOf(t, after)
	if len(refused.asked) != 3 || !strings.Contains(refused.asked[1], "shot 2 starts at paragraph 9") || !strings.Contains(refused.asked[2], "shot 1 has Tomas in its cast, who left before these paragraphs") {
		t.Errorf("somebody who has left, listed in an answer that is refused: %q", refused.asked)
	}
	old := &Script{Characters: []Character{{ID: "old-tomas", Name: "Old Tomas"}}}
	if named, _, _ := old.part(&Shot{Events: []string{"The old man waits"}}, "old-tomas"); named {
		t.Error(`"the old" is Old Tomas`)
	}
	// A flower at the beginning of an event does not bring back a Rose who has left: she was in that shot and the next
	// without a question. Listed in its cast, she is back, and so she is where another event begins with her name.
	flower := &Script{Characters: []Character{{ID: "ines", Name: "Ines"}, {ID: "rose", Name: "Rose"}}}
	const wilts = "The rose wilts on the sill"
	for _, row := range []struct {
		events, listed []string
		in             bool
	}{
		{[]string{wilts, "Ines looks out of the window"}, []string{"ines"}, false},
		{[]string{wilts, "Ines looks out of the window"}, []string{"ines", "rose"}, true},
		{[]string{wilts, "Rose comes back in"}, []string{"ines"}, true},
	} {
		left := map[string]bool{"rose": true}
		one, next := Shot{Events: row.events}, Shot{Events: []string{"Ines sits down and writes to Rose"}}
		unsure := flower.shows(&one, row.listed, []string{"ines", "rose"}, left)
		unsure = append(unsure, flower.shows(&next, []string{"ines"}, []string{"ines", "rose"}, left)...)
		if one.has("rose") != row.in || next.has("rose") != row.in || left["rose"] == row.in || len(unsure) > 0 {
			t.Errorf("after Rose left, with %v in the cast of %q: there %t, in the next shot %t, away after them %t, asked about %v", row.listed, row.events, one.has("rose"), next.has("rose"), left["rose"], unsure)
		}
	}
	// Of somebody with more than one word for a name "The captain comes back in" is said, and brings them back unlisted.
	captain := &Script{Characters: []Character{{ID: "ines", Name: "Ines"}, {ID: "captain-stone", Name: "Captain Stone"}}}
	back := Shot{Events: []string{"The captain comes back in"}}
	if unsure := captain.shows(&back, []string{"ines"}, []string{"ines", "captain-stone"}, map[string]bool{"captain-stone": true}); !back.has("captain-stone") || len(unsure) > 0 {
		t.Errorf("Captain Stone comes back in, and the cast is %v, asked about %v", back.Cast, unsure)
	}
	// A division is read with its own events: the man whom its first shot begins with is the visitor to whom its second turns.
	turning := &model{t: t, answers: map[string][]string{opening(shotRules): {`{"title":"The guest","shots":[{"first":1,"events":["The visitor bows"],"cast":["visitor"],"continues":false,"leaves":[]},
		{"first":2,"events":["Ines turns to the visitor"],"cast":["ines"],"continues":false,"leaves":[]}]}`}}}
	hosting := &outliner{ask: turning.ask, say: func(string) {}, script: &Script{Characters: s.Characters, Places: s.Places}}
	if hosted := hosting.sceneOf(t, stretch{chapter: 1, place: "room", people: []string{"ines", "visitor"}, paragraphs: []Paragraph{{Number: 1, Text: "He bowed."}, {Number: 2, Text: "I turned to him."}}, shots: 2}); !hosted.Shots[1].has("visitor") {
		t.Errorf("Ines turns to the visitor, and the cast is %v", hosted.Shots[1].Cast)
	}
	// A camera on the sidewalk is outdoors too, and a scene that was moved does not keep what was where in the other place.
	s.Places[1].Landmarks = append(s.Places[1].Landmarks, Landmark{ID: "street_lamp", Place: "at the corner"})
	moved := Scene{Place: "room", Shots: []Shot{{Camera: "positioned on the sidewalk, facing the window", Layout: "street lamp: at the corner."}}}
	var codes []string
	for _, f := range s.reviewShot(&moved, 0) {
		codes = append(codes, f.Code)
	}
	if !slices.Contains(codes, "outdoors_in_a_room") || !slices.Contains(codes, "layout_of_another_place") {
		t.Errorf("a camera on the sidewalk in a room that has the street's lamp: %v", codes)
	}
	moved.Shots[0].Camera = "wide view from the street, facing the window"
	if !slices.ContainsFunc(s.reviewShot(&moved, 0), func(f Finding) bool { return f.Code == "outdoors_in_a_room" }) {
		t.Error("a camera that views the house from the street is in the room")
	}
	// Not so a camera in the room that looks at the street, a landmark that the scene's place has too or has in another
	// light, and one whose name ends as the other's does.
	s.Places = append(s.Places, Place{ID: "yard", Name: "The Yard", Outdoors: true, Landmarks: []Landmark{{ID: "kerb", Place: "by the gate"}}},
		Place{ID: "yard-by-night", Name: "The Yard by Night", Outdoors: true, Landmarks: []Landmark{{ID: "lamp", Place: "at the corner"}}})
	for _, row := range []struct{ place, camera, layout string }{
		{"room", "at the window, looking down on the street", ""}, {"room", "on the street side of the room", ""}, {"room", "still camera", "back kerb: by the wall."},
		{"yard", "still camera", "kerb: by the gate."}, {"yard", "still camera", "lamp: at the corner."},
	} {
		quiet := Scene{Place: row.place, Shots: []Shot{{Camera: row.camera, Layout: row.layout}}}
		for _, f := range s.reviewShot(&quiet, 0) {
			if f.Code == "outdoors_in_a_room" || f.Code == "layout_of_another_place" {
				t.Errorf("%+v: %s", row, f)
			}
		}
	}
	// A scene that is itself told ahead follows one in its time, which is not marked as told ahead.
	early := after
	early.follows, early.ahead, early.shots = false, 9, 1
	parted.answers[opening(shotRules)], parted.asked = []string{`{"title":"Ahead","shots":[` + talked + `]}`}, nil
	if dividing.sceneOf(t, early); strings.Contains(parted.asked[0], "told ahead") || !strings.Contains(parted.asked[0], "\nGONE: nobody\n") {
		t.Errorf("before a scene that is told ahead: %s", parted.asked[0])
	}
	// The look of a place that the answer has already is not used, and may say "as before".
	twice := &model{t: t, answers: map[string][]string{opening(placeRules): {`{"places":[{"name":"The Room","first":1,"outdoors":false,"ahead":false,"people":[],"look":"a wooden room"},{"name":"The Yard","first":2,"outdoors":true,"ahead":false,"people":[],"look":"a paved yard"},{"name":"The Room","first":3,"outdoors":false,"ahead":false,"people":[],"look":"as before"}]}`}}}
	parts, err := (&outliner{ask: twice.ask, say: func(string) {}, script: &Script{}, changes: map[string][]change{}}).places(context.Background(), 1, []Paragraph{{Number: 1, Text: "It was late."}, {Number: 2, Text: "The yard was cold."}, {Number: 3, Text: "The room was warm."}})
	if testcheck.NoError(t, err); len(parts) != 3 || len(twice.asked) != 1 {
		t.Errorf("a place that is listed twice: %d stretches after %d questions", len(parts), len(twice.asked))
	}
	// The question about places is told which paragraph goes out.
	hinted := &model{t: t, answers: map[string][]string{opening(placeRules): {`{"places":[{"name":"The Room","first":1,"outdoors":false,"ahead":false,"people":[],"look":"a wooden room"}]}`}}}
	_, err = (&outliner{ask: hinted.ask, say: func(string) {}, script: &Script{}, changes: map[string][]change{}}).places(context.Background(), 1, []Paragraph{{Number: 1, Text: "It was late."}, {Number: 2, Text: "She goes outside."}})
	if testcheck.NoError(t, err); !strings.Contains(hinted.asked[0], `- Paragraph 2 says "goes outside". When somebody of CAST goes out there, a place outdoors starts there.`) {
		t.Errorf("no hint: %s", hinted.asked[0])
	}
	for text, want := range map[string]string{"I jumped outside, rushing to the tree.": "jumped outside", "She went outside.": "went outside", "He ran down to the road.": "ran down to the road", "She goes outside.": "goes outside", "It was cold outside.": ""} {
		if got := goesOut.FindString(text); got != want {
			t.Errorf("%q goes out by %q", text, got)
		}
	}
	// Who goes on into the next place is who goes out together in a shot and is still away when the scene ends, by its
	// leaves: its plan has the first frame only. A cat that was picked up later in the shot and carried out was missing from
	// the jetty, and so was one that Ines carried out a shot before Tomas ran after her; one that was set down before Ines
	// went out alone had to be given a place there. Whoever is in arms out of view is carried too, and a cat in arms does
	// not come with somebody else who goes out. A cat whose holder stays goes with whoever goes out with it, also when the
	// holder goes out a shot later, and one that goes out beside two people comes with either of them: the jetty that has
	// Tomas alone has it too, and where Tomas alone has a row in the jetty's first shot the plan is asked where the cat is,
	// once. A row without a who carries nobody, and a cat whose holder comes back in without it is not on the jetty.
	const cat, post = `{"name":"Pilot","description":"the boathouse cat","seen":true,"speaks":false,"animal":true,"tells":false,"look":"a grey cat","voice":"","tone":"","sample":""},`, `"place":"beside the post"`
	const inArms, unseenInArms = post + `,"held_by":"ines"`, `"place":"in her arms, out of view","held_by":"ines"`
	second := func(event, cast, leaves string) string {
		return "," + strings.Replace(shotOf(event, cast, leaves), `"first":1`, `"first":7`, 1)
	}
	for n, row := range []struct {
		leaves, pilot string // the boathouse's first shot: who goes out in it, and the cat's row at its first frame
		jetty         string // whom the book has there
		told          string // what the jetty's plan is told of the cat
		then          string // the boathouse's second shot: empty when it has one
		again         string // what the jetty's plan is asked again after a first answer with a row for Tomas alone: empty when that has Ines too
	}{
		{`"pilot","ines","tomas"`, post, both, "; pilot comes with ines", "", ""},
		{she, inArms, both, "", "", ""},
		{"", unseenInArms, both, "; pilot comes carried by ines", "", ""},
		{`"ines","tomas","pilot"`, inArms, `"tomas"`, "", "", ""},
		{"", post + `},{"who":"","place":"","held_by":"ines"`, both, "", "", ""},
		{`"pilot","ines","tomas"`, post, he, "; pilot comes with tomas", "", ""},
		{`"pilot","tomas"`, inArms, both, "; pilot comes with tomas", "", ""},
		{`"ines","pilot"`, inArms, both, "; pilot comes carried by ines", second("Tomas runs after her", he, he), ""},
		{`"ines","pilot"`, inArms, both, "", second("Ines comes back in; Tomas goes out", both, he), ""},
		{`"pilot","ines"`, post, both, "; pilot comes with ines", second("Tomas runs after her", he, he), ""},
		{`"pilot","tomas"`, inArms, both, "; pilot comes with tomas", second("Ines goes out", she, she), ""},
		{`"pilot","ines","tomas"`, post, both, "; pilot comes with ines", "", "pilot comes with tomas"},
	} {
		m := ferryModel(t)
		people, places, shots, plans := m.answers[opening(peopleRules)], m.answers[opening(placeRules)], m.answers[opening(shotRules)], m.answers[opening(stageRules)]
		people[1] = strings.Replace(people[1], `"people":[`, `"people":[`+cat, 1)
		places[1] = `{"places":[{"name":"Boathouse","first":7,"outdoors":false,"ahead":false,"people":["ines","tomas","pilot"],"look":"as before"},{"name":"The Jetty","first":8,"outdoors":true,"ahead":false,"people":[` + row.jetty + `],"look":"as before"}]}`
		shots[2] = `{"title":"The call","shots":[` + shotOf("Ines runs out", `"ines","tomas","pilot"`, row.leaves) + row.then + `]}`
		m.answers[opening(shotRules)] = append(shots, `{"title":"Too late","shots":[`+shotOf("They run", row.jetty, "")+`]}`)
		boathouse, first := []string{strings.Replace(stageRow("ines", "tomas", "pilot"), `"who":"pilot",`+post, `"who":"pilot",`+row.pilot, 1)}, stageRow("ines", "tomas")
		if row.then != "" {
			boathouse = append(boathouse, stageRow("ines", "tomas"))
		}
		if row.again != "" {
			first = stageRow("tomas")
		}
		plans[2] = stageOf(boathouse...)
		m.answers[opening(stageRules)] = append(plans, stageOf(first), stageOf(stageRow("ines", "tomas", "pilot")))
		s := outlined(t, m)
		at := slices.IndexFunc(m.asked, func(q string) bool { return strings.Contains(q, ". Its last paragraph: ATTENTION ALL PASSENGERS.") })
		if at < 0 || len(m.asked) < at+2 {
			t.Fatalf("row %d: the jetty is not divided and planned after the boathouse: %q", n, m.asked)
		}
		offered, again := strings.Contains(m.asked[at], "- pilot: "), m.asked[at+2:]
		if comes := row.told != ""; offered != comes || !strings.Contains(m.asked[at+1], "PEOPLE SO FAR: the scene starts with these shots"+row.told+"\n") || s.Scenes[3].Shots[0].has("pilot") != comes ||
			len(again) > 0 != comes || comes && (!strings.Contains(again[0], "shot 1 does not say where pilot is: "+cmp.Or(row.again, row.told[2:])+" from the scene before") || strings.Count(again[0], "does not say where pilot is") != 1) {
			t.Errorf("row %d: the cat is offered to the jetty: %t, and its plan is asked %s\nand again %q", n, offered, m.asked[at+1], again)
		}
	}
}

// Five shots for one long conversation left most of it out. Its scenes share the film that it needs between them.
func TestALongStretchIsSeveralScenes(t *testing.T) {
	t.Parallel()
	const spoken = 40 // paragraphs of ten words and a quotation, 75 words of film each
	var long stretch
	for n := range spoken {
		long.paragraphs = append(long.paragraphs, Paragraph{Number: n + 1, Text: `"The bell rang by itself again," said Tomas, and sat.`})
	}
	shots := shotsFor([]stretch{long}, 0)[0]
	scenes := long.scenes(shots)
	next, sum := 1, 0
	for n, scene := range scenes {
		held := weight(scene.paragraphs) / float64(scene.shots)
		if scene.paragraphs[0].Number != next || scene.goesOn != (n > 0) || scene.shots > limitsNow().ShotsPerScene.count() || held > 1.3*limitsNow().WordsPerShot.Value {
			t.Errorf("scene %d starts at paragraph %d and has %d shots with %.0f words each", n+1, scene.paragraphs[0].Number, scene.shots, held)
		}
		next, sum = next+len(scene.paragraphs), sum+scene.shots
	}
	if next != spoken+1 || sum != shots || shots < 15 {
		t.Errorf("%d scenes end at paragraph %d with %d of %d shots", len(scenes), next-1, sum, shots)
	}
	if one := (stretch{paragraphs: long.paragraphs[:1]}).scenes(9); len(one) != 1 || one[0].shots != limitsNow().ShotsPerScene.count() {
		t.Errorf("one paragraph: %v", one)
	}
}

// bell is one room that is asked for five shots: ten paragraphs, of which the last two need more film than a quarter of it.
const bell = `THE BELL
by nobody

Chapter 1

I woke in the boathouse, and Tomas was at the window.

"The bell is ringing by itself," said Tomas.

"Nobody is out there," I said.

"Then who pulls the rope?" said Tomas.

"I will look," said Tomas, and ran out to the jetty.

"He will be cold," I said to the empty room.

"Nobody was there," said Tomas, and came back in.

I put on my green coat and took the lantern.

"Run!" Tomas shouted. "The last ferry leaves at nine!"

"Wait for me!" I called. "I have the lantern!"`

// A scene that was asked for five shots and told that its fifth held 3.0 times its share came back with nine or ten, and
// was then told that the ninth held 2.6 times its share: with more shots every share was smaller. The plan of its ten
// shots was cut off at the most tokens a reply has, and an answer that is cut off cannot be used.
func TestMoreShotsThanAQuestionAsksForGoOnInTheScene(t *testing.T) {
	t.Parallel()
	const nine = `{"title":"The bell","shots":[{"first":2,"events":["Ines wakes"],"cast":["ines","tomas"],"continues":false},{"first":3,"events":["Tomas looks out of the window"],"cast":["tomas"],"continues":false},
		{"first":4,"events":["Ines shakes her head"],"cast":["ines","tomas"],"continues":false},{"first":5,"events":["Tomas points at the rope"],"cast":["ines","tomas"],"continues":false},
		{"first":6,"events":["Tomas runs out"],"cast":["ines","tomas"],"continues":false,"leaves":["tomas"]},{"first":7,"events":["Ines waits"],"cast":["ines"],"continues":false},
		{"first":8,"events":["Tomas comes back in"],"cast":["ines","tomas"],"continues":false},{"first":9,"events":["Ines takes the lantern"],"cast":["ines","tomas"],"continues":false},
		{"first":11,"events":["Ines calls"],"cast":["ines","tomas"],"continues":false}]}`
	// Five were asked for and ten came, the tenth with the last two paragraphs: 3.8 times a tenth of the scene, and 1.9
	// times a fifth.
	ten := strings.Replace(nine, `{"first":11,`, `{"first":10,"events":["Tomas shouts"],"cast":["ines","tomas"],"continues":false},{"first":10,`, 1)
	// It is taken as two pieces of five, and six shots are three and three: about as many each, and not five and one. A
	// last shot that holds too much is told what it can do with the shots asked for, also when it is the sixth of five:
	// told to let the shots after it start earlier, of which there are none, a model added shots. An answer with fewer
	// shots than were asked for is told both numbers. An answer that stays as it is is taken as it is.
	at := func(first ...int) string {
		var shots []string
		for _, n := range first {
			shots = append(shots, fmt.Sprintf(`{"first":%d,"events":["Ines waits"],"cast":["ines"],"continues":false}`, n))
		}
		return `{"title":"The bell","shots":[` + strings.Join(shots, ",") + `]}`
	}
	tries := limitsNow().Answers.count()
	asked := stretch{chapter: 1, place: "boathouse", people: []string{"ines", "tomas"}, paragraphs: testcheck.Must(ReadBook(bell))(t).Chapters[0].Paragraphs, shots: 5}
	for n, row := range []struct {
		answers []string
		again   []string // what has to change in each answer but the one that is taken
		shots   []int    // of each piece
	}{
		{slices.Repeat([]string{ten}, tries), nil, []int{5, 5}},
		{slices.Repeat([]string{at(2, 4, 6, 7, 8, 10)}, tries), nil, []int{3, 3}},
		{[]string{at(2, 3, 4, 5, 6), at(2, 4, 6, 8, 10), at(2, 4, 6, 8, 10)}, []string{"shot 5 has paragraphs 6 to 11, 3.5 times its share: it is the last, and 5 were asked for: let it and the shots before it start later"}, []int{5}},
		{slices.Repeat([]string{at(2, 3, 4, 5, 6, 7)}, tries), slices.Repeat([]string{"shot 6 has paragraphs 7 to 11, 3.0 times its share: it is the last, and 5 were asked for: let it and the shots before it start later"}, tries-1), []int{3, 3}},
		{slices.Repeat([]string{at(2)}, tries), slices.Repeat([]string{"shot 1 has paragraphs 2 to 11, 5.0 times its share: there are 1 shots and 5 were asked for: divide it"}, tries-1), []int{1}},
	} {
		again := &model{t: t, answers: map[string][]string{opening(shotRules): row.answers}}
		room := &outliner{ask: again.ask, say: func(string) {}, script: &Script{Characters: []Character{{ID: "ines", Name: "Ines"}, {ID: "tomas", Name: "Tomas"}}, Places: []Place{{ID: "boathouse", Name: "Boathouse"}}}}
		var shots []int
		for _, made := range testcheck.Must(room.divide(context.Background(), asked, map[int][]string{}))(t) {
			shots = append(shots, len(made.scene.Shots))
		}
		if told := changes(again.asked); !slices.Equal(told, row.again) || !slices.Equal(shots, row.shots) {
			t.Errorf("row %d: pieces of %v shots after it was asked again: %q", n, shots, told)
		}
	}
	// Nine are two pieces of one scene, of five and of four, and each has a plan of its own. Tomas, who runs out in the last shot of the
	// first, is not in the first of the second, though its event names him and its plan gives him a place: the answer is
	// asked about that once, and stays as it is. Ines, to whom the plan of the first gives a place in a shot without her,
	// has there what she wears in that scene, and not the coat she puts on in the next.
	const boathouse = `{"places":[{"name":"Boathouse","first":2,"outdoors":false,"ahead":false,"people":["ines","tomas"],"look":"a wooden room"}]}`
	named := strings.Replace(nine, "Ines waits", "Ines calls after Tomas", 1)
	m := ferryModel(t)
	m.book = bell
	m.answers[opening(peopleRules)] = m.answers[opening(peopleRules)][:1]
	m.answers[opening(outfitRules)] = []string{strings.Replace(m.answers[opening(outfitRules)][1], `"paragraph":6`, `"paragraph":9`, 1)}
	m.answers[opening(placeRules)] = []string{boathouse}
	m.answers[opening(pointRules)] = []string{`{"points":[{"paragraph":3,"told":"spoken","summary":"The bell rings by itself."},{"paragraph":8,"told":"spoken","summary":"Nobody pulls the rope."}]}`}
	m.answers[opening(shotRules)] = []string{named, named}
	both := stageRow("ines", "tomas")
	m.answers[opening(stageRules)] = []string{stageOf(both, both, both, both, both), stageOf(both, both, both, both)}
	s := outlined(t, m)
	var got []string
	for _, scene := range s.Scenes {
		for _, shot := range scene.Shots {
			got = append(got, fmt.Sprintf("%s %s %v %v", shot.ID, shot.Opens, shot.Cast, shot.Points))
		}
	}
	want := []string{
		"ch1-sc1-sh01 fade [{ines night} {tomas }] []",
		"ch1-sc1-sh02 cut [{tomas } {ines night}] [point-1]",
		"ch1-sc1-sh03 cut [{ines night} {tomas }] []",
		"ch1-sc1-sh04 cut [{ines night} {tomas }] []",
		"ch1-sc1-sh05 cut [{ines night} {tomas }] []",
		"ch1-sc1-sh06 cut [{ines night}] []",
		"ch1-sc1-sh07 cut [{ines night} {tomas }] [point-2]",
		"ch1-sc1-sh08 cut [{ines coat} {tomas }] []",
		"ch1-sc1-sh09 cut [{ines coat} {tomas }] []",
	}
	if !slices.Equal(got, want) {
		t.Errorf("got:\n%s\nwant:\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
	var rows []int
	for _, q := range m.asked {
		if n := strings.Count(q, ". also in this scene: "); n > 0 {
			rows = append(rows, n)
		}
	}
	if next := "PEOPLE SO FAR: ines: beside the post; tomas: has left. Then: Tomas runs out\n\nSHOT 1. cast: ines. also in this scene: nobody."; !slices.Equal(rows, []int{5, 4}) || !strings.Contains(m.asked[len(m.asked)-1], next) {
		t.Errorf("the plans have %v rows, and the last is asked: %s", rows, m.asked[len(m.asked)-1])
	}
	// Who runs out in the first piece of a division and does not come back is gone for the stretch after its second.
	// Twenty paragraphs in one room are two stretches of ten: the first is answered with nine shots, and Tomas runs out in
	// its first. All are one scene of fourteen, and the tenth goes on in the take though another question asked for it.
	long := ferryModel(t)
	long.book = "THE BELL\nby nobody\n\nChapter 1\n" + strings.Repeat("\n\"The bell rang by itself again,\" said Tomas, and sat.\n", 20)
	long.answers[opening(peopleRules)] = long.answers[opening(peopleRules)][:1]
	long.answers[opening(outfitRules)] = []string{`{"outfits":[]}`}
	long.answers[opening(placeRules)] = []string{boathouse}
	long.answers[opening(pointRules)] = []string{`{"points":[{"paragraph":3,"told":"spoken","summary":"The bell rings by itself."}]}`}
	long.answers[opening(shotRules)] = []string{strings.Replace(at(2, 3, 4, 5, 6, 7, 8, 9, 10), `["Ines waits"],"cast":["ines"]`, `["Tomas runs out"],"cast":["ines","tomas"],"leaves":["tomas"]`, 1), at(12, 14, 16, 18, 20)}
	alone := stageRow("ines")
	long.answers[opening(stageRules)] = []string{stageOf(both, alone, alone, alone, alone), stageOf(alone, alone, alone, alone), stageOf(alone, alone, alone, alone, alone)}
	whole := outlined(t, long).Scenes
	var gone []string
	for _, q := range long.asked {
		if _, after, found := strings.Cut(q, "\nGONE: "); found {
			who, _, _ := strings.Cut(after, "\n")
			gone = append(gone, who)
		}
	}
	if len(whole) != 1 || len(whole[0].Shots) != 14 || !slices.Equal(gone, []string{"nobody", "tomas"}) {
		t.Fatalf("%d scenes, whose questions say who is gone: %q", len(whole), gone)
	}
	next, asks := whole[0].Shots[9], long.asked[len(long.asked)-1]
	if next.ID != "ch1-sc1-sh10" || next.Opens != InTake || next.Opening.known() || whole[0].Shots[5].Opens != ByCut ||
		!strings.Contains(asks, "Then: Ines waits. The camera ended on "+(&Script{Characters: []Character{{ID: "ines", Name: "Ines"}}}).framing(whole[0].Shots[8].Closing, "")+", and shot 1 goes on from there\n") || !strings.Contains(asks, "SHOT 1. cast: ines. also in this scene: nobody. continues: true.") {
		t.Errorf("the shot after the second question is %+v, and its plan is asked: %s", next, asks)
	}
}

// The parlour's door was in three walls, because each scene laid its place out anew.
func TestAPlaceKeepsItsLayout(t *testing.T) {
	t.Parallel()
	m := ferryModel(t)
	outlined(t, m)
	var shown []string
	for _, q := range m.asked {
		if _, after, ok := strings.Cut(q, "LANDMARKS SO FAR: "); ok {
			line, _, _ := strings.Cut(after, "\n")
			shown = append(shown, line)
		}
	}
	if want := []string{"no scene has played here yet", "no scene has played here yet", "the post: at the end of the jetty; bell: on the wall"}; !slices.Equal(shown, want) {
		t.Errorf("the scenes are shown %q", shown)
	}
	// The last shot says where Tomas is, whom the division left out of it.
	m = ferryModel(t)
	stages := m.answers[opening(stageRules)]
	stages[2] = stageOf(stageRow("ines", "tomas"), stageRow("ines", "tomas"))
	if last := outlined(t, m).Scenes[2].Shots[1]; !last.has("tomas") || len(last.Places) != 2 {
		t.Errorf("who watches is not in the shot: %+v", last)
	}
	// The next scene in the same room is lit as the last shot was, and a landmark needs a name and a place of its own.
	s := outlined(t, ferryModel(t))
	next := s.Scenes[1]
	next.ID, next.Shots = "ch1-sc3", slices.Clone(next.Shots[:1])
	s.Scenes = append(s.Scenes[:2:2], next)
	// What is known of a landmark stays, whatever the model says of it later.
	s.place("boathouse").Landmarks[1].Place = "above the door"
	dark := strings.Replace(stageOf(strings.Replace(stageRow("ines", "tomas"), "pale fog", "", 1)), "from the left", "empty", 1)
	m = &model{t: t, answers: map[string][]string{opening(stageRules): {strings.NewReplacer(`"bell"`, `"L2"`, `"the post"`, `"rail"`, "at the end of the jetty, ", "").Replace(dark), dark}}}
	in := outliner{ask: m.ask, say: func(line string) { m.said = append(m.said, line) }, script: s}
	testcheck.NoError(t, in.stage(context.Background(), &s.Scenes[2], stretch{chapter: 1, place: s.Scenes[2].Place, paragraphs: []Paragraph{{Number: 6}}, people: []string{"ines", "tomas"}, follows: true}))
	if light := s.Scenes[2].Shots[0].Light; light != "pale fog" || !strings.Contains(m.asked[0], "LIGHT SO FAR: pale fog\nPEOPLE SO FAR: ines: beside the post; tomas: beside the post. Then: Ines takes the lantern from Tomas\n") {
		t.Errorf("the next scene in the room is lit by %q", light)
	}
	// Who went out at the end of the scene before is offered to no shot until an event begins with them: a guest who had left
	// stood by the door through two more scenes. Who goes out in a shot of this scene is offered to none after it.
	s.Scenes[1].Shots[2].Events = append(s.Scenes[1].Shots[2].Events, "Tomas runs from the room")
	s.Scenes[1].Shots[2].Leaves = []string{"tomas"}
	only, two := []Cast{{Who: "ines"}}, []Cast{{Who: "ines"}, {Who: "tomas"}}
	waits := []string{"Ines waits"}
	s.Scenes[2].Shots = []Shot{{ID: "a", Cast: only, Events: waits}, {ID: "b", Cast: only, Events: []string{"Ines hears Tomas at the door"}}, {ID: "c", Cast: only, Events: waits},
		{ID: "d", Cast: two, Events: []string{"Tomas comes in"}}, {ID: "e", Cast: only, Events: waits}, {ID: "f", Cast: two, Events: []string{"Tomas goes out"}, Leaves: []string{"tomas"}}, {ID: "g", Cast: only, Events: waits}}
	// The plan gives Tomas a place in every shot: he is in those that begin with him in the room.
	everywhere := stageRow("ines", "tomas")
	alone := &model{t: t, answers: map[string][]string{opening(stageRules): {stageOf(everywhere, everywhere, everywhere, everywhere, everywhere, everywhere, everywhere)}}}
	testcheck.NoError(t, (&outliner{ask: alone.ask, say: func(string) {}, script: s}).stage(context.Background(), &s.Scenes[2], stretch{chapter: 1, place: s.Scenes[2].Place, paragraphs: []Paragraph{{Number: 6}}, people: []string{"ines", "tomas"}, follows: true}))
	q := alone.asked[0]
	if !strings.Contains(q, "PEOPLE SO FAR: ines: beside the post; tomas: has left. Then: Ines takes the lantern from Tomas; Tomas runs from the room\n") {
		t.Errorf("who has left: %s", q)
	}
	for n, also := range []string{"nobody", "nobody", "nobody", "nobody", "tomas", "nobody", "nobody"} {
		if want := fmt.Sprintf("SHOT %d. cast: %s. also in this scene: %s.", n+1, []string{"ines", "ines, tomas"}[len(s.Scenes[2].Shots[n].Cast)-1], also); !strings.Contains(q, want) && n != 4 {
			t.Errorf("no %q in %s", want, q)
		}
	}
	var there []bool
	for _, shot := range s.Scenes[2].Shots {
		there = append(there, shot.has("tomas"))
	}
	if !strings.Contains(q, "SHOT 5. cast: ines. also in this scene: tomas.") || !slices.Equal(there, []bool{false, false, false, true, true, true, false}) {
		t.Errorf("the plan has Tomas in the shots %v: %s", there, q)
	}
	s.Scenes[2].Shots[0].Cast, s.Scenes[2].Shots[0].Places = only, s.Scenes[2].Shots[0].Places[:1]
	// Also in the scene after that one, and a view of a place is one of the place the scene is in now.
	s.Scenes[2].Shots = s.Scenes[2].Shots[:1]
	s.Scenes = append(s.Scenes, s.Scenes[2])
	s.Scenes[3].ID, s.Scenes[3].Shots = "ch1-sc4", slices.Clone(s.Scenes[2].Shots)
	alone = &model{t: t, answers: map[string][]string{opening(stageRules): {stageOf(stageRow("ines"))}}}
	testcheck.NoError(t, (&outliner{ask: alone.ask, say: func(string) {}, script: s}).stage(context.Background(), &s.Scenes[3], stretch{chapter: 1, place: s.Scenes[3].Place, paragraphs: []Paragraph{{Number: 6}}, people: []string{"ines", "tomas"}, follows: true}))
	if q := alone.asked[0]; !strings.Contains(q, "; tomas: has left. Then: Ines waits\n") || !strings.Contains(q, "SHOT 1. cast: ines. also in this scene: nobody.") {
		t.Errorf("who left two scenes ago: %s", q)
	}
	if view := s.framing(Framing{Size: "wide", Side: "front", Subject: "boathouse"}, "the-jetty"); !strings.Contains(view, "The Jetty") {
		t.Errorf("a scene that was moved is framed as %q", view)
	}
	// Who is carried out of a room is in the people of the next place, its plan is told so, and has to say where they are.
	// Whom the plan says somebody holds at its end is carried on from there.
	out := stretch{chapter: 1, people: []string{"ines"}, paragraphs: []Paragraph{{Number: 6}}, follows: true}
	s.Scenes = append(s.Scenes, Scene{ID: "ch1-sc5", Chapter: 1, Place: "the-jetty", Shots: []Shot{{ID: "x", Cast: []Cast{{Who: "ines"}}, Events: []string{"Ines waits"}}}})
	both := strings.Replace(stageOf(stageRow("ines", "tomas")), `{"who":"tomas","place":"beside the post"}`, `{"who":"tomas","place":"beside the post","held_by":"ines"}`, 1)
	alone = &model{t: t, answers: map[string][]string{opening(stageRules): {stageOf(stageRow("ines")), both}}}
	carrying := &outliner{ask: alone.ask, say: func(string) {}, script: s, carried: []carry{{who: "tomas", by: "ines"}}}
	if out.people = carrying.held(out); !slices.Equal(out.people, []string{"ines", "tomas"}) {
		t.Errorf("who is carried: %v", out.people)
	}
	carrying.carried = append(carrying.carried, carry{who: "ines", by: "nobody-here"})
	testcheck.NoError(t, carrying.stage(context.Background(), &s.Scenes[4], out))
	if q := alone.asked[0]; !strings.Contains(q, "PEOPLE SO FAR: the scene starts with these shots; tomas comes carried by ines\n") || !s.Scenes[4].Shots[0].has("tomas") ||
		!strings.Contains(alone.asked[1], "shot 1 does not say where tomas is: tomas comes carried by ines from the scene before") || !slices.Equal(carrying.carried, []carry{{who: "tomas", by: "ines"}}) {
		t.Errorf("who comes carried: %v after %s", carrying.carried, alone.asked)
	}
	kept := s.Scenes[4]
	// Whom a row has in arms after they went out is not carried on: a guest who had left stood by the door. Who came back
	// in that shot is.
	for _, back := range []bool{false, true} {
		end, want := Shot{ID: "y", Cast: only, Events: waits}, []carry(nil)
		if back {
			end, want = Shot{ID: "y", Cast: two, Events: []string{"Tomas comes back in"}}, []carry{{who: "tomas", by: "ines"}}
		}
		s.Scenes[4].Shots = []Shot{{ID: "x", Cast: two, Events: []string{"Tomas goes out"}, Leaves: []string{"tomas"}}, end}
		alone = &model{t: t, answers: map[string][]string{opening(stageRules): {strings.Replace(both, `"shots":[`, `"shots":[`+stageRow("ines", "tomas")+`,`, 1)}}}
		carrying = &outliner{ask: alone.ask, say: func(string) {}, script: s}
		if testcheck.NoError(t, carrying.stage(context.Background(), &s.Scenes[4], out)); !slices.Equal(carrying.carried, want) {
			t.Errorf("he went out, and is back in the last shot: %t, in her arms by its plan: carried on %v", back, carrying.carried)
		}
	}
	s.Scenes[4] = kept
	// Who is carried while the light of a place changes was there already: the plan of the second place is told where
	// everybody was, and is lit anew, which is what the second place is for. Who was in arms out of view has no place in the
	// shot before: the plan is told that they come carried. Told nothing of them, it was asked where they are after its
	// first answer.
	s.Places = append(s.Places, Place{ID: "the-jetty-in-the-dark", Name: "The Jetty in the Dark", Outdoors: true})
	s.Scenes = append(s.Scenes, Scene{ID: "ch1-sc6", Chapter: 1, Place: "the-jetty-in-the-dark", Shots: []Shot{{ID: "y", Cast: []Cast{{Who: "ines"}}, Events: []string{"Ines waits"}}}})
	out.place = "the-jetty-in-the-dark"
	for _, were := range []string{"ines: beside the post; tomas: beside the post. Then: Ines waits", "ines: beside the post. Then: Ines waits; tomas comes carried by ines"} {
		alone = &model{t: t, answers: map[string][]string{opening(stageRules): {both}}}
		carrying.ask = alone.ask
		testcheck.NoError(t, carrying.stage(context.Background(), &s.Scenes[5], out))
		if q := alone.asked[0]; !strings.Contains(q, "LIGHT SO FAR: none yet\nPEOPLE SO FAR: "+were+"\n") {
			t.Errorf("the jetty in another light: %s", q)
		}
		s.Scenes[4].Shots[0].Places = s.Scenes[4].Shots[0].Places[:1]
	}
	for look, want := range map[string]bool{"The same jetty as before, now in daylight": true, "Unchanged from the first scene.": true, "see The Jetty": true, "A jetty as described above": true,
		"A shed identical to The Boathouse, with more fog": true, "Same as the kitchen, but colder": true,
		"The boathouse, identical to before": true, "The boathouse by night: unchanged from before, but lit by one lamp": true, "The boathouse as described, now by lamplight": true,
		"A shed with oil lamps as in Edwardian boathouses": false, "A hall panelled as in the other rooms of the house": false, "Wet planks, the same as before but darker": true, "A shed like the boathouse, as in chapter 1": true,
		"Planks of the same stone as the quay": false, "A wall identical to the one opposite, as described on its sign": false} {
		if found := s.reviewPlace("The Jetty by Day", look); slices.ContainsFunc(found, func(f Finding) bool { return f.Code == "look_of_another_place" }) != want {
			t.Errorf("the look %q refers back: %t, in %v", look, !want, found)
		}
	}
	if bell := s.place("boathouse").Landmarks[1]; bell.Place != "above the door" {
		t.Errorf("the bell is now %s", bell.Place)
	}
	for id, want := range map[string]string{"chair-ines": "Ines", "tomas's bench": "Tomas", "bell": "", "pines-by-the-gate": "", "ines-rock": ""} {
		if got := s.sitter(id); got != want {
			t.Errorf("the landmark %q is named after %q", id, got)
		}
	}
	if again := m.asked[1]; !strings.Contains(again, `the landmark "L2" has no name`) || !strings.Contains(again, "where the landmark rail is by the things around it") {
		t.Errorf("asked again: %s", again)
	}
	family := &Script{Characters: []Character{{Name: "Mr. Gray"}, {Name: "Anna Gray"}, {Name: "Captain Stone"}}}
	for from, want := range map[string]string{
		"Gray marble, on the right wall": "Gray marble, on the right wall", "beside Mr. Gray, under the window": "under the window",
		"to the left of Anna": "", "Stone steps, beside Stone": "Stone steps", "against the back wall, brightly burning": "against the back wall",
	} {
		if got := family.fixed(Landmark{Place: from}).Place; got != want {
			t.Errorf("a landmark %q is %q", from, got)
		}
	}
	for from, want := range map[string]string{
		"The Jetty (After the Bell)": "The Jetty", "The Jetty (Dawn)": "The Jetty (Dawn)", "The Jetty (After the Collapse)": "The Jetty (After the Collapse)",
		"The Cave (Upper Level)": "The Cave (Upper Level)",
	} {
		if got := samePlace(from, []string{"the jetty", from}); got != want {
			t.Errorf("%s is %s", from, got)
		}
	}
	o := outliner{script: &Script{Places: []Place{{Name: "The Jetty by Night", Landmarks: []Landmark{{ID: "post"}}}, {Name: "The Jetty, Dawn"}, {Name: "The Jetty Kiosk"}}}}
	if dawn, kiosk := o.laidOut(&o.script.Places[1]), o.laidOut(&o.script.Places[2]); len(dawn) != 1 || kiosk != nil {
		t.Errorf("at dawn %v, in the kiosk %v", dawn, kiosk)
	}
	// A place whose whole name is its weather or its light has the layout of no other such place.
	for _, row := range []struct {
		laid, other string
		same        bool
	}{{"The Storm", "The Fog", false}, {"The Night", "The Morning", false}, {"(Night)", "(Day)", false}, {"The Jetty", "The Jetty by Day", true}, {"The Room", "The Room in the Dark", true}} {
		o := outliner{script: &Script{Places: []Place{{Name: row.laid, Landmarks: []Landmark{{ID: "post"}}}, {Name: row.other}}}}
		if got := o.laidOut(&o.script.Places[1]) != nil; got != row.same {
			t.Errorf("%q is laid out as %q is: %t", row.other, row.laid, got)
		}
	}
}
