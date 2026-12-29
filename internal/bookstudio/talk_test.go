package bookstudio

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// Half of a story's talk was not in its film, and lines were said by others than in the book.
func TestTheBookSaysWhoSpeaks(t *testing.T) {
	t.Parallel()
	part := []Paragraph{
		{1, `"Hark at the wind," said Captain Stone.`},
		{2, `"I'm listening," he said, "and I hear nothing."`},
		{3, `The "Seagull" lay at the quay.`},
		{4, `"First, a story that is not over,`},
		{5, `"and goes on here." The visitor was silent.`},
		{6, `ATTENTION ALL PASSENGERS.`},
	}
	m := &model{t: t, answers: map[string][]string{opening(talkRules): {
		`{"quotes":[{"quote":1,"who":"visitor"}]}`,
		`{"quotes":[{"quote":1,"who":"stone"},{"quote":1,"who":"visitor"},{"quote":2,"who":"visitor"},{"quote":3,"who":""},{"quote":4,"who":"visitor"},{"quote":5,"who":"visitor"},{"quote":6,"who":"speaker"}]}`,
		`{"quotes":[{"quote":1,"who":"visitor"},{"quote":2,"who":"visitor"},{"quote":3,"who":""},{"quote":4,"who":"visitor"},{"quote":5,"who":"visitor"},{"quote":6,"who":"speaker"}]}`,
	}}}
	o := &outliner{ask: m.ask, say: func(string) {}, talk: map[int][]Talk{}, script: &Script{
		Characters: []Character{{ID: "stone", Name: "Captain Stone"}, {ID: "visitor", Name: "Visitor"}, {ID: "cat", Name: "Pilot"}},
		Voices:     []Voice{{ID: "stone", Name: "Captain Stone", Of: "stone"}, {ID: "visitor", Name: "Visitor", Of: "visitor"}, {ID: "speaker", Name: "Harbour Speaker"}, {ID: "teller", Name: "Narrator", Tells: true}},
	}}
	testcheck.NoError(t, o.hear(context.Background(), part))
	want := map[int][]Talk{
		1: {{Who: "stone", Line: "Hark at the wind."}},
		2: {{Who: "visitor", Line: "I'm listening, and I hear nothing."}},
		4: {{Who: "visitor", Line: "First, a story that is not over."}},
		5: {{Who: "visitor", Line: "and goes on here."}},
		6: {{Voice: "speaker", Line: "ATTENTION ALL PASSENGERS."}},
	}
	for _, p := range part {
		if !slices.Equal(o.talk[p.Number], want[p.Number]) {
			t.Errorf("paragraph %d says %v, want %v", p.Number, o.talk[p.Number], want[p.Number])
		}
	}
	if q := m.asked[0]; !strings.Contains(q, `[1] (stone) "Hark at the wind," said`) || !strings.Contains(q, `[2] (1) "I'm listening," he said, (2) "and I hear`) || strings.Contains(q, "Pilot") || strings.Contains(q, "Narrator") {
		t.Errorf("asked %s", q)
	}
	if len(m.asked) != 3 || !strings.Contains(m.asked[1], "quotation 2 has no entry") || !strings.Contains(m.asked[2], "quotation 1 has two entries") {
		t.Errorf("an answer missing or repeating a quotation: %q", m.asked)
	}
	// A voice heard but never seen can share a name with a cast member.
	// Neither casting order nor a shared surname decides the speaker.
	o.script.Voices = append(o.script.Voices, Voice{ID: "radio", Name: "Stone"})
	m.answers[opening(talkRules)] = []string{`{"quotes":[{"quote":1,"who":"stone"}]}`}
	testcheck.NoError(t, o.hear(t.Context(), []Paragraph{{7, `"Hello," said Stone.`}}))
	if got := o.talk[7]; len(got) != 1 || got[0].Who != "stone" || len(m.asked) != 4 {
		t.Errorf("ambiguous name bypassed speaker assignment: %v, questions %d", got, len(m.asked))
	}
}

// saying is a stretch in which Ines and Tomas take turns with lines of so many words.
func saying(o *outliner, words ...int) stretch {
	each := stretch{people: []string{"ines", "tomas"}}
	for n, count := range words {
		p := Paragraph{Number: n + 1, Text: strings.TrimSpace(strings.Repeat("word ", count))}
		each.paragraphs = append(each.paragraphs, p)
		o.talk[p.Number] = []Talk{{Who: each.people[n%2], Line: p.Text}}
	}
	return each
}

func TestShotsGoWhereTheBookNeedsThem(t *testing.T) {
	t.Parallel()
	o := &outliner{say: func(string) {}, talk: map[int][]Talk{}, changes: map[string][]change{}}
	prose := func(sentences int) stretch {
		return stretch{paragraphs: []Paragraph{{Number: 100, Text: strings.TrimSpace(strings.Repeat("The bell rang over the water again and again. ", sentences))}}}
	}
	for wanted, want := range map[int][]int{0: {1, 1, 1, 3}, 100: {1, 12, 83, 4}, 5: {1, 1, 1, 3}} {
		stretches := []stretch{prose(1), prose(45), prose(334), saying(o, 20, 20, 20, 5)}
		o.shotsFor(stretches, wanted)
		var got []int
		for _, each := range stretches {
			got = append(got, len(each.shots))
		}
		if !slices.Equal(got, want) {
			t.Errorf("for %d shots: %v, want %v", wanted, got, want)
		}
	}
}

func TestEveryLineOfTheBookHasItsShot(t *testing.T) {
	t.Parallel()
	o := &outliner{say: func(string) {}, talk: map[int][]Talk{}, changes: map[string][]change{"ines": {{paragraph: 7, outfit: "coat"}}}}
	one := []stretch{saying(o, 12, 8, 14, 90, 3, 9, 4, 6, 30, 30)}
	o.talk[8] = []Talk{{Voice: "speaker", Line: "The ferry leaves."}}
	speech := "One bell rang, and nobody pulled the rope of it. "
	o.talk[4] = []Talk{{Who: "tomas", Line: strings.TrimSpace(strings.Repeat(speech, 9))}}
	o.shotsFor(one, 0)
	now := limitsNow()
	var said [11]string
	next := 1
	for n, shot := range one[0].shots {
		seconds, lips, heard := 0.0, false, false
		for _, line := range shot.talk {
			rate := now.SpokenWordsPerSecond.Value
			if line.Voice != "" {
				rate = now.NarratedWordsPerSecond.Value
			}
			lips, heard = lips || line.Who != "", heard || line.Voice != ""
			seconds += float64(len(strings.Fields(line.Line))) / rate
		}
		first, last := shot.paragraphs[0].Number, shot.last()
		if seconds > now.talkSeconds() || lips && heard || first != next && first != next-1 || first < 7 && last >= 7 {
			t.Errorf("shot %d has paragraphs %d to %d and %.1f seconds of talk: %v", n+1, first, last, seconds, shot.talk)
		}
		// A shot's lines are those of its own paragraphs, and a speech that one shot has no time for goes on in the next.
		at := 0
		for _, p := range shot.paragraphs {
			for at < len(shot.talk) && strings.Contains(p.Text+" "+o.talk[p.Number][0].Line, shot.talk[at].Line) && o.talk[p.Number][0].speaker() == shot.talk[at].speaker() {
				said[p.Number] = strings.TrimSpace(said[p.Number] + " " + shot.talk[at].Line)
				at++
				break
			}
		}
		if at != len(shot.talk) {
			t.Errorf("shot %d says what its paragraphs do not: %v", n+1, shot.talk)
		}
		next = last + 1
	}
	for number, lines := range o.talk {
		if said[number] != lines[0].Line {
			t.Errorf("of paragraph %d the film says %q, and the book %q", number, said[number], lines[0].Line)
		}
	}
	if next != 11 {
		t.Errorf("the shots end at paragraph %d of 10", next-1)
	}
	// The pieces that one question asks about have all of them, and at most as many as it takes.
	var sizes []int
	for n, scene := range one[0].scenes() {
		if sizes = append(sizes, len(scene.shots)); scene.goesOn != (n > 0) || len(scene.shots) > now.ShotsPerScene.count() {
			t.Errorf("piece %d has %d shots, and goes on: %t", n+1, len(scene.shots), scene.goesOn)
		}
	}
	if len(one[0].shots) < 9 || len(sizes) < 2 {
		t.Errorf("%d shots in pieces of %v", len(one[0].shots), sizes)
	}
}

// The writer has the picture and the acting; the lines are the book's, whatever it answers.
func TestTheLinesOfAShotAreTheBooks(t *testing.T) {
	t.Parallel()
	const bell, who, look = "The bell is ringing.", "Who pulls the rope?", "I will look."
	shot := Shot{Talk: []Talk{{Who: "tomas", Line: bell}, {Who: "ines", Line: who}, {Voice: "speaker", Line: look}}}
	for n, row := range []struct {
		beats []Beat
		want  []string
	}{
		{nil, []string{"tomas//" + bell, "ines//" + who, "/speaker/" + look}},
		{[]Beat{{Who: "tomas", Does: "points", Line: bell}, {Who: "ines", Does: "turns", Line: who}, {Voice: "speaker", Line: look}, {Who: "tomas", Does: "nods"}},
			[]string{"tomas/points//" + bell, "ines/turns//" + who, "/speaker/" + look, "tomas/nods"}},
		// A line given to somebody else, one that is left out, one said twice and one that is not in the book.
		{[]Beat{{Who: "ines", Does: "kneels", Line: who}, {Who: "ines", Does: "waits", Line: bell}, {Who: "tomas", Line: "Hello."}},
			[]string{"tomas//" + bell, "ines/kneels//" + who, "ines/waits", "/speaker/" + look}},
		{[]Beat{{Who: "ines", Does: "listens", Line: bell, Tone: "low"}},
			[]string{"ines/listens", "tomas//" + bell, "ines//" + who, "/speaker/" + look}},
	} {
		var got []string
		for _, b := range shot.speak(row.beats) {
			said := b.Who
			if b.Does != "" {
				said += "/" + b.Does
			}
			if b.Line != "" {
				said += "/" + b.Voice + "/" + b.Line
			}
			got = append(got, said)
		}
		if !slices.Equal(got, row.want) {
			t.Errorf("row %d: %q, want %q", n, got, row.want)
		}
	}
	// Asked for a shot, the model can choose no other words, and the review does not ask it to change the book's.
	m := ferryModel(t)
	m.book = strings.Replace(ferry, "he said", "the young sailor said", 1)
	people := m.answers[opening(peopleRules)]
	people[0] = strings.Replace(people[0], `"name":"Tomas"`, `"name":"Tomas","aliases":["The Young Sailor"]`, 1)
	s := outlined(t, m)
	// The source has only a line and a cast alias. The planner's
	// proposed pointing gesture has no support in it.
	bellShot := &s.Scenes[1].Shots[1]
	if len(bellShot.Events) != 0 {
		t.Fatalf("invented action in speech: %v", bellShot.Events)
	}
	bellShot.Source += " Ines waits beside the post."
	m.answers[opening(clipRules)], m.asked = []string{written}, nil
	testcheck.NoError(t, s.write(context.Background(), m.ask, nil, &s.Scenes[1], 1, ""))
	says := s.Scenes[1].Shots[1].Beats
	if len(m.asked) != 1 || !strings.Contains(m.asked[0], "LINES, in the order in which they are said:\n- tomas: The bell, it is ringing by itself.\n") || fmt.Sprint(says) != "[{ines waits calm   } {tomas   The bell, it is ringing by itself.  }]" {
		t.Errorf("the shot has the beats %v after %q", says, m.asked)
	}
	// A person may have a line changed.
	m.answers[opening(clipRules)] = []string{strings.Replace(written, `"line":""`, `"line":"The bell rings."`, 1)}
	testcheck.NoError(t, s.Rewrite(context.Background(), m.ask, "ch1-sc2-sh02", "Let Ines say that the bell rings."))
	if says := s.Scenes[1].Shots[1].says(); !slices.Equal(says, []string{"The bell rings."}) {
		t.Errorf("rewritten, it says %q", says)
	}
}

// Both saved adaptations gave the father a different final wish. The
// prose reports the action without saying which words he used.
func TestReportedSpeechKeepsTheActionWithoutInventingWords(t *testing.T) {
	t.Parallel()
	s := crossing()
	shot := s.Scenes[0].Shots[0]
	shot.Source = "He found the charm and frantically breathed his third and last wish."
	answer := &clipAnswer{Action: "Tomas holds the charm.", Beats: []beatAnswer{
		{Who: "tomas", Does: "raises the charm", Line: "Bring him home.", Tone: "urgent"},
		{Voice: "ines", Line: "He found the charm."},
	}}
	got := s.apply(shot, answer, false, false)
	if len(got.Beats) != 2 || got.Beats[0] != (Beat{Who: "tomas", Does: "raises the charm"}) || got.Beats[1].Line != "He found the charm." || got.Beats[1].Voice != "ines" {
		t.Errorf("the book gives no words for the wish: %+v", got.Beats)
	}
	changed := s.apply(shot, answer, true, false)
	if !slices.Equal(changed.says(), []string{"Bring him home."}) {
		t.Errorf("the director asked for a new line: %+v", changed.Beats)
	}
}

// A line can occur twice, even with the same speaker. Membership alone
// cannot tell whether the finished beats preserve the assigned dialogue.
func TestReviewAssignedDialogue(t *testing.T) {
	t.Parallel()
	s := crossing()
	s.character("tomas").Name = "Tomas Vale"
	s.voice("speaker").Name = "Tomas Radio"
	// The plan and the actors can agree and still contradict the book.
	// An echo by a second speaker cannot be attributed by its words alone.
	for _, tc := range []struct {
		source string
		wrong  bool
	}{
		{`"Wait," said Tomas.`, true},
		{`"Wait," said Vale.`, true},
		{`"Wait," said Tomas Vale.`, true},
		{`"Wait," said Tomas Radio.`, true},
		{`“Wait.” Ines whispered.`, false},
		{`"Wait," said Tomas. "Wait," said Ines.`, false},
		{`"Wait," said Tomas. "Wait," he repeated.`, false},
		{`"Wait," said Tomas. "Wait," Tomas repeated.`, true},
	} {
		shot := &s.Scenes[0].Shots[0]
		shot.Source = tc.source
		shot.Talk = []Talk{{Who: "ines", Line: "Wait."}}
		shot.Beats = []Beat{{Who: "ines", Line: "Wait."}}
		wrong := slices.ContainsFunc(s.Review(), func(f Finding) bool {
			return f.Code == "said_by_another" && f.Shot == shot.ID && !f.Stops && strings.Contains(f.Detail, "Tomas")
		})
		if wrong != tc.wrong {
			t.Errorf("speaker conflict for %s = %v, want %v", tc.source, wrong, tc.wrong)
		}
	}
	s.character("ines").Name = "Ines Vale"
	s.Scenes[0].Shots[0].Source = `"Wait," said Vale.`
	if slices.ContainsFunc(s.Review(), func(f Finding) bool { return f.Code == "said_by_another" }) {
		t.Error("shared surname decided the speaker")
	}
	s = crossing()
	first := &s.Scenes[0].Shots[0]
	a, b := Beat{Who: "ines", Line: "Wait."}, Beat{Who: "tomas", Line: "Wait."}
	first.Talk = []Talk{{Who: a.Who, Line: a.Line}, {Who: b.Who, Line: b.Line}, {Who: a.Who, Line: a.Line}}
	second := &s.Scenes[0].Shots[1]
	second.Talk = []Talk{{Voice: "speaker", Line: second.Beats[1].Line}}
	for _, tc := range []struct {
		beats []Beat
		shot  string
	}{
		{[]Beat{a, {Who: "ines", Does: "turns"}, b, a}, ""},
		{[]Beat{a, b}, "a"},
		{[]Beat{a, b, a, a}, "a"},
		{[]Beat{a, a, b}, "a"},
		{[]Beat{a, {Who: "tomas", Line: "Go."}, a}, "a"},
		{nil, "a"},
		{[]Beat{a, b, a}, "b"},
	} {
		first.Beats = tc.beats
		if tc.shot == "b" {
			second.Beats[1].Voice = "ines"
		}
		var got []string
		for _, f := range s.Review() {
			if f.Code == "dialogue_changed" {
				if f.Stops || f.Detail == "" || f.Fix == "" {
					t.Errorf("a director may change the line: %+v", f)
				}
				got = append(got, f.Shot)
			}
		}
		if strings.Join(got, ",") != tc.shot {
			t.Errorf("beats %+v: dialogue changes %v, want %q", tc.beats, got, tc.shot)
		}
	}
}

// Shot.Source, Talk and Beats are all editable. A lost line can leave
// those three in agreement, even after an entire scene is removed.
func TestMovieDialogueAgainstStoredBook(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	const source = "Chapter 1\n\n“Wait,” said Tomas. “Wait,” said Ines.\n\nChapter 2\n\n“Take the last boat,” said Ines."
	tomas := Beat{Who: "tomas", Line: "Wait."}
	ines := Beat{Who: "ines", Line: "Wait!"}
	take := Beat{Who: "ines", Line: "Take the"}
	boat := Beat{Who: "ines", Line: "last boat."}
	for _, tc := range []struct {
		first, second []Beat
		want          string
	}{
		{[]Beat{tomas, ines}, []Beat{take, boat}, ""},
		{[]Beat{tomas, ines}, []Beat{take, boat, ines}, "Wait"},
		{[]Beat{tomas}, []Beat{take, boat}, "Wait"},
		{[]Beat{ines, tomas}, []Beat{take, boat}, "Tomas"},
		{[]Beat{ines, ines}, []Beat{take, boat}, "Tomas Vale"},
		{[]Beat{tomas, ines, ines}, []Beat{take, boat}, "Wait"},
		{[]Beat{tomas, ines}, []Beat{boat, take}, "Take"},
		{[]Beat{tomas, ines}, nil, "Take"},
		{[]Beat{tomas, ines, take}, []Beat{boat}, "Take"},
	} {
		f := river()
		f.Script.character("tomas").Name = "Tomas Vale"
		shots := f.Script.Scenes[0].Shots
		shots[0].Beats = tc.first[:1]
		shots[1].Beats = tc.first[1:]
		second := &f.Script.Scenes[1]
		second.Shots[0].Beats = tc.second
		if len(tc.second) > 1 {
			second.Shots[0].Beats = tc.second[:1]
			last := second.Shots[0]
			last.ID, last.Beats = "d", tc.second[1:]
			second.Shots = append(second.Shots, last)
		}
		for _, sc := range f.Script.Scenes {
			for i := range sc.Shots {
				sh := &sc.Shots[i]
				for _, b := range sh.Beats {
					sh.Talk = append(sh.Talk, Talk{Who: b.Who, Line: b.Line})
				}
			}
		}
		id := testcheck.Must(m.Create(ctx, f, source))(t).ID
		state := testcheck.Must(m.State(ctx, id))(t)
		var got []Finding
		for _, finding := range state.Found {
			if finding.Code == "book_dialogue" {
				got = append(got, finding)
			}
		}
		if tc.want == "" && len(got) != 0 || tc.want != "" && (len(got) != 1 || got[0].Stops || !strings.Contains(got[0].Detail, tc.want)) {
			t.Errorf("first %v, second %v: want %q, got %+v", tc.first, tc.second, tc.want, got)
		}
	}
	// The outliner judged a ship's name unspoken. Keep that judgement
	// visible after saving and compare the dialogue that follows it.
	const passage = "The “Seagull” came in. “Wait,” said Tomas. “Wait,” said Ines."
	book := testcheck.Must(ReadBook(passage))(t)
	f := river()
	answers := &model{t: t, answers: map[string][]string{opening(talkRules): {
		`{"quotes":[{"quote":1,"who":""}]}`,
	}}}
	o := outliner{script: &f.Script, ask: answers.ask, say: func(string) {}, talk: map[int][]Talk{}}
	testcheck.NoError(t, o.hear(ctx, book.Chapters[0].Paragraphs))
	f.Script.Scenes = f.Script.Scenes[:1]
	for i, b := range []Beat{tomas, ines} {
		shot := &f.Script.Scenes[0].Shots[i]
		shot.Beats, shot.Talk = []Beat{b}, o.talk[1][i:i+1]
	}
	// Review every saved stage against the actual book, including an
	// unfinished second shot. The first shot's beats must take priority
	// over an outdated assignment once it has been written.
	f.Script.Raw = []rawScene{{Chapter: 1, Place: "jetty", Paragraphs: []rawParagraph{{Number: 1, Source: passage, Talk: o.talk[1]}}}}
	for _, stage := range []string{"written", "partial", "raw"} {
		switch stage {
		case "partial":
			shots := f.Script.Scenes[0].Shots
			shots[0].Talk = []Talk{{Who: "ines", Line: "Wait."}}
			shots[1].Action, shots[1].Beats = "", nil
		case "raw":
			f.Script.Scenes = nil
		}
		t.Run(stage, func(t *testing.T) {
			for _, tc := range []struct{ text, mismatch string }{
				{passage, ""},
				{strings.Replace(passage, "said Ines", "said Tomas", 1), "Tomas"},
				{strings.Replace(passage, "Seagull", "Kestrel", 1), "Kestrel"},
				{strings.Replace(passage, "came in.", "said Tomas.", 1), "Seagull"},
				{passage + " “Come back,” said Ines.", "Come back"},
			} {
				id := testcheck.Must(m.Create(ctx, f, tc.text))(t).ID
				state := testcheck.Must(m.State(ctx, id))(t)
				var excluded, changed []string
				for _, finding := range state.Found {
					switch finding.Code {
					case "unspoken_quote":
						excluded = append(excluded, finding.Detail)
					case "book_dialogue":
						changed = append(changed, finding.Detail)
					}
				}
				if tc.text == passage && (len(excluded) != 1 || !strings.Contains(excluded[0], "Seagull")) ||
					tc.mismatch == "" && len(changed) != 0 || tc.mismatch != "" && (len(changed) != 1 || !strings.Contains(changed[0], tc.mismatch)) {
					t.Errorf("%q: exclusions %v, changes %v, want %q", tc.text, excluded, changed, tc.mismatch)
				}
			}
		})
	}
}

// Keep the book's names through casting, assignment and review.
func TestScriptSpeakerAliases(t *testing.T) {
	t.Parallel()
	part := []Paragraph{
		{1, "The pilot paced the deck. I must be ready, the boy thought."},
		{2, "“Wait,” the boy told him. “Look up.”"},
		{3, "“What is it?”"},
		{4, "“A flare,” said the boy softly. “To port.”"},
		{5, "“I'll signal,” the pilot said."},
	}
	const cast = `{"people":[
		{"name":"Tomas","aliases":["the boy"],"seen":true,"look":"a boy in blue","voice":"high","sample":"Look up."},
		{"name":"Ines","aliases":["the pilot"],"seen":true,"look":"a woman in green","voice":"low","sample":"I'll signal."},
		{"name":"Narrator","tells":true,"voice":"calm","sample":"The pilot paced the deck."}]}`
	m := &model{t: t, answers: map[string][]string{
		opening(peopleRules): {cast},
		opening(talkRules): {
			`{"quotes":[{"quote":1,"who":"tomas"}]}`,
			`{"quotes":[{"quote":1,"who":"ines"}]}`,
		},
	}}
	o := outliner{script: &Script{}, ask: m.ask, say: func(string) {}, talk: map[int][]Talk{}}
	testcheck.NoError(t, o.cast(t.Context(), part))
	testcheck.NoError(t, o.hear(t.Context(), part))
	if len(m.asked) != 3 || !strings.Contains(m.asked[1], "(tomas) “Look up.”") || !strings.Contains(m.asked[2], "same speaker") {
		t.Fatalf("expected one reconsideration of the untagged reply: %v", m.asked)
	}
	for i, want := range []Talk{{Who: "tomas", Line: "Wait. Look up."}, {Who: "ines", Line: "What is it?"}, {Who: "tomas", Line: "A flare. To port."}, {Who: "ines", Line: "I'll signal."}} {
		if got := o.talk[i+2]; !slices.Equal(got, []Talk{want}) {
			t.Errorf("paragraph %d got %v, want %v", i+2, got, want)
		}
	}
	s := o.script
	if s.sitter("ines wooden chair") != "Ines" || s.sitter("ines-rock") != "" || s.sitter("tomas seat") != "Tomas" {
		t.Error("named seats confused with landmarks")
	}
	l := s.fixed(Landmark{ID: "rail", Place: "a metal rail, behind the boy, held by ines, on deck"})
	if l.Place != "a metal rail, on deck" || len(s.reviewPlace("ship", "A deck with the boy at the rail.")) == 0 {
		t.Errorf("cast not separated from location: %+v", l)
	}
	if got := stageLight("as in the shot before", "moonlight"); got != "moonlight" {
		t.Errorf("lighting %q", got)
	}
	// A paragraph can end with a different speaker than the one who
	// started it. The boy speaks first and third, with a reply in between.
	m.answers[opening(talkRules)] = []string{`{"quotes":[{"quote":1,"who":"tomas"},{"quote":2,"who":"ines"}]}`}
	testcheck.NoError(t, o.hear(t.Context(), []Paragraph{
		{6, "“Look!” Ines raised her arm. “Which way?”"},
		{7, "“North,” the boy said."},
	}))
	if got := o.talk[6]; len(got) != 2 || got[1].Who != "ines" {
		t.Errorf("changed speakers within a paragraph: %v", got)
	}

	// A batch assigned a question to the person explicitly answering it.
	// Reread that line on its own, without suggesting the previous guess
	// or changing an unrelated line. A speaker can also really continue.
	for _, tc := range []struct{ question, answer, who string }{
		{"“Will you steer? The tide is turning.”", "“I will,” the boy said. “Where to?”", "ines"},
		{"“Wait for me!”", "“I'm coming,” the boy called.", "tomas"},
	} {
		m.asked = nil
		m.answers[opening(talkRules)] = []string{
			`{"quotes":[{"quote":1,"who":"ines"},{"quote":2,"who":"tomas"}]}`,
			fmt.Sprintf(`{"quotes":[{"quote":1,"who":%q}]}`, tc.who),
		}
		testcheck.NoError(t, o.hear(t.Context(), []Paragraph{
			{8, "“Watch the harbour.”"}, {9, "A bell rang."},
			{10, tc.question}, {11, tc.answer},
		}))
		if len(m.asked) != 2 || strings.Contains(m.asked[1], "YOUR LAST ANSWER") ||
			!strings.Contains(m.asked[1], "[10] (1) "+tc.question) || !strings.Contains(m.asked[1], "[11] (tomas)") ||
			len(o.talk[8]) != 1 || o.talk[8][0].Who != "ines" || len(o.talk[10]) != 1 || o.talk[10][0].Who != tc.who ||
			len(o.talk[11]) != 1 || o.talk[11][0].Who != "tomas" {
			t.Fatalf("rereading %s: questions %v, talk %v", tc.question, m.asked, o.talk)
		}
	}
	// An exchange split between requests must let the reader revisit the
	// earlier guess too. The reply confirms the boy was the respondent.
	var exchange []Paragraph
	var labels []string
	for n := 1; n < quotesPerQuestion; n++ {
		exchange = append(exchange, Paragraph{n, "“Ready,” she said."})
		labels = append(labels, fmt.Sprintf(`{"quote":%d,"who":"ines"}`, n))
	}
	exchange = append(exchange, Paragraph{8, "“Can you see me?”"}, Paragraph{9, "“Yes, Ines.”"})
	m.asked = nil
	m.answers[opening(talkRules)] = []string{
		`{"quotes":[` + strings.Join(labels, ",") + `,{"quote":8,"who":"tomas"}]}`,
		`{"quotes":[{"quote":1,"who":"tomas"}]}`,
		`{"quotes":[{"quote":1,"who":"ines"},{"quote":2,"who":"tomas"}]}`,
	}
	testcheck.NoError(t, o.hear(t.Context(), exchange))
	if len(m.asked) != 3 || !strings.Contains(m.asked[2], "[8] (1) “Can you see me?”\n[9] (2) “Yes, Ines.”") ||
		strings.Contains(m.asked[2], "(ines)") || o.talk[8][0].Who != "ines" || o.talk[9][0].Who != "tomas" {
		t.Fatalf("exchange across two requests: %v, talk %v", m.asked, o.talk)
	}
}

func TestDisputedTurnContext(t *testing.T) {
	t.Parallel()
	s := Script{
		Characters: []Character{{ID: "tomas", Name: "Tomas"}, {ID: "ines", Name: "Ines"}},
		Voices:     []Voice{{ID: "tomas", Of: "tomas"}, {ID: "ines", Of: "ines"}},
	}
	m := &model{t: t, answers: map[string][]string{opening(talkRules): {
		`{"quotes":[{"quote":1,"who":"ines"},{"quote":2,"who":"tomas"},{"quote":3,"who":"tomas"}]}`,
		`{"quotes":[{"quote":1,"who":"ines"}]}`,
	}}}
	o := outliner{script: &s, talk: map[int][]Talk{}, ask: m.ask}
	part := []Paragraph{
		{21, "“The chart is in the cabin.”"},
		{22, "“Read it while I’m out.”"},
		{23, "“Should we sail at dawn?”"},
		{24, "“Yes,” Tomas said."},
	}
	testcheck.NoError(t, o.hear(t.Context(), part))
	if len(m.asked) != 2 {
		t.Fatalf("expected one reread beside the named reply, got %d requests", len(m.asked))
	}
	_, follow, _ := strings.Cut(m.asked[1], "QUOTATIONS TO ASSIGN:")
	for _, cue := range []string{"[22] tomas (inferred)", "[24] tomas (explicit)", "(1) in paragraph [23]", "ines and tomas are taking turns"} {
		if !strings.Contains(follow, cue) {
			t.Errorf("missing %q in %s", cue, follow)
		}
	}
	if strings.Contains(follow, "(2) in paragraph") || strings.Contains(follow, "[23] tomas") ||
		o.talk[21][0].Who != "ines" || o.talk[22][0].Who != "tomas" || o.talk[23][0].Who != "ines" || o.talk[24][0].Who != "tomas" {
		t.Errorf("disputed guesses shown or neighboring speakers changed: %s, %v", follow, o.talk)
	}
	// If the named reply really is a continuation, reconsider the other
	// disputed turn once, without moving the confirmed speaker.
	part[2].Text = "“One more thing.”"
	part[3].Text = "“Keep the chart dry,” Tomas said."
	m.asked = nil
	m.answers[opening(talkRules)] = []string{
		`{"quotes":[{"quote":1,"who":"ines"},{"quote":2,"who":"tomas"},{"quote":3,"who":"tomas"}]}`,
		`{"quotes":[{"quote":1,"who":"tomas"}]}`,
		`{"quotes":[{"quote":1,"who":"tomas"}]}`,
	}
	testcheck.NoError(t, o.hear(t.Context(), part))
	if len(m.asked) != 3 || !strings.Contains(m.asked[2], "(1) in paragraph [22]") || strings.Contains(m.asked[2], "(2) in paragraph") ||
		o.talk[22][0].Who != "tomas" || o.talk[23][0].Who != "tomas" || o.talk[24][0].Who != "tomas" {
		t.Fatalf("continued speech was reassigned or repeatedly questioned: %v, %v", m.asked, o.talk)
	}
}

func TestIntroducedSpeech(t *testing.T) {
	t.Parallel()
	s := Script{
		Characters: []Character{{ID: "tomas", Name: "Tomas"}, {ID: "ines", Name: "Ines", Aliases: []string{"the pilot"}}},
		Voices:     []Voice{{ID: "tomas", Of: "tomas"}, {ID: "ines", Of: "ines"}},
	}
	book := testcheck.Must(ReadBook("The harbour was still.\n\nThen Ines asked:\n\n“Are you ready?”\n\nTomas replied:\n\n\"Yes.\"\n\nThe pilot said:\n\n“Go.”\n\nTomas said:\n\n“Wait,” Ines said."))(t)
	o := outliner{script: &s, talk: map[int][]Talk{}, say: func(string) {}, ask: func(context.Context, string, string, map[string]any, ...string) (string, error) {
		return "", fmt.Errorf("asked the model to guess an explicit speaker")
	}}
	for _, part := range book.Chapters[0].parts(7) {
		testcheck.NoError(t, o.hear(t.Context(), part))
	}
	beats := []Beat{{Who: "ines", Line: "Are you ready?"}, {Who: "tomas", Line: "Yes."}, {Who: "ines", Line: "Go."}, {Who: "ines", Line: "Wait."}}
	for i, want := range beats {
		if got := o.talk[3+2*i]; len(got) != 1 || got[0].Who != want.Who || got[0].Line != want.Line {
			t.Errorf("turn %d = %v, want %v", i, got, want)
		}
	}
	s.Scenes = []Scene{{Chapter: 1, Shots: []Shot{{Beats: beats}}}}
	if got := s.reviewBook(book); len(got) != 0 {
		t.Fatal(got)
	}
	beats[0].Who = "tomas"
	if got := s.reviewBook(book); len(got) != 1 || !strings.Contains(got[0].Detail, "Ines") {
		t.Fatalf("missed incorrect speaker after a paragraph break: %v", got)
	}
	// The introduction governs just the opening quote. A shared name
	// in another introduction gives neither speaker priority.
	s.Characters[0].Name, s.Characters[1].Name = "Tomas Stone", "Ines Stone"
	m := &model{t: t, answers: map[string][]string{opening(talkRules): {
		`{"quotes":[{"quote":1,"who":"ines"},{"quote":2,"who":"tomas"}]}`,
	}}}
	o.ask = m.ask
	testcheck.NoError(t, o.hear(t.Context(), []Paragraph{
		{10, "Tomas called:"}, {11, "“Hello!” There was an echo. “Who is there?”"},
		{12, "Stone answered:"}, {13, "“A friend.”"},
	}))
	if got := o.talk[11]; len(got) != 2 || got[0].Who != "tomas" || got[1].Who != "ines" || len(o.talk[13]) != 1 || o.talk[13][0].Who != "tomas" {
		t.Fatalf("introductory tag leaked: %v", o.talk)
	}
}

func TestThoughtsAndSpeechTags(t *testing.T) {
	t.Parallel()
	const actor = `{"name":"Ines","aliases":["the pilot"],"seen":true,"look":"a woman in green","voice":"low","sample":"Ready."`
	const alone = `{"people":[` + actor + `,"tells":true}]}`
	const separate = `{"people":[` + actor + `},{"name":"Narrator","tells":true,"voice":"quiet","sample":"The pilot waited."}]}`
	for _, tc := range []struct{ prose, teller string }{
		{"The pilot waited. I need a coat, she thought.", "narrator"},
		{"They call me the pilot. I thought about the tide.", "ines"},
	} {
		m := &model{t: t, answers: map[string][]string{opening(peopleRules): {alone, separate}}}
		o := outliner{script: &Script{}, ask: m.ask, say: func(string) {}}
		testcheck.NoError(t, o.cast(t.Context(), []Paragraph{{1, tc.prose}}))
		if got := o.script.teller(); got == nil || got.ID != tc.teller {
			t.Errorf("%q: teller %+v, want %s", tc.prose, got, tc.teller)
		}
	}
	for _, text := range []string{"“Ready,” he told the pilot.", "“Ready,” he told Ines."} {
		p := Paragraph{Text: text}
		if name := p.saidAs(p.quotes()[0]); name != "" {
			t.Errorf("assigned the listener %q in %q", name, text)
		}
	}
}

func TestProseBreaksFollowTheBook(t *testing.T) {
	t.Parallel()
	o := &outliner{talk: map[int][]Talk{}}
	each := saying(o, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10)
	for i, text := range []string{"Night fell.", strings.Repeat("The rain kept falling. ", 120) + "It stopped.", "Dawn came."} {
		each.paragraphs = append(each.paragraphs, Paragraph{11 + i, text})
	}
	stretches := []stretch{each}
	o.shotsFor(stretches, 0)
	var silent []Paragraph
	for _, shot := range stretches[0].shots {
		if len(shot.talk) == 0 {
			if len(shot.paragraphs) != 1 {
				t.Errorf("merged independent passages into one silent shot")
			}
			silent = append(silent, shot.paragraphs...)
		}
	}
	if !slices.Equal(silent, each.paragraphs[10:]) {
		t.Error("automatic layout shortened or divided the unspoken text")
	}

	// One source paragraph can cross settings. A new layout must
	// preserve it for the next edit and give its point to one shot.
	s := crossing()
	s.Scenes = nil
	text := []string{"Ines dreamed of a lake. Boats drifted past.", "She woke in her cabin.", "She went outside onto the jetty."}
	source := strings.Join(text, " ")
	s.Raw = []rawScene{{Chapter: 1, Place: "jetty", People: []string{"ines"}, Paragraphs: []rawParagraph{
		{Number: 42, Source: source, Points: []string{"point-1"}, Changes: []Cast{{Who: "ines", Outfit: "coat"}}},
	}}}
	m := ferryModel(t)
	m.answers[opening(placeRules)] = []string{`{"places":[
		{"name":"Lake","first":1,"outdoors":true,"people":["ines"],"look":"blue water at dawn"},
		{"name":"Cabin","first":2,"people":["ines"],"look":"wooden walls in pale light"},
		{"name":"the jetty","first":3,"outdoors":true,"people":["ines"],"look":"a jetty in fog"}]}`}
	m.answers[opening(shotRules)] = slices.Repeat([]string{`{"shots":[{"cast":["ines"],"events":[]}]}`}, 3)
	m.answers[opening(stageRules)] = slices.Repeat([]string{stageOf(stageRow("ines"))}, 3)
	testcheck.NoError(t, s.layout(t.Context(), 0, m.ask, func(string) {}))
	if len(s.Scenes) != 3 || len(s.Raw) != 1 || len(s.Raw[0].Paragraphs) != 1 || s.Raw[0].Paragraphs[0].Source != source {
		t.Fatalf("wanted three settings for one intact paragraph, got %d scenes and %+v", len(s.Scenes), s.Raw)
	}
	var points []string
	for i, place := range []string{"lake", "cabin", "jetty"} {
		scene := s.Scenes[i]
		if scene.Place != place || len(scene.Shots) != 1 || scene.Shots[0].Source != text[i] ||
			!slices.Equal(scene.Shots[0].Cast, []Cast{{Who: "ines", Outfit: "coat"}}) {
			t.Fatalf("setting %d: %+v", i, scene)
		}
		points = append(points, scene.Shots[0].Points...)
	}
	if !slices.Equal(points, []string{"point-1"}) {
		t.Errorf("story points after the split: %v", points)
	}
}
