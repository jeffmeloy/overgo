package director

import (
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// ferry is two people and a lantern on a landing: a shot that opens its take, with a line from each of them.
func ferry() Shot {
	return Shot{
		Action: "Ines sets the lantern down while the ferryman coils a rope.", Style: "hand-painted animation",
		Light: "Pale morning fog light", Camera: "Medium view, still camera.", Layout: "post: at the end of the jetty.",
		Sound: "Water against wood.",
		References: []Reference{
			{Role: Character, Name: "Ines", Look: "a woman in a green coat.", Voice: 1},
			{Role: Character, Name: "the ferryman", Voice: 2},
			{Role: Environment, Name: "the landing"},
			{Role: Object, Name: "The brass lantern"},
		},
		Positions: []Position{{Subject: 1, Place: "beside the post", Posture: "kneeling."}},
		Beats: []Beat{
			{Subject: 2, Action: "coils a rope.", Line: "No crossing today", Tone: "tired"},
			{Subject: 1, Action: "sets the lantern down", Emotion: "worry", Line: "Wait... what happened?!?"},
			{Subject: 2, Action: "looks at the water", Emotion: "blank"},
		},
	}
}

// Books of before 1800 have a long s, which a pattern takes for an s in any letter case. Where a word begins right before
// it only because a letter stands there, the pattern was run again on the word alone, found nothing, and the server ended.
func TestALongSIsReadLikeAnyLetter(t *testing.T) {
	t.Parallel()
	const light = " with abstract glowing bars and no legible text or letters"
	for given, want := range map[string]string{
		"a\u017foft tooltip":        "a\u017foft light frame" + light,
		"Two floating windows open": "Two floating light frames" + light + " open",
		"A translucent message box": "A translucent light frame" + light,
	} {
		if got := withoutUnreadableText(given); got != want {
			t.Errorf("%q becomes %q, want %q", given, got, want)
		}
	}
}

func TestComposeWritesTheShotInH3sSixSections(t *testing.T) {
	t.Parallel()
	const want = `subject_definitions:
<Subject 1> is Ines from <Picture 1>, a woman in a green coat.
<Subject 2> is the ferryman from <Picture 2>.
<Subject 3> is the landing from <Picture 3>.
<Subject 4> is The brass lantern from <Picture 4>.
<Audio 1> is the voice-timbre reference for <Subject 1> (S2), containing a spoken English vocal layer.
<Audio 2> is the voice-timbre reference for <Subject 2> (S1), containing a spoken English vocal layer.

summary:
[reference generation + audio reference] Ines sets the lantern down while the ferryman coils a rope.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - Ines identity and visual details from <Picture 1> are retained.
<Audio 1>: reference - its vocal timbre guides the dialogue delivery of <Subject 1> without copying the original signal.
<Subject 2> (appears in [Shot 1]): fully_preserved - the ferryman identity and visual details from <Picture 2> are retained.
<Audio 2>: reference - its vocal timbre guides the dialogue delivery of <Subject 2> without copying the original signal.
<Subject 3> (appears in [Shot 1]): partially_preserved - the landing identity and visual details from <Picture 3> are retained.
<Subject 4> (appears in [Shot 1]): fully_preserved - The brass lantern identity and visual details from <Picture 4> are retained.
Lighting continuity: Pale morning fog light

detailed_description:
The target video uses a hand-painted animation with crisp visual clarity. Pale morning fog light.
[Shot 1] Medium view, still camera inside <Subject 3>. post: at the end of the jetty. <Subject 1> is beside the post, kneeling. The single brass lantern appearing in this shot is <Subject 4>. <Subject 2> coils a rope. <Subject 2> (S1) speaks expressively in the voice timbre referenced from <Audio 2> with dynamic emotional delivery (tired): <d>[English] No crossing today.</d> <Subject 2> closes their lips. <Subject 1> sets the lantern down, showing vivid worry across their face and eyes. <Subject 1> (S2) speaks expressively in the voice timbre referenced from <Audio 1>: <d>[English] Wait, what happened?</d> <Subject 1> closes their lips. <Subject 2> looks at the water with a blank expression. After speaking, lips remain closed in quiet ambient silence.

overall_soundscape:
Water against wood.

non_diegetic_music:
N/A`
	if got := testcheck.Must(Compose(ferry()))(t); got != want {
		t.Fatalf("got:\n%s\nwant:\n%s", got, want)
	}
}

func TestAContinuationOpensAsTheShotBeforeItCloses(t *testing.T) {
	t.Parallel()
	shot := ferry()
	shot.Beats, shot.References[0].Voice, shot.References[1].Voice = nil, 0, 0
	shot.Continues = &Continuation{From: "Ines at the post.", Framing: "a medium view of Ines", Held: 0.917}
	shot.Closing, shot.ClosingIn, shot.Leads = "The boat is gone.", "a wide view", true
	got := testcheck.Must(Compose(shot))(t)
	for _, want := range []string{
		"[video continuation + reference generation] Ines sets",
		"<Subject 2> is clearly visible in frame. The target video",
		"[Shot 1] During the opening 0.917s, seamlessly hold",
		"Continuing seamlessly from Ines at the post with matching lighting and wardrobe, the camera opens in the exact framing the preceding clip closed on, a medium view of Ines,",
		"No one speaks. All characters keep their mouths closed in quiet ambient atmosphere. By the closing frame, The boat is gone, in a wide view. Hold the final 1.5 seconds",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("%q is missing from:\n%s", want, got)
		}
	}
	shot.Continues.Framing = ""
	if got := testcheck.Must(Compose(shot))(t); !strings.Contains(got, "matching lighting, wardrobe, and camera momentum.") {
		t.Errorf("no opening without a recorded framing:\n%s", got)
	}
	shot.Continues, shot.Light = nil, ""
	if got = testcheck.Must(Compose(shot))(t); !strings.Contains(got, "animation with crisp visual clarity.\n") {
		t.Errorf("a shot without a light of its own:\n%s", got)
	}
}

func TestComposeRefusesAShotItsPicturesDoNotCover(t *testing.T) {
	t.Parallel()
	for want, change := range map[string]func(*Shot){
		"beat 1 is about picture 9 of 4":                 func(s *Shot) { s.Beats[0].Subject = 9 },
		"no picture shows the harbour master, who says":  func(s *Shot) { s.Beats[0] = Beat{Name: "the harbour master", Line: "Closed."} },
		"the recording of Ines is sent with a shot in w": func(s *Shot) { s.Beats[1].Line = "..." },
	} {
		shot := ferry()
		change(&shot)
		if _, err := Compose(shot); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("got %v, want %q", err, want)
		}
	}
}

func TestLetteringMadeOfLightIsDrawnAsPlainLight(t *testing.T) {
	t.Parallel()
	const frame = " light frame with abstract glowing bars and no legible text or letters"
	for text, want := range map[string]string{
		"A floating red countdown timer ticks.":       "A floating red" + frame + " ticks.",
		"Two hovering menus open.":                    "Two hovering light frames with abstract glowing bars and no legible text or letters open.",
		"A small bright HUD.":                         "A small bright" + frame + ".",
		"A translucent window. A neon sign.":          "A translucent window. A neon sign.",
		"Red holographic warning window reflections.": "Red holographic reflections.",
		"Lamplight and a cyan holographic text glow.": "Lamplight and a cyan holographic glow.",
		"<d>[English] A floating menu!</d> He turns.": "<d>[English] A floating menu!</d> He turns.",
	} {
		if got := withoutUnreadableText(text); got != want {
			t.Errorf("%q became %q, want %q", text, got, want)
		}
	}
}

func TestReviewFindsWhatH3DrawsBadly(t *testing.T) {
	t.Parallel()
	found := Review("A stunning, 8k jetty with film grain. A cat scratches the post, over film scratches. No boats at the quay. No one speaks. His coat is not detailed. The the rope. <d>[English] No, never! Stunning!</d>")
	var got []string
	for _, finding := range found {
		got = append(got, finding.Code+" "+finding.Detail)
	}
	want := []string{`picture_filler "stunning"`, `picture_filler "8k"`, `film_effect "film grain"`, `film_effect "film scratches"`, `negative_wording "no boats at the"`, `negative_wording "not detailed"`, `repeated_word "the the"`}
	if strings.Join(got, "\n") != strings.Join(want, "\n") {
		t.Errorf("got %q, want %q", got, want)
	}
}

func TestWordingWithOneCureIsMended(t *testing.T) {
	t.Parallel()
	for text, want := range map[string]string{
		"Flickering firelight from a flickering hearth.":        "Steady firelight from a steady hearth.",
		"A steady glow from the hearth, without flicker.":       "A steady glow from the hearth.",
		"Crackling fire, a lamp that flickers":                  "Humming fire, a lamp that glows",
		"The lamp is the only source, with no external light":   "The lamp is the only source",
		"No boats at the quay. A shut hatch; there is no rope.": "A shut hatch.",
		"A bare jetty, no boats, and no people.":                "A bare jetty.",
		"Grey water and no sails. Ines waits.":                  "Grey water. Ines waits.",
		"From the left. No stairs or slopes on the jetty.":      "From the left.",
		// What is not only an absence, and what keeps a shot silent, stays as it is written.
		"A jetty with no boats, nets or ropes.":               "A jetty with no boats, nets or ropes.",
		"She waits without moving until the ferry has landed": "She waits without moving until the ferry has landed",
		"Wind over the water. No one speaks.":                 "Wind over the water. No one speaks.",
		"No light but the lamp.":                              "No light but the lamp.",
		"No Entry sign glows red.":                            "No Entry sign glows red.",
		"None.":                                               "",
	} {
		if got := SteadyLight(text); got != want {
			t.Errorf("the light %q became %q, want %q", text, got, want)
		}
	}
	// A look and an action keep their facts, and a movement stays one.
	for text, want := range map[string]string{
		"A thin man by a flickering lamp, with no hair.":            "A thin man by a steady lamp, with no hair.",
		"She steps out without her coat.":                           "She steps out without her coat.",
		"A flicker of doubt, and a smile flickers across her face.": "A trace of doubt, and a smile flickers across her face.",
	} {
		if got := Steady(text); got != want {
			t.Errorf("%q became %q, want %q", text, got, want)
		}
	}
}

func TestAWrittenPromptNamesOnlyWhatIsSent(t *testing.T) {
	t.Parallel()
	const prompt = "<Subject 2> from <Picture 2> (S1) says in the voice of <Audio 1>: <d>[English] Wait.</d>"
	testcheck.NoError(t, Check(prompt, 2, 1))
	if Check(prompt, 1, 1) == nil || Check(prompt, 2, 0) == nil || Check("<Picture 0>", 1, 0) == nil {
		t.Error("a prompt that names a picture or a voice the shot does not send passed")
	}
}
