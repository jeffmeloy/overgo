// Package director writes the text MiniMax H3 draws a shot from, and finds the wording H3 is known to draw badly.
package director

import (
	"fmt"
	"strings"
)

// Role says what a reference picture shows.
type Role string

const (
	Character   Role = "character"
	Environment Role = "environment"
	Object      Role = "object"
)

// Reference is one picture sent with the shot. H3 numbers them in the order they are sent: the first is <Picture 1> and
// shows <Subject 1>.
type Reference struct {
	Role  Role
	Name  string
	Look  string // optional detail for a prop used in this shot
	Voice int    // the number of the recording of its voice, zero without one
}

// Position is where a subject is when the shot opens.
type Position struct {
	Subject        int
	Place, Posture string
}

// Beat is one thing the audience sees happen, and what is said with it.
type Beat struct {
	Subject int    // the number of its picture, zero without one
	Name    string // who it is, when no picture shows them
	Action  string
	Emotion string
	Line    string
	Tone    string // how the line is said
}

// Continuation is how a shot carries on the take of the shot before it.
type Continuation struct {
	From    string  // what the shot before it closed on
	Framing string  // what its camera showed then, empty when the script does not record it
	Held    float64 // seconds of that shot the renderer pins at the start of this one
}

// Shot is everything the text of one shot says.
type Shot struct {
	Action     string
	Style      string
	Light      string
	Camera     string
	Outdoors   bool
	Layout     string // the landmarks in view, the light, and what is up and down
	Sound      string
	References []Reference
	Positions  []Position
	Beats      []Beat
	Continues  *Continuation
	Closing    string // what the last frame shows
	ClosingIn  string // the framing of the last frame
	Leads      bool   // the next shot continues this take
}

// Compose writes a shot in the six sections H3 was trained on. A speaker is numbered in the order the lines are heard, not
// by picture.
func Compose(shot Shot) (string, error) {
	speakers := map[int]int{}
	for i, beat := range shot.Beats {
		if beat.Subject < 0 || beat.Subject > len(shot.References) {
			return "", fmt.Errorf("beat %d is about picture %d of %d", i+1, beat.Subject, len(shot.References))
		}
		if sentence(beat.Line) == "" || speakers[beat.Subject] > 0 {
			continue
		}
		if beat.Subject == 0 {
			return "", fmt.Errorf("beat %d: no picture shows %s, who says %q", i+1, beat.Name, beat.Line)
		}
		speakers[beat.Subject] = len(speakers) + 1
	}
	var definitions, voices, kept []string
	task := "reference generation"
	if shot.Continues != nil {
		task = "video continuation + " + task
	}
	for i, ref := range shot.References {
		n := i + 1
		look := ""
		// The cards carry identity and appearance. Repeating their drawing
		// instructions here can put a daylight location in a night shot.
		if ref.Role == Object && ref.Look != "" {
			look = ", " + strings.TrimSuffix(ref.Look, ".")
		}
		definitions = append(definitions, fmt.Sprintf("<Subject %d> is %s from <Picture %d>%s.", n, ref.Name, n, look))
		keep := "fully_preserved"
		if ref.Role == Environment {
			keep = "partially_preserved"
		}
		kept = append(kept, fmt.Sprintf("<Subject %d> (appears in [Shot 1]): %s - %s identity and visual details from <Picture %d> are retained.", n, keep, ref.Name, n))
		if ref.Voice == 0 {
			continue
		}
		if speakers[n] == 0 {
			return "", fmt.Errorf("the recording of %s is sent with a shot in which they say nothing", ref.Name)
		}
		if len(voices) == 0 {
			task += " + audio reference"
		}
		voices = append(voices, fmt.Sprintf("<Audio %d> is the voice-timbre reference for <Subject %d> (S%d), containing a spoken English vocal layer.", ref.Voice, n, speakers[n]))
		kept = append(kept, fmt.Sprintf("<Audio %d>: reference - its vocal timbre guides the dialogue delivery of <Subject %d> without copying the original signal.", ref.Voice, n))
	}
	if shot.Light != "" {
		kept = append(kept, "Lighting continuity: "+shot.Light)
	}
	var out strings.Builder
	for i, section := range []struct{ name, text string }{
		{"subject_definitions", strings.Join(append(definitions, voices...), "\n")},
		{"summary", "[" + task + "] " + shot.Action},
		{"retention_analysis", strings.Join(kept, "\n")},
		{"detailed_description", withoutUnreadableText(shot.describe(speakers))},
		{"overall_soundscape", shot.Sound},
		// Music is mixed under the finished cut: what H3 invents for one clip stops at its end.
		{"non_diegetic_music", "N/A"},
	} {
		if i > 0 {
			out.WriteString("\n\n")
		}
		out.WriteString(section.name + ":\n" + strings.TrimSpace(section.text))
	}
	return out.String(), nil
}

// describe tells the shot in the order it is seen: the look, the opening, where everyone is, what happens, the last
// frame.
func (shot Shot) describe(speakers map[int]int) string {
	parts := []string{"[Shot 1]"}
	say := func(format string, args ...any) { parts = append(parts, fmt.Sprintf(format, args...)) }
	if from := shot.Continues; from != nil {
		say("During the opening %.3fs, seamlessly hold the established pose, motion, framing, lighting, and ambience from the preceding clip before new action or speech begins at 00:01.050.", from.Held)
		if start := strings.TrimSuffix(from.From, "."); from.Framing == "" {
			say("Continuing seamlessly from %s with matching lighting, wardrobe, and camera momentum.", start)
		} else {
			// Without the framing the shot's own camera note can ask for another view, and the picture jumps to it as
			// soon as the pinned frames end.
			say("Continuing seamlessly from %s with matching lighting and wardrobe, the camera opens in the exact framing the preceding clip closed on, %s, and moves smoothly from there in one unbroken take.", start, from.Framing)
		}
	}
	camera := strings.TrimSuffix(shot.Camera, ".")
	if place := shot.subject(Environment); place > 0 {
		where := "inside"
		if shot.Outdoors {
			where = "outdoors at"
		}
		camera = strings.TrimSpace(fmt.Sprintf("%s %s <Subject %d>", camera, where, place))
	}
	if camera != "" {
		say("%s.", camera)
	}
	if shot.Continues == nil && shot.Layout != "" {
		say("%s", shot.Layout)
	}
	var places []string
	for _, at := range shot.Positions {
		if at.Subject <= 0 || at.Subject > len(shot.References) {
			continue
		}
		placeText := strings.TrimSuffix(strings.TrimSpace(at.Place), ".")
		postureText := strings.TrimSuffix(strings.TrimSpace(at.Posture), ".")
		place := fmt.Sprintf("<Subject %d> is %s", at.Subject, placeText)
		if postureText != "" && !strings.EqualFold(placeText, postureText) && !strings.Contains(strings.ToLower(placeText), strings.ToLower(postureText)) {
			place += ", " + postureText
		}
		places = append(places, place)
	}
	if len(places) > 0 {
		say("%s.", strings.Join(places, "; "))
	}
	for i, ref := range shot.References {
		if ref.Role == Object {
			// A prop that is said to rest in view is drawn twice when someone also holds it.
			say("The single %s appearing in this shot is <Subject %d>.", withoutThe(ref.Name), i+1)
		}
	}
	spokenWords := 0
	for _, beat := range shot.Beats {
		parts = append(parts, shot.tell(beat, speakers))
		if line := sentence(beat.Line); line != "" {
			spokenWords += len(strings.Fields(line))
		}
	}
	if len(speakers) == 0 {
		say("No one speaks. All characters keep their mouths closed in quiet ambient atmosphere.")
	} else if spokenWords <= 8 {
		// Short spoken lines leave trailing silence where H3 can invent speech unless explicitly quiet-tailed.
		say("After speaking, lips remain closed in quiet ambient silence.")
	}
	if last := strings.TrimSuffix(shot.Closing, "."); last != "" {
		if shot.ClosingIn != "" {
			last += ", in " + shot.ClosingIn
		}
		say("By the closing frame, %s.", last)
	}
	if shot.Leads {
		// The next shot's sound starts from this one's last frames: a word cut there is heard again.
		say("Hold the final 1.5 seconds in natural motion and quiet ambient room tone with closed lips and ongoing diegetic ambience ready for seamless continuation.")
	}
	told := strings.Join(parts, " ")
	var seen strings.Builder
	for i := range shot.References {
		if tag := fmt.Sprintf("<Subject %d>", i+1); !strings.Contains(told, tag) {
			seen.WriteString(tag + " is clearly visible in frame. ")
		}
	}
	return seen.String() + shot.look() + "\n" + told
}

// tell says a beat: what is seen first, then the line. H3 reads an action written after the speaker's number out as
// speech.
func (shot Shot) tell(beat Beat, speakers map[int]int) string {
	who := beat.Name
	if beat.Subject > 0 {
		who = fmt.Sprintf("<Subject %d>", beat.Subject)
	}
	action, emotion := strings.TrimSuffix(beat.Action, "."), strings.TrimSuffix(beat.Emotion, ".")
	seen := who
	if action != "" {
		seen += " " + action
	}
	line := sentence(beat.Line)
	if line == "" {
		if emotion != "" {
			seen += " with " + withArticle(emotion) + " expression"
		}
		return seen + "."
	}
	if emotion != "" {
		seen += ", showing vivid " + emotion + " across their face and eyes"
	}
	told := ""
	if seen != who {
		told = seen + ". "
	}
	tone := ""
	if beat.Tone != "" {
		tone = " with dynamic emotional delivery (" + strings.TrimSuffix(beat.Tone, ".") + ")"
	}
	voice := ""
	if recording := shot.References[beat.Subject-1].Voice; recording > 0 {
		voice = fmt.Sprintf(" in the voice timbre referenced from <Audio %d>", recording)
	}
	return fmt.Sprintf("%s%s (S%d) speaks expressively%s%s: <d>[English] %s</d> %s closes their lips.", told, who, speakers[beat.Subject], voice, tone, line, who)
}

// withArticle is a phrase with "a" or "an" before it, unless it has one.
func withArticle(phrase string) string {
	low := strings.ToLower(phrase)
	switch {
	case strings.HasPrefix(low, "a ") || strings.HasPrefix(low, "an "):
		return phrase
	case low != "" && strings.Contains("aeiou", low[:1]):
		return "an " + phrase
	}
	return "a " + phrase
}

// look is the sentence that opens the description. Light written as a sentence of its own stays one.
func (shot Shot) look() string {
	style := withArticle(strings.TrimSpace(shot.Style))
	light := strings.TrimSuffix(shot.Light, ".")
	switch {
	case light == "":
		return "The target video uses " + style + " with crisp visual clarity."
	case light[0] >= 'A' && light[0] <= 'Z':
		return "The target video uses " + style + " with crisp visual clarity. " + light + "."
	}
	return "The target video uses " + style + " with " + light + " and crisp visual clarity."
}

// subject is the number of the first reference with a role, zero without one.
func (shot Shot) subject(role Role) int {
	for i, ref := range shot.References {
		if ref.Role == role {
			return i + 1
		}
	}
	return 0
}
