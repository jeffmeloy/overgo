// Package bookstudio makes films of books: a language model writes the script, the script is checked, and MiniMax H3
// draws its shots.
package bookstudio

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"strings"
)

// Script is a film as it is written: who and what is in it, and its shots in the order they are seen.
type Script struct {
	Title      string          `json:"title"`
	Look       Look            `json:"look"`
	Notes      string          `json:"notes,omitzero"` // what the director wants, above every rule of the language model
	Characters []Character     `json:"characters"`
	Voices     []Voice         `json:"voices"`
	Places     []Place         `json:"places"`
	Props      []Prop          `json:"props,omitzero"`
	Points     []StoryPoint    `json:"points,omitzero"`
	Unspoken   []UnspokenQuote `json:"unspoken,omitzero"`
	Chapters   []string        `json:"chapters"` // their titles
	Scenes     []Scene         `json:"scenes"`
}

// Character is someone who is seen.
type Character struct {
	ID          string   `json:"id"`
	Name        string   `json:"name"`
	Description string   `json:"description,omitzero"`
	Look        string   `json:"look"` // from head to foot, for their picture and for every shot they are in
	Animal      bool     `json:"animal,omitzero"`
	Outfits     []Outfit `json:"outfits,omitzero"` // in the order the story has them, for someone who changes clothes
}

// Outfit is what a character wears for a part of the story. Its look takes the place of the character's own.
type Outfit struct {
	Name     string   `json:"name"`
	Garments []string `json:"garments"`
	Look     string   `json:"look"`
}

// Voice is how someone sounds.
type Voice struct {
	ID      string `json:"id"`
	Name    string `json:"name"`
	Of      string `json:"of,omitzero"` // the character who has it, empty for a narrator or a loudspeaker
	Profile string `json:"profile"`
	Tone    string `json:"tone,omitzero"`
	Sample  string `json:"sample"`          // what is said in its recording
	Preset  string `json:"preset,omitzero"` // a voice the speaking model has, which the recording is made with
	Heard   string `json:"heard,omitzero"`  // how it reaches the ear: a key of effects.json
	Tells   bool   `json:"tells,omitzero"`  // whether this voice tells the story
}

// Place is where scenes play: one room, or one stretch of the outdoors.
type Place struct {
	ID       string `json:"id"`
	Name     string `json:"name"`
	Look     string `json:"look"` // empty, with nobody in it
	Outdoors bool   `json:"outdoors,omitzero"`
	// Landmarks are where its fixed things are, for its picture and for every shot there.
	Landmarks []Landmark `json:"landmarks,omitzero"`
}

// Landmark is a fixed thing of a place, and where it is among the others.
type Landmark struct {
	ID    string `json:"id" max:"40"`
	Place string `json:"place" max:"140"`
}

func (l Landmark) says() string { return phrase(": ", strings.ReplaceAll(l.ID, "_", " "), l.Place) }

// Prop is a thing that has to look the same in several shots.
type Prop struct {
	ID   string `json:"id"`
	Name string `json:"name"`
	Look string `json:"look"`
}

// StoryPoint is something of the book that the film has to tell.
type StoryPoint struct {
	ID      string `json:"id"`
	Told    string `json:"told"` // how the audience learns it: a key of tellings
	Summary string `json:"summary"`
}

// Scene is what happens in one place without a jump in time.
type Scene struct {
	ID      string `json:"id"`
	Title   string `json:"title"`
	Chapter int    `json:"chapter"` // counted from 1
	Place   string `json:"place"`
	Shots   []Shot `json:"shots"`
}

// How a shot follows the one before it.
const (
	InTake     = "take" // the same unbroken take
	ByCut      = "cut"
	ByDissolve = "dissolve"
	ByFade     = "fade" // through black
)

// Shot is one clip.
type Shot struct {
	FromClip    *clipStart `json:"from_clip,omitzero"`
	DriveSpeech bool       `json:"drive_speech,omitzero"` // follow the recorded line in a standalone portrait shot
	ID          string     `json:"id"`
	Opens       string     `json:"opens"`
	Seconds     float64    `json:"seconds"` // of new picture, what a continued take repeats not counted; see runs
	Cast        []Cast     `json:"cast"`
	Props       []string   `json:"props,omitzero"`

	Action string `json:"action"`
	Light  string `json:"light"`
	Camera string `json:"camera"`
	Layout string `json:"layout,omitzero"` // the landmarks in view, where the light comes from, what is up and down
	Sound  string `json:"sound,omitzero"`
	Beats  []Beat `json:"beats"`

	Places  []Position `json:"places"`           // where everyone is at the first frame
	Opening Framing    `json:"opening,omitzero"` // of a shot that opens with a cut; a continuation opens as the one before it closes
	Closing Framing    `json:"closing,omitzero"`
	Closes  string     `json:"closes"` // what the last frame shows

	Events   []string `json:"events,omitzero"`   // what the audience sees happen, in order
	Leaves   []string `json:"leaves,omitzero"`   // who of its cast has gone from the place when it ends
	Readable []string `json:"readable,omitzero"` // words the audience has to read, drawn over the finished clip
	Points   []string `json:"points,omitzero"`
	Source   string   `json:"source,omitzero"` // the paragraphs of the book it tells
	Talk     []Talk   `json:"talk,omitzero"`   // the lines that are said in them, which its beats have

	Prompt string `json:"prompt,omitzero"` // written by a person, in place of the one its other fields give
}

// Cast is a character in a shot, and which of their outfits they wear.
type Cast struct {
	Who    string `json:"who"`
	Outfit string `json:"outfit,omitzero"`
}

// has reports whether someone is in the shot.
func (s *Shot) has(who string) bool {
	return slices.ContainsFunc(s.Cast, func(c Cast) bool { return c.Who == who })
}

// Position is where a character is.
type Position struct {
	Who     string `json:"who"`
	Place   string `json:"place"`
	Posture string `json:"posture,omitzero"`
}

// Beat is one thing that happens, and the line that is heard with it.
type Beat struct {
	Who   string `json:"who,omitzero"`
	Does  string `json:"does,omitzero"`
	Feels string `json:"feels,omitzero"`
	Line  string `json:"line,omitzero"`
	Voice string `json:"voice,omitzero"` // whose voice says the line while nobody's lips move; empty when Who says it on screen
	Tone  string `json:"tone,omitzero"`
}

// narrated reports whether a line is heard and nobody on screen says it.
func (b Beat) narrated() bool { return b.Line != "" && b.Voice != "" }

func (b Beat) spoken() bool { return b.Line != "" && b.Voice == "" }

// says are the lines that are spoken on screen in a shot.
func (s *Shot) says() []string {
	var lines []string
	for _, beat := range s.Beats {
		if beat.spoken() {
			lines = append(lines, beat.Line)
		}
	}
	return lines
}

// words counts a shot's words, said on screen and narrated.
func (s *Shot) words() (spoken, narrated int) {
	for _, beat := range s.Beats {
		if n := len(strings.Fields(beat.Line)); beat.narrated() {
			narrated += n
		} else {
			spoken += n
		}
	}
	return spoken, narrated
}

// runs is how many seconds of new picture a shot has: those it was given, or the time its lines take.
func (s *Shot) runs() float64 {
	spoken, narrated := s.words()
	return max(s.Seconds, limitsNow().lineSeconds(spoken, narrated))
}

// Framing is what the camera shows at one end of a shot.
type Framing struct {
	Size    string `json:"size"`    // how much is in view: a key of framingSizes
	Side    string `json:"side"`    // where the camera is: a key of framingSides
	Subject string `json:"subject"` // the character, prop or place the view is built on
}

var (
	framingSizes = map[string]string{
		"wide":   "a wide view that takes in the place around",
		"full":   "a full-body view of",
		"medium": "a medium view, waist up, of",
		"close":  "a close view, head and shoulders, of",
	}
	framingSides = map[string]string{"front": "from the front", "side": "from the side", "behind": "from behind"}
	nearness     = map[string]int{"wide": 1, "full": 2, "medium": 3, "close": 4}
)

func (f Framing) known() bool { return framingSizes[f.Size] != "" && framingSides[f.Side] != "" }

// framing says a framing in words, and nothing when the script does not record one.
func (s *Script) framing(f Framing, in string) string {
	if !f.known() {
		return ""
	}
	// A view of a place is one of the place the scene is in, also after a person has moved the scene.
	if place := s.place(f.Subject); place != nil {
		return fmt.Sprintf("a %s view of %s %s", f.Size, s.name(cmp.Or(in, place.ID)), framingSides[f.Side])
	}
	return fmt.Sprintf("%s %s %s", framingSizes[f.Size], s.name(f.Subject), framingSides[f.Side])
}

// find is the first item that matches, nil without one.
func find[T any](items []T, matches func(*T) bool) *T {
	for i := range items {
		if matches(&items[i]) {
			return &items[i]
		}
	}
	return nil
}

func (s *Script) character(id string) *Character {
	return find(s.Characters, func(c *Character) bool { return c.ID == id })
}

func (s *Script) voice(id string) *Voice {
	return find(s.Voices, func(v *Voice) bool { return v.ID == id })
}

// voiceOf is the voice a character speaks with.
func (s *Script) voiceOf(who string) *Voice {
	return find(s.Voices, func(v *Voice) bool { return v.Of == who })
}

func (s *Script) place(id string) *Place {
	return find(s.Places, func(p *Place) bool { return p.ID == id })
}

// unlit is the name of a place without its light: "The Jetty by Day" is where "The Jetty" is. A name that is its light or
// its weather and nothing else stays whole: "The Storm" is not where "The Fog" is.
func (p *Place) unlit() string {
	if name := slug(inALight.ReplaceAllString(p.Name, "")); name != "" && name != "the" {
		return name
	}
	return slug(p.Name)
}

func (s *Script) prop(id string) *Prop {
	return find(s.Props, func(p *Prop) bool { return p.ID == id })
}

// name is what the thing or person with an ID is called, or the ID itself for something the script does not describe.
func (s *Script) name(id string) string {
	if c := s.character(id); c != nil {
		return c.Name
	}
	if p := s.place(id); p != nil {
		return p.Name
	}
	if p := s.prop(id); p != nil {
		return p.Name
	}
	if v := s.voice(id); v != nil {
		return v.Name
	}
	return id
}

// Shot finds a shot by its ID: the scene it is in and its number there, counted from 0.
func (s *Script) Shot(id string) (*Scene, int, error) {
	for i := range s.Scenes {
		for n := range s.Scenes[i].Shots {
			if s.Scenes[i].Shots[n].ID == id {
				return &s.Scenes[i], n, nil
			}
		}
	}
	return nil, 0, fmt.Errorf("the script has no shot %q", id)
}

// named checks the script's IDs: each is a plain word, since files are named after them, and nothing else has it.
func (s *Script) named() error {
	taken := map[string]bool{}
	take := func(kind, id string) error {
		if id == "" || id != slug(id) {
			return fmt.Errorf("%q cannot be the ID of a %s: use small letters, digits and hyphens", id, kind)
		}
		if taken[kind+id] {
			return fmt.Errorf("the script has two of the ID %q", id)
		}
		taken[kind+id] = true
		return nil
	}
	// A picture is found by the ID alone of what it shows.
	const shown = "character, place or prop"
	var wrong []error
	for _, c := range s.Characters {
		wrong = append(wrong, take(shown, c.ID))
	}
	for _, p := range s.Places {
		wrong = append(wrong, take(shown, p.ID))
	}
	for _, p := range s.Props {
		wrong = append(wrong, take(shown, p.ID))
	}
	for _, v := range s.Voices {
		wrong = append(wrong, take("voice", v.ID))
	}
	for _, scene := range s.Scenes {
		wrong = append(wrong, take("scene", scene.ID))
		for _, shot := range scene.Shots {
			wrong = append(wrong, take("shot", shot.ID))
		}
	}
	return errors.Join(wrong...)
}

// continues reports whether shot n of a scene is one take with the shot before it.
func (sc *Scene) continues(n int) bool {
	return n > 0 && n < len(sc.Shots) && sc.Shots[n].Opens == InTake
}

// opening is what the camera shows at the first frame of shot n.
func (sc *Scene) opening(n int) Framing {
	if sc.continues(n) {
		return sc.Shots[n-1].Closing
	}
	return sc.Shots[n].Opening
}

// in is what a character looks like in one of their outfits.
func (c *Character) in(outfit string) (string, error) {
	if outfit == "" {
		return c.Look, nil
	}
	worn := c.outfit(outfit)
	if worn == nil {
		return "", fmt.Errorf("%s has no outfit %q", c.Name, outfit)
	}
	return worn.Look, nil
}

func (c *Character) outfit(name string) *Outfit {
	return find(c.Outfits, func(o *Outfit) bool { return o.Name == name })
}

// garments are what a character wears in an outfit, none for one they do not have.
func (c *Character) garments(outfit string) []string {
	if worn := c.outfit(outfit); worn != nil {
		return worn.Garments
	}
	return nil
}

// tellings are the ways the audience learns a story point, and whether it has to be heard.
var tellings = map[string]bool{
	"spoken":    true,  // said aloud by someone on screen
	"thought":   true,  // what someone thinks, while their lips are closed
	"narrated":  true,  // what the one who tells the story says about it
	"announced": true,  // what a loudspeaker, a machine or a printed notice says
	"seen":      false, // nobody says it
}
