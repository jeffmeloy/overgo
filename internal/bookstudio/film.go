package bookstudio

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/overgodb"
	"overgo/internal/strictjson"
)

// Film is a script, what was made for it, and what a person chose.
type Film struct {
	CastPacks  []CastSource          `json:"cast_packs,omitzero"`
	StoryLocks map[string]storyLocks `json:"story_locks,omitzero"`
	Sequences  map[string][]Segment  `json:"sequences,omitzero"`

	Chain      *clipChain        `json:"chain,omitzero"`
	Pending    *OutputRequest    `json:"pending,omitzero"`
	ID         string            `json:"id"`
	Revision   int               `json:"revision"` // counts its changes
	Production Production        `json:"production,omitzero"`
	Soundtrack *Soundtrack       `json:"soundtrack,omitzero"`
	Book       artifact.ID       `json:"book,omitzero"`  // the text it was written from
	Shots      int               `json:"shots,omitzero"` // about how many shots a person wants of the book, zero for as many as it needs
	Script     Script            `json:"script"`         // before it is planned only its title, its look and its notes
	Models     Models            `json:"models"`
	Retakes    int               `json:"retakes,omitzero"` // how many more times a shot is drawn while something is found in all its takes
	Titles     bool              `json:"titles,omitzero"`  // whether the film and its chapters open with their titles
	Made       map[string]Made   `json:"made,omitzero"`    // pictures and recordings, by key
	Takes      map[string][]Take `json:"takes,omitzero"`   // by shot
	Keep       map[string]string `json:"keep,omitzero"`    // the take a person chose for a shot, by its clip
	Again      map[string]int64  `json:"again,omitzero"`   // how many times something was asked for again, by key
	Cut        *Cut              `json:"cut,omitzero"`     // the film as it was last put together
	Before     artifact.ID       `json:"before,omitzero"`  // when a person's change made this record, the one it changed
	Changed    artifact.ID       `json:"changed,omitzero"` // otherwise the record that a person's last change made
	After      artifact.ID       `json:"after,omitzero"`   // the record just before undo, including any remaining redo history
	limit      *CastSource       // strongest restriction on this revision's files and settings
	asks       map[string]ask    // while the film is listed: how each shot is drawn, by shot (listing)
}

// Production keeps the reader's inputs separate from a movie's screenplay, cast and approved takes.
// Switching back to a mode restores its sources and recipe choices.
type Production struct {
	Music       []MusicTrack        `json:"music,omitzero"`
	Locks       TrackLocks          `json:"locks,omitzero"`
	Rehearsals  []Rehearsal         `json:"rehearsals,omitzero"`
	Cuts        []PictureCut        `json:"cuts,omitzero"`
	Selections  []TrackedSelection  `json:"selections,omitzero"`
	Alternates  []Alternate         `json:"alternates,omitzero"`
	Mode        string              `json:"mode" one:"modes"`
	Reading     string              `json:"reading,omitzero" says:"Words to read verbatim, separate from the movie script."`
	Split       string              `json:"split,omitzero" says:"Group reading lines by paragraph, chapter or speaker."`
	Directions  []LineDirection     `json:"directions,omitzero"`
	Recording   artifact.ID         `json:"recording,omitzero" says:"Stored recording to follow."`
	Sources     []AudioSource       `json:"sources,omitzero" says:"Ordered source files, starting with recording."`
	GuideOffset int                 `json:"guide_offset,omitzero" says:"Signed delay of the speech stem in project samples. Positive delays the mouth."`
	Stem        []AudioSource       `json:"stem,omitzero" says:"Optional speech-only files aligned to the mix, used only to drive the picture."`
	Guides      []SpeakerGuide      `json:"guides,omitzero" says:"Full-length isolated recordings by presenter, aligned to the original mix."`
	Ranges      []AudioRange        `json:"ranges,omitzero" says:"Speaker and transcript by absolute sample range."`
	Sections    []AudioSection      `json:"sections,omitzero" says:"Named intervals of the original mix with optional beat markers."`
	Still       artifact.ID         `json:"still,omitzero" says:"Stored image for editing."`
	Footage     artifact.ID         `json:"footage,omitzero" says:"Stored source footage."`
	Speech      string              `json:"speech,omitzero" says:"Speech recipe for reading a script."`
	Avatar      string              `json:"avatar,omitzero" says:"Video recipe accepting a portrait and driving audio."`
	Presenters  []Presenter         `json:"presenters,omitzero"`
	Presenter   string              `json:"presenter,omitzero" says:"Default presenter ID."`
	Overrides   []PresenterOverride `json:"overrides,omitzero"`
	Preview     PreviewSelection    `json:"preview,omitzero"`
}

const (
	movie       = "movie"
	readScript  = "avatar-script"
	followAudio = "avatar-audio"
)

var modes = []string{movie, readScript, followAudio}

func (st *Studio) checkProduction(ctx context.Context, f *Film, before Production) error {
	if err := before.checkLocks(f.Production); err != nil {
		return err
	}
	p := f.Production
	switch p.Mode {
	case movie:
	case readScript:
		if strings.TrimSpace(p.Reading) == "" {
			return errors.New("enter a script for the avatar to read")
		}
	case followAudio:
		if !p.Recording.Valid() {
			return errors.New("choose a recording for the avatar to follow")
		}
	default:
		return fmt.Errorf("unknown production mode %q", p.Mode)
	}
	if err := st.checkRecording(ctx, f, before); err != nil {
		return err
	}
	if err := st.checkMusic(ctx, f, before); err != nil {
		return err
	}
	if p.Still.Valid() && p.Still != before.Still {
		if _, _, err := st.selectionShape(ctx, p.Still, true); err != nil {
			return fmt.Errorf("project image: %w", err)
		}
	}
	if p.Footage.Valid() && p.Footage != before.Footage {
		if _, _, err := st.selectionShape(ctx, p.Footage, false); err != nil {
			return fmt.Errorf("footage: %w", err)
		}
	}
	if err := st.checkRehearsals(ctx, f, before.Rehearsals); err != nil {
		return err
	}
	if err := st.checkCuts(ctx, f.Production.Cuts, before.Cuts); err != nil {
		return err
	}
	if err := st.checkAlternates(ctx, f, before); err != nil {
		return err
	}
	if err := st.checkSelections(ctx, f.Production.Selections, before.Selections); err != nil {
		return err
	}
	if err := p.checkReading(); err != nil {
		return err
	}
	return st.checkPresenters(ctx, p, before)
}

// ask is the digest of how a shot is drawn, or what it waits for.
type ask struct {
	visual RenderWork
	digest string
	waits  error
}

// listing has how each shot is drawn worked out once until the function it gives is called, in which time nobody changes
// the film: how a shot is drawn holds the take before it, so without it every shot of a take works out all before it.
func (f *Film) listing() (done func()) {
	if f.asks != nil {
		return func() {}
	}
	f.asks = map[string]ask{}
	return func() { f.asks = nil }
}

// Models name what a film is made with, as the server lists them. A check whose model is not named is not made.
type Models struct {
	Write    string `json:"write"`             // writes the script
	Draw     string `json:"draw"`              // draws pictures
	Redraw   string `json:"redraw,omitzero"`   // draws someone again from their first picture, in other clothes; without it every outfit is drawn from words alone
	Speak    string `json:"speak"`             // records voices and narration
	Directed bool   `json:"directed,omitzero"` // whether that model reads in square brackets how to speak, as Drama 3 does
	Film     string `json:"film,omitzero"`     // draws shots
	Look     string `json:"look,omitzero"`     // looks at finished takes
	Listen   string `json:"listen,omitzero"`   // writes down what is said in them
}

// Made is a picture or a recording.
type Made struct {
	File    artifact.ID `json:"file"`
	Asked   string      `json:"asked,omitzero"`   // the digest of what it was made from; empty for a person's own file, which stays
	Seconds float64     `json:"seconds,omitzero"` // of a recording
}

// given reports whether a person gave the file, which nothing takes the place of.
func (m Made) given() bool { return m.File.Valid() && m.Asked == "" }

// Take is one drawing of a shot.
type Take struct {
	Inputs  *shotRequest `json:"inputs,omitzero"` // as sent, including prepared voice references and the selected recipe
	Parent  artifact.ID  `json:"parent,omitzero"` // the take whose inputs a person branched from
	Clip    artifact.ID  `json:"clip"`
	Asked   string       `json:"asked"` // the digest of what it was drawn from, without its seed
	Seed    int64        `json:"seed"`
	Prompt  string       `json:"prompt"`
	Says    []string     `json:"says,omitzero"`    // the lines that are spoken in it
	Frames  int          `json:"frames"`           // at the film's rate
	From    int          `json:"from,omitzero"`    // the first frame that is shown
	To      int          `json:"to,omitzero"`      // the frame after the last that is shown, zero for the whole clip
	Tail    artifact.ID  `json:"tail,omitzero"`    // its end, which a shot that goes on from it is drawn from
	Drift   [][]float64  `json:"drift,omitzero"`   // the colours that the shots after it in its take are held to
	Checked []string     `json:"checked,omitzero"` // the checks that were made of it: keys of checks
	Found   []Finding    `json:"found,omitzero"`
}

// shown is the part of a take that is in the film, in frames.
func (t *Take) shown() (from, frames int) {
	to := t.To
	if to == 0 {
		to = t.Frames
	}
	return t.From, to - t.From
}

// within reports whether a take is shown only where its clip has frames.
func (t *Take) within() bool {
	from, frames := t.shown()
	return from >= 0 && frames > 0 && from+frames <= t.Frames
}

// cutWithin refuses a take that is shown from or to a frame its clip does not have. The timeline counts what a take shows:
// of a take of 73 frames shown to frame 200 it counted 200, and its chapter was put together with 74 frames of picture and
// 260 of sound.
func (f *Film) cutWithin() error {
	for _, shot := range slices.Sorted(maps.Keys(f.Takes)) {
		for _, take := range f.Takes[shot] {
			if take.Inputs != nil && take.From < take.Inputs.Overlap && take.Inputs.Overlap > 0 {
				return fmt.Errorf("%s: the first %d frames repeat the previous take, start at frame %d or later", shot, take.Inputs.Overlap, take.Inputs.Overlap)
			}
			if from, frames := take.shown(); !take.within() {
				return fmt.Errorf("%s: a take of %d frames cannot be shown from frame %d to frame %d", shot, take.Frames, from, from+frames)
			}
		}
	}
	return nil
}

// digest identifies what something was made from.
func digest(parts ...any) (string, error) {
	data, err := json.Marshal(parts)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}

// seed is the noise something is made from: another one for everything in a film, and another one each time something
// is asked for again.
func (f *Film) seed(key string) int64 { return int64(crc32.ChecksumIEEE([]byte(key))) + f.Again[key] }

// kept is the take a person chose for a shot, nil without one.
func (f *Film) kept(shot string) *Take {
	return find(f.Takes[shot], func(t *Take) bool { return f.Keep[shot] == t.Clip.String() })
}

// fitting are a shot's takes that were drawn from the shot as it is now. One whose seed is still to come was asked for by a
// change that was taken back.
func (f *Film) fitting(shot, asked string) []*Take {
	var takes []*Take
	for i := range f.Takes[shot] {
		if each := &f.Takes[shot][i]; asked != "" && each.Asked == asked && each.Seed <= f.seed(shot) {
			takes = append(takes, each)
		}
	}
	return takes
}

// take is the one of a shot's takes that the film shows: the one a person chose, or of those that fit the newest in which
// the least was found. A take that was not checked says nothing, so a checked one goes before it. Nil without one.
func (f *Film) take(shot *Shot, asked string) *Take {
	best := f.kept(shot.ID)
	if best != nil {
		return best
	}
	unknown := func(t *Take) int { return len(f.checking(shot, t)) }
	for _, each := range f.fitting(shot.ID, asked) {
		if best == nil || cmp.Or(unknown(each)-unknown(best), each.faults()-best.faults()) <= 0 {
			best = each
		}
	}
	return best
}

// older is why a take is not one of shot n of a scene as it is now, empty when it is.
func (f *Film) older(scene *Scene, n int, take *Take) string {
	asked, err := f.asked(scene, n)
	switch {
	case err != nil:
		return err.Error()
	case asked != take.Asked:
		return "the shot, a picture or a recording was changed"
	}
	return ""
}

// Review is what the review of the script says, which voices sound the same, and what the shots no longer are that a
// person chose takes of.
func (f *Film) Review() []Finding {
	found := f.Script.Review()
	first := map[string]string{}
	for _, voice := range f.Script.Voices {
		// A model that reads how to speak makes a voice from its description. Any other has only its own voices.
		if f.Models.Speak == "" || f.Models.Directed || f.Made[voiceKey(voice.ID)].given() {
			continue
		}
		if other := first[voice.Preset]; other != "" {
			found = append(found, Finding{Code: "voices_sound_alike", Detail: fmt.Sprintf("%s and %s are recorded in the same voice of the speaking model", other, voice.Name),
				Fix: "Choose another of the model's own voices for one of them, or give a recording."})
			continue
		}
		first[voice.Preset] = voice.Name
	}
	for i := range f.Script.Scenes {
		scene := &f.Script.Scenes[i]
		for n := range scene.Shots {
			if kept := f.kept(scene.Shots[n].ID); kept != nil && kept.Asked != "" {
				if older := f.older(scene, n, kept); older != "" {
					scene.Shots[n].reporter(&found)("chosen_take_is_older", false, "Let BookStudio choose the take to have the shot drawn again, or leave it where it still fits.",
						"The chosen take was not drawn from the shot as it is now: %s", older)
				}
			}
		}
	}
	return found
}

// Store keeps films, and everything made for them.
type Store interface {
	ReadAtHead() *overgodb.HeadRead
	HasContent(context.Context, artifact.ID) (bool, error)
	Refresh(ctx context.Context) error // reads what other processes wrote
	artifact.Repository
	VisitAliases(ctx context.Context, prefix string, visit func(overgodb.AliasView) error) error
}

const filmAlias = "bookstudio/film/"

var (
	filmRecord = artifact.DocumentContract{Kind: artifact.KindCheckpoint, MediaType: artifact.JSONMediaType, Schema: "overgo/bookstudio-film/v1"}
	bookText   = artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "text/plain", Schema: "overgo/bookstudio-book/v1"}
)

// Films lists the films in a store by ID.
func (st *Studio) Films(ctx context.Context) ([]string, error) {
	if err := st.Store.Refresh(ctx); err != nil {
		return nil, err
	}
	var ids []string
	err := st.Store.VisitAliases(ctx, filmAlias, func(alias overgodb.AliasView) error {
		ids = append(ids, strings.TrimPrefix(alias.Name, filmAlias))
		return nil
	})
	return ids, err
}

// Film reads a film as it is now.
func (st *Studio) Film(ctx context.Context, id string) (*Film, error) {
	film, _, err := st.read(ctx, id)
	return film, err
}

func (st *Studio) read(ctx context.Context, id string) (*Film, artifact.ID, error) {
	if err := st.Store.Refresh(ctx); err != nil {
		return nil, artifact.ID{}, err
	}
	at, found, err := st.Store.ResolveAlias(ctx, filmAlias+id)
	if err != nil {
		return nil, at, err
	}
	if !found {
		return nil, at, fmt.Errorf("there is no film %q", id)
	}
	film, err := artifact.RequireJSON[Film](ctx, st.Store, filmRecord, at)
	if err != nil {
		return nil, at, err
	}
	film.fill()
	if film.Production.Recording.Valid() && film.Soundtrack == nil {
		if err := st.checkRecording(ctx, &film, Production{}); err != nil {
			return nil, at, err
		}
	}
	// A record of before cuts were held to their clips can hold a take that is not. It is shown whole.
	for _, takes := range film.Takes {
		for i := range takes {
			if !takes[i].within() {
				takes[i].From, takes[i].To = 0, 0
			}
		}
	}
	if film.Cut != nil {
		// A transferred cut lives in the store beside the film.
		if _, err := os.Stat(filepath.Join(st.Folder, id, film.Cut.Film)); errors.Is(err, fs.ErrNotExist) {
			if _, found, err := st.savedOutput(ctx, &film); err != nil {
				return nil, at, err
			} else if !found {
				film.Cut = nil
			}
		}
	}
	if err := st.checkCast(ctx, &film, nil); err != nil {
		return nil, at, err
	}
	return &film, at, nil
}

// fill supplies defaults for older records and the maps a film does not have yet.
func (f *Film) fill() {
	if f.Production.Mode == "" {
		f.Production.Mode = movie
	}
	if f.Made == nil {
		f.Made = map[string]Made{}
	}
	if f.Takes == nil {
		f.Takes = map[string][]Take{}
	}
	if f.Keep == nil {
		f.Keep = map[string]string{}
	}
	if f.Again == nil {
		f.Again = map[string]int64{}
	}
}

// Create keeps a project and names it after its title.
func (st *Studio) Create(ctx context.Context, film Film, book string) (*Film, error) {
	st.changing.Lock()
	defer st.changing.Unlock()
	taken, err := st.Films(ctx)
	if err != nil {
		return nil, err
	}
	base := slug(film.Script.Title)
	if base == "" {
		return nil, errors.New("the film has no title")
	}
	film.fill()
	if err := st.checkProduction(ctx, &film, Production{}); err != nil {
		return nil, err
	}
	if film.Production.Mode == movie && len(film.Script.Scenes) == 0 && strings.TrimSpace(book) == "" &&
		!film.Production.Still.Valid() && !film.Production.Footage.Valid() && !film.Production.Recording.Valid() {
		return nil, errors.New("a movie needs a book, a script, a picture, a recording or footage")
	}
	film.ID = base
	for n := 2; slices.Contains(taken, film.ID); n++ {
		film.ID = fmt.Sprintf("%s-%d", base, n)
	}
	var contents []artifact.Content
	if strings.TrimSpace(book) != "" {
		text, err := bookText.ContentBytes([]byte(book))
		if err != nil {
			return nil, err
		}
		film.Book, contents = text.Descriptor.ID, append(contents, text)
	}
	return &film, st.write(ctx, &film, artifact.ID{}, contents...)
}

// Change makes a person's change to a film, which Undo takes back.
func (st *Studio) Change(ctx context.Context, id string, change func(*Film) error) (*Film, error) {
	return st.change(ctx, id, change, func(film *Film, at artifact.ID) {
		film.Before, film.Changed, film.After = at, artifact.ID{}, artifact.ID{}
	})
}

// record keeps what a run made for a film. Undo leaves it there.
func (st *Studio) record(ctx context.Context, id string, change func(*Film) error) error {
	_, err := st.change(ctx, id, change, (*Film).follows)
	return err
}

// follows has a record come after another without a person's change between them.
func (f *Film) follows(at artifact.ID) {
	if f.Before.Valid() {
		f.Before, f.Changed = artifact.ID{}, at
	}
}

// change makes a change to a film as it is at that moment, so that no change is lost to another, and keeps the result.
func (st *Studio) change(ctx context.Context, id string, change func(*Film) error, link func(film *Film, at artifact.ID)) (*Film, error) {
	st.changing.Lock()
	defer st.changing.Unlock()
	film, at, err := st.read(ctx, id)
	if err != nil {
		return nil, err
	}
	before, err := json.Marshal(film)
	if err != nil {
		return nil, err
	}
	locked := len(film.StoryLocks) > 0
	if err := change(film); err != nil {
		return nil, err
	}
	after, err := json.Marshal(film)
	if err != nil || bytes.Equal(before, after) {
		return film, err
	}
	// Check the saved script even for whole-script edits and background writes.
	// A shallow copy would share any beats or cast edited in place.
	if locked {
		var old struct {
			Script Script
			Locks  map[string]storyLocks `json:"story_locks"`
		}
		if err := json.Unmarshal(before, &old); err != nil {
			return nil, err
		}
		if err := old.Script.checkStory(film.Script, old.Locks); err != nil {
			return nil, err
		}
	}
	link(film, at)
	return film, st.write(ctx, film, at)
}

func (st *Studio) history(ctx context.Context, ask askHistory) (*Film, error) {
	st.changing.Lock()
	defer st.changing.Unlock()
	film, at, err := st.read(ctx, ask.Film)
	if err != nil {
		return nil, err
	}
	if ask.Revision != 0 && ask.Revision != film.Revision {
		return nil, ErrChanged
	}
	after := *film
	if ask.Redo {
		if !film.After.Valid() {
			return nil, fmt.Errorf("%s has no change to redo", ask.Film)
		}
		if after, err = artifact.RequireJSON[Film](ctx, st.Store, filmRecord, film.After); err != nil {
			return nil, err
		}
	}
	changed := after
	if after.Changed.Valid() {
		if changed, err = artifact.RequireJSON[Film](ctx, st.Store, filmRecord, after.Changed); err != nil {
			return nil, err
		}
	}
	if !changed.Before.Valid() {
		return nil, fmt.Errorf("%s has no change to take back", ask.Film)
	}
	before, err := artifact.RequireJSON[Film](ctx, st.Store, filmRecord, changed.Before)
	if err != nil {
		return nil, err
	}
	// Replay only the person's delta in either direction. Results made after
	// the edit (or while it was undone) still belong to their original takes.
	to, from, base, next := &before, &changed, changed.Before, at
	if ask.Redo {
		to, from, base, next = &changed, &before, film.After, after.After
	}
	restored, err := film.without(to, from)
	if err != nil {
		return nil, err
	}
	restored.Revision, restored.After = film.Revision, next
	if ask.Redo {
		restored.Before, restored.Changed = after.Before, after.Changed
	} else {
		restored.Before, restored.Changed = before.Before, before.Changed
	}
	restored.follows(base)
	return restored, st.write(ctx, restored, at)
}

// without is a film with a change taken back that made one record of it from another.
func (f *Film) without(before, changed *Film) (*Film, error) {
	var parts [3]any
	for i, film := range []*Film{before, changed, f} {
		var err error
		if parts[i], err = asJSON(film); err != nil {
			return nil, err
		}
	}
	raw, err := json.Marshal(restored(parts[0], parts[1], parts[2]))
	if err != nil {
		return nil, err
	}
	var film Film
	if err := strictjson.DecodeBytes(raw, &film); err != nil {
		return nil, err
	}
	film.fill()
	for shot, now := range f.Takes {
		film.Takes[shot] = takesWithout(before.Takes[shot], changed.Takes[shot], now)
	}
	// A picture or a recording of before the change is there again where it is what the film needs now.
	for again := true; again; {
		again = false
		steps, err := film.Steps("")
		if err != nil {
			return nil, err
		}
		for key, made := range before.Made {
			if !made.given() && slices.ContainsFunc(steps, func(s Step) bool { return s.key == key+made.Asked }) {
				film.Made[key], again = made, true
			}
		}
	}
	return &film, nil
}

// takesWithout are a shot's takes with a change taken back. Those of before it are shown from where to where they were then,
// and those drawn since stay after them.
func takesWithout(before, changed, now []Take) []Take {
	in := func(takes []Take, take Take) int {
		return slices.IndexFunc(takes, func(t Take) bool { return t.Clip == take.Clip && t.Asked == take.Asked && t.Seed == take.Seed })
	}
	var takes []Take
	for _, take := range before {
		if n := in(now, take); n >= 0 {
			from, to := take.From, take.To
			take = now[n] // with the checks that were made of it since
			take.From, take.To = from, to
		}
		takes = append(takes, take)
	}
	for _, take := range now {
		if in(before, take) < 0 && in(changed, take) < 0 {
			takes = append(takes, take)
		}
	}
	return takes
}

// write keeps a film as the newest of its name. The record depends on every file it names, so that the store keeps them.
func (st *Studio) write(ctx context.Context, film *Film, previous artifact.ID, contents ...artifact.Content) error {
	if err := film.Script.named(); err != nil {
		return err
	}
	files := film.files()
	if err := st.checkCast(ctx, film, files); err != nil {
		return err
	}
	film.Revision++
	record, err := artifact.JSONContent(filmRecord, film)
	if err != nil {
		return err
	}
	id := record.Descriptor.ID
	batch, err := artifact.NewDocumentBatch(filmAlias+film.ID+"/"+id.DigestHex(), append(contents, record),
		artifact.UniqueDependencyLineage(id, files...), []artifact.AliasBinding{artifact.AliasMove(filmAlias+film.ID, id, previous)})
	if err != nil {
		return err
	}
	if _, err = artifact.Publish(ctx, st.Store, batch); err != nil {
		return err
	}
	st.changed()
	return nil
}

// files are the artifacts a film's record names.
func (f *Film) files() []artifact.ID {
	files := []artifact.ID{f.Book, f.Production.Recording, f.Production.Still, f.Production.Footage, f.Before, f.Changed, f.After}
	for _, track := range f.Production.Music {
		files = append(files, track.File)
	}
	for _, take := range f.Production.Rehearsals {
		files = append(files, take.Clip, take.Sound)
	}
	for _, cut := range f.Production.Cuts {
		files = append(files, cut.Picture, cut.Original)
	}
	for _, a := range f.Production.Alternates {
		files = append(files, a.Source, a.Picture)
		if i := a.Inputs; i != nil {
			files = append(files, i.Request.Source, i.Request.Candidate, i.Portrait, i.Mask.Source, i.Mask.Reference, i.Mask.Raster)
			if o := i.Request.Object; o != nil {
				files = append(files, o.Recipe, o.Replacement)
			}
			if w := i.Request.Wardrobe; w != nil {
				files = append(files, w.Garment)
			}
		}
	}
	for _, selection := range f.Production.Selections {
		files = append(files, selection.Source, selection.Reference, selection.Raster)
	}
	for _, sources := range [][]AudioSource{f.Production.Sources, f.Production.Stem} {
		for _, src := range sources {
			files = append(files, src.Parts...)
		}
	}
	for _, guide := range f.Production.Guides {
		for _, src := range guide.Sources {
			files = append(files, src.Parts...)
		}
	}
	if f.Soundtrack != nil {
		for _, pieces := range f.Soundtrack.Guides {
			for _, piece := range pieces {
				files = append(files, piece.File, piece.Native)
			}
		}
		for _, pieces := range [][]AudioPiece{f.Soundtrack.Mix, f.Soundtrack.Guide} {
			for _, piece := range pieces {
				files = append(files, piece.File, piece.Native)
			}
		}
	}
	for _, presenter := range f.Production.Presenters {
		files = append(files, presenter.Portrait, presenter.Sample, presenter.Background)
	}
	for _, kept := range f.Keep {
		id, _ := artifact.ParseID(kept)
		files = append(files, id)
	}
	for _, made := range f.Made {
		files = append(files, made.File)
	}
	for _, scene := range f.Script.Scenes {
		for _, shot := range scene.Shots {
			if shot.FromClip != nil {
				files = append(files, shot.FromClip.Reference)
			}
		}
	}
	for _, takes := range f.Takes {
		for _, take := range takes {
			files = append(files, take.Clip, take.Tail, take.Parent)
			if r := take.Inputs; r != nil {
				recipe, _ := artifact.ParseID(r.Model)
				files = append(files, recipe, r.Portrait, r.DrivingAudio, r.Video, r.LocationReference, r.Tail)
				for _, refs := range [][]reference{r.Pictures, r.Voices} {
					for _, ref := range refs {
						id, _ := artifact.ParseID("file:sha256:" + ref.SHA256)
						files = append(files, id)
					}
				}
			}
		}
	}
	files = slices.DeleteFunc(files, func(id artifact.ID) bool { return !id.Valid() })
	slices.SortFunc(files, artifact.CompareID)
	return files
}

// keepFile keeps a file a person gave, or one that a request has to name.
func (st *Studio) keepFile(ctx context.Context, data []byte, mediaType string) (artifact.ID, error) {
	content, err := st.attachment(ctx, data, mediaType)
	if err != nil {
		return artifact.ID{}, err
	}
	id := content.Descriptor.ID
	_, err = artifact.Publish(ctx, st.Store, artifact.Batch{Key: "artifact-intake/" + id.String(), Contents: []artifact.Content{content}})
	return id, err
}

func (st *Studio) attachment(ctx context.Context, data []byte, mediaType string) (artifact.Content, error) {
	content, err := artifact.DocumentContract{Kind: artifact.KindFile, MediaType: mediaType, Schema: "overgo/attachment/v1"}.ContentBytes(data)
	if err != nil {
		return artifact.Content{}, err
	}
	id := content.Descriptor.ID
	if known, found, err := st.Store.Artifact(ctx, id); err != nil {
		return artifact.Content{}, err
	} else if found {
		content.Descriptor = known
	}
	return content, nil
}

// file reads a file that a film names.
func (st *Studio) file(ctx context.Context, id artifact.ID) ([]byte, string, error) {
	// What a model made is written by the process that runs it.
	if err := st.Store.Refresh(ctx); err != nil {
		return nil, "", err
	}
	content, found, err := artifact.ReadContent(ctx, st.Store, id)
	if err != nil {
		return nil, "", err
	}
	if !found {
		return nil, "", fmt.Errorf("the store has no longer %s", id)
	}
	return content.Data, content.Descriptor.MediaType, nil
}

// framesOf is how many frames a clip in the store has.
func (st *Studio) framesOf(ctx context.Context, clip artifact.ID) (int, error) {
	data, _, err := st.file(ctx, clip)
	if err != nil {
		return 0, err
	}
	shape, err := media.DecodeMP4Shape(data)
	if err == nil && shape.FPS != limitsNow().FramesPerSecond.count() {
		return 0, fmt.Errorf("clip runs at %d fps instead of the film rate", shape.FPS)
	}
	return shape.Frames, err
}

type takeChoice struct {
	Revision int         `json:"revision"`
	Shot     string      `json:"shot"`
	Clip     artifact.ID `json:"clip,omitzero" says:"Omit to let the film choose again."`
}

type takeImpact struct {
	Reuse   []string `json:"reuse,omitzero"`
	Redraw  []string `json:"redraw,omitzero"`
	Joins   []string `json:"joins,omitzero"`
	Reasons []string `json:"reasons,omitzero"`
}

// Compare the planner's actual input identities on two read-only snapshots.
// A shared request cache would conceal changed predecessors. A later shot
// can already have a matching take, even when its predecessor changed.
func (f Film) takeImpact(choice takeChoice) (takeImpact, error) {
	var change takeImpact
	if f.Revision != choice.Revision {
		return change, ErrChanged
	}
	if err := f.movieReady(); err != nil {
		return change, err
	}
	if _, _, err := f.Script.Shot(choice.Shot); err != nil {
		return change, err
	}
	next := f
	next.Keep = maps.Clone(f.Keep)
	if choice.Clip.Valid() {
		next.Keep[choice.Shot] = choice.Clip.String()
		if next.kept(choice.Shot) == nil {
			return change, errors.New("choose a saved take of this shot")
		}
	} else {
		delete(next.Keep, choice.Shot)
	}
	f.asks, next.asks = nil, nil
	defer f.listing()()
	defer next.listing()()
	var prev string
	var previousChanged bool
	for i := range f.Script.Scenes {
		scene := &f.Script.Scenes[i]
		for n := range scene.Shots {
			shot := &scene.Shots[n]
			before, oldErr := f.asked(scene, n)
			after, newErr := next.asked(scene, n)
			a, b := f.take(shot, before), next.take(shot, after)
			changed := a != b
			if a == nil && b == nil {
				changed = before != after || fmt.Sprint(oldErr) != fmt.Sprint(newErr)
			}
			if prev != "" && (previousChanged || changed) {
				change.Joins = append(change.Joins, prev+" → "+shot.ID)
			}
			prev, previousChanged = shot.ID, changed
			if !changed {
				continue
			}
			why := "selected take"
			if shot.ID != choice.Shot {
				if scene.continues(n) {
					why = "continuation from " + scene.Shots[n-1].ID
				} else {
					why = "location reference for " + scene.Place
				}
			}
			if b != nil {
				change.Reuse = append(change.Reuse, shot.ID)
				why += " uses a saved clip"
			} else {
				change.Redraw = append(change.Redraw, shot.ID)
				why += " needs a new draw and refinement"
				if newErr != nil {
					why += " (" + newErr.Error() + ")"
				}
			}
			change.Reasons = append(change.Reasons, shot.ID+" · "+why)
		}
	}
	return change, nil
}
