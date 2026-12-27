package bookstudio

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"

	"overgo/internal/strictjson"
)

type storyIdea struct {
	Action  string `json:"action"`
	Setting string `json:"setting,omitzero"`
}

// The idea is the director's first action, with no attributed source or dialogue.
func (idea storyIdea) script() Script {
	place := Place{ID: "setting", Name: "The setting", Look: strings.TrimSpace(idea.Setting)}
	first := Shot{ID: "shot-1", Opens: ByCut, Seconds: limitsNow().PlannedSeconds.Value, Action: strings.TrimSpace(idea.Action)}
	return Script{Places: []Place{place}, Scenes: []Scene{{ID: "scene-1", Chapter: 1, Place: place.ID, Shots: []Shot{first}}}}
}

// Locks belong to the saved shot, outside the replaceable screenplay.
type storyLocks struct {
	Dialogue   bool `json:"dialogue,omitzero"`
	Casting    bool `json:"casting,omitzero"`
	Continuity bool `json:"continuity,omitzero"`
	Passage    bool `json:"passage,omitzero"`
}

func (f *Film) lockStory(edit Edit) error {
	var revision int
	var locks storyLocks
	if err := errors.Join(strictjson.DecodeBytes(edit.Was, &revision), strictjson.DecodeBytes(edit.To, &locks)); err != nil {
		return err
	}
	if revision != f.Revision {
		return ErrChanged
	}
	id := edit.At[1]
	if _, _, err := f.Script.Shot(id); err != nil {
		return err
	}
	if locks == (storyLocks{}) {
		delete(f.StoryLocks, id)
		if len(f.StoryLocks) == 0 {
			f.StoryLocks = nil
		}
	} else {
		if f.StoryLocks == nil {
			f.StoryLocks = map[string]storyLocks{}
		}
		f.StoryLocks[id] = locks
	}
	return nil
}

// Compare resolved references too. Editing a shared voice or location card
// changes every passage using it even when the shot itself is untouched.
func (s *Script) checkStory(next Script, locks map[string]storyLocks) error {
	for id, lock := range locks {
		sc, n, err := s.Shot(id)
		to, i, missing := next.Shot(id)
		if err != nil || missing != nil || sc.ID != to.ID || sc.Chapter != to.Chapter {
			return errors.Join(fmt.Errorf("%s: locked passage cannot be removed or moved", id), err, missing)
		}
		a, b := sc.Shots[n], to.Shots[i]
		if a.Source != b.Source || a.Prompt != b.Prompt || !slices.Equal(a.Talk, b.Talk) || lock.Passage && !reflect.DeepEqual(a, b) {
			return fmt.Errorf("%s: locked passage", id)
		}
		if (lock.Dialogue || lock.Passage) && !slices.Equal(dialogue(a), dialogue(b)) {
			return fmt.Errorf("%s: locked dialogue", id)
		}
		if (lock.Casting || lock.Passage) && !reflect.DeepEqual(s.casting(a), next.casting(b)) {
			return fmt.Errorf("%s: locked casting", id)
		}
		if (lock.Continuity || lock.Passage) && !reflect.DeepEqual(s.continuity(sc, n), next.continuity(to, i)) {
			return fmt.Errorf("%s: locked continuity", id)
		}
	}
	return nil
}

func dialogue(shot Shot) []Talk {
	var lines []Talk
	for _, beat := range shot.Beats {
		if beat.Line != "" {
			lines = append(lines, Talk{beat.Who, beat.Voice, beat.Line})
		}
	}
	return lines
}

func (s *Script) casting(shot Shot) []any {
	parts := []any{shot.Cast}
	for _, c := range shot.Cast {
		parts = append(parts, s.character(c.Who), s.voiceOf(c.Who))
	}
	for _, b := range shot.Beats {
		parts = append(parts, b.Who, b.Voice, s.voice(b.Voice))
	}
	return parts
}

func (s *Script) continuity(sc *Scene, n int) []any {
	a := sc.Shots[n]
	parts := []any{sc.Place, s.place(sc.Place), s.Look, a.Cast, a.Places, a.Props, a.Light, a.Layout, a.Opens, a.Opening, a.Closing, a.Closes, a.Leaves, a.FromClip}
	for _, id := range a.Props {
		parts = append(parts, s.prop(id))
	}
	if sc.continues(n) {
		prev := sc.Shots[n-1]
		parts = append(parts, prev.ID, prev.Closing, prev.Closes)
	}
	return parts
}

type storyPlan struct {
	Revision int      `json:"revision"`
	Mode     string   `json:"mode" says:"faithful keeps the script's words, free may change existing lines, next inserts a new cut after this shot."`
	Action   string   `json:"action"`
	Camera   string   `json:"camera"`
	Sound    string   `json:"sound"`
	Lines    []string `json:"lines,omitzero" says:"In free mode, replacement dialogue in the order spoken or narrated."`
	Reviewed string   `json:"reviewed,omitzero"`
}

type storyPreview struct {
	Shot     Shot   `json:"shot"`
	Prompt   string `json:"prompt"`
	Reviewed string `json:"reviewed"`
}

// Plan on a private snapshot. Recompute the same proposal for apply, then
// check its revision again under the film's write lock.
func (st *Studio) directStory(ctx context.Context, ask askRewrite) (any, error) {
	f, err := st.Film(ctx, ask.Film)
	if err != nil {
		return nil, err
	}
	p := *ask.Story
	if p.Revision != f.Revision {
		return nil, ErrChanged
	}
	if f.Production.Mode != movie || ask.Wish != "" || strings.TrimSpace(p.Action) == "" {
		return nil, errors.New("give the movie shot an action separate from a request to the writer")
	}
	if f.Production.Locks != (TrackLocks{}) {
		return nil, errLinkedTracks
	}
	sc, n, err := f.Script.Shot(ask.Shot)
	if err != nil {
		return nil, err
	}
	before := sc.Shots[n]
	defer f.listing()()
	var take *Take
	if len(f.Takes[ask.Shot]) != 0 {
		take, err = f.shows(sc, n)
		if err != nil && !errors.Is(err, errNotDrawn) {
			return nil, err
		}
	}
	original := f.Script
	original.Scenes = slices.Clone(original.Scenes)
	sc.Shots = slices.Clone(sc.Shots)
	switch p.Mode {
	case "faithful", "free":
		if before.FromClip == nil && before.Prompt != "" {
			return nil, errors.New("clear the custom prompt before directing the shot")
		}
		if len(p.Lines) > 0 {
			if p.Mode != "free" || len(p.Lines) != len(dialogue(before)) {
				return nil, errors.New("only free direction can replace the existing lines")
			}
			beats := slices.Clone(before.Beats)
			lines := p.Lines
			for i, b := range beats {
				if b.Line != "" {
					beats[i].Line, lines = lines[0], lines[1:]
				}
			}
			sc.Shots[n].Beats = beats
		}
	case "next":
		if len(p.Lines) > 0 || sc.continues(n+1) || take != nil && sc.hasEnding(n+1, take.Clip) {
			return nil, errors.New("plan a new cut after the end of the take, without copying dialogue")
		}
		shot := Shot{ID: f.nextShotID(), Opens: ByCut, Seconds: limitsNow().PlannedSeconds.Value}
		if take != nil {
			shot.FromClip = &clipStart{Reference: take.Clip}
		} else {
			shot.Cast, shot.Places, shot.Props = before.Cast, before.Places, before.Props
			shot.Light, shot.Layout, shot.Opening = before.Light, before.Layout, before.Closing
		}
		n++
		sc.Shots = slices.Insert(sc.Shots, n, shot)
	default:
		return nil, errors.New("choose faithful adaptation, free direction or a new cut")
	}
	shot := &sc.Shots[n]
	shot.Action, shot.Camera, shot.Sound = p.Action, p.Camera, p.Sound
	if shot.FromClip != nil {
		shot.Prompt = strings.TrimSpace(strings.Join([]string{p.Action, p.Camera, p.Sound}, "\n"))
	}
	if err := original.checkStory(f.Script, f.StoryLocks); err != nil {
		return nil, err
	}
	brief, err := f.Script.Brief(sc, n)
	if err != nil {
		return nil, err
	}
	reviewed := p.Reviewed
	p.Reviewed = ""
	key, err := digest(f.ID, ask.Shot, p, take, *shot, brief.Prompt)
	if err != nil {
		return nil, err
	}
	if reviewed == "" {
		return storyPreview{*shot, brief.Prompt, key}, nil
	}
	if reviewed != key {
		return nil, ErrChanged
	}
	return saved(st.Change(ctx, f.ID, func(now *Film) error {
		if now.Revision != p.Revision {
			return ErrChanged
		}
		now.Script = f.Script
		return nil
	}))
}
