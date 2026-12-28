package bookstudio

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/strictjson"
)

// ErrChanged is a change made from something that is no longer so.
var ErrChanged = errors.New("someone changed it meanwhile, and that change stays")

// Edit is a change of one part of a film, made from what that part was: a person who looked at it before another changed
// it does not take that change back.
type Edit struct {
	Revision int             `json:"revision,omitzero" says:"Require the entire reviewed revision when a field edit depends on other tracks."`
	Film     string          `json:"film"`
	At       []string        `json:"at" says:"Names leading to the part, like script, scenes, sc1, shots, sc1-sh02, action. For cast, save or copy, pack ID, send the film revision and pack version as was (0 for new). Save takes a character or presenter ID, consent and scope (project, local or transfer) in to. Copy takes null. For story_locks, shot ID, send the reviewed revision as was and the dialogue, casting, continuity and passage lock flags as to. For sequence, shot ID, send the reviewed revision as was and an action as to. Trim takes from and to, split takes from, slip takes offset (all in samples). Move, scene and insert take before (shot ID, empty for end). Caption takes caption."`
	Was      json.RawMessage `json:"was" says:"What the part was when the change was made, null for nothing."`
	To       json.RawMessage `json:"to" says:"What it becomes, null to take it away."`
}

// editable are the parts of a film that a person changes. Everything else follows from them.
var editable = []string{"production", "book", "script", "shots", "models", "retakes", "titles", "made", "takes", "keep", "again"}

// Edit changes one part of a film.
func (st *Studio) Edit(ctx context.Context, edit Edit) (*Film, error) {
	if len(edit.At) == 3 && edit.At[0] == "cast" {
		return st.editCast(ctx, edit)
	}
	if len(edit.At) == 2 && edit.At[0] == "story_locks" {
		return st.Change(ctx, edit.Film, func(f *Film) error {
			return f.lockStory(edit)
		})
	}
	if len(edit.At) == 2 && edit.At[0] == "sequence" {
		return st.editSequence(ctx, edit)
	}
	return st.Change(ctx, edit.Film, func(film *Film) error {
		if edit.Revision != 0 && edit.Revision != film.Revision {
			return ErrChanged
		}
		if len(edit.At) == 0 || !slices.Contains(editable, edit.At[0]) {
			return fmt.Errorf("a change is made at one of %s", strings.Join(editable, ", "))
		}
		if film.Production.Locks != (TrackLocks{}) {
			switch edit.At[0] {
			case "takes", "keep", "titles":
				return errLinkedTracks
			case "script":
				if len(edit.At) == 1 || edit.At[1] == "scenes" {
					return errLinkedTracks
				}
			}
		}
		var was, to any
		if err := errors.Join(json.Unmarshal(edit.Was, &was), json.Unmarshal(edit.To, &to)); err != nil {
			return err
		}
		whole, err := asJSON(film)
		if err != nil {
			return err
		}
		if whole, err = replaced(whole, edit.At, was, to); err != nil {
			return fmt.Errorf("%s: %w", strings.Join(edit.At, "/"), err)
		}
		raw, err := json.Marshal(whole)
		if err != nil {
			return err
		}
		var changed Film
		if err := strictjson.DecodeBytes(raw, &changed); err != nil {
			return err
		}
		changed.fill()
		before := *film
		*film = changed
		switch edit.At[0] {
		case "production":
			return st.checkProduction(ctx, film, before.Production)
		case "book":
			if before.Book.Valid() || len(before.Script.Scenes) > 0 {
				return errors.New("this movie already has a book or a storyboard")
			}
			data, kind, err := st.file(ctx, film.Book)
			if err != nil {
				return err
			}
			if kind != "text/plain" || strings.TrimSpace(string(data)) == "" {
				return errors.New("choose a nonempty text file for the book")
			}
		case "made":
			return st.measure(ctx, film, before.Made)
		case "takes":
			return st.takeIn(ctx, film, before.Takes)
		}
		return nil
	})
}

// takeIn has the clips that a person gave run at the film's rate and have sound as long as their picture: silence where they
// had none, and after theirs where it ends first.
func (st *Studio) takeIn(ctx context.Context, film *Film, before map[string][]Take) error {
	var changed error
	for shot, takes := range film.Takes {
		for i := range takes {
			given := &takes[i]
			// A clip is as long as it was measured, whatever an edit says: one the shot had, as its take of before, and one
			// that a model drew, as the store holds it. A record can hold a take of 0 frames, of a clip that was given again
			// without its length, and every edit of a take was refused for it: it is measured too.
			was := slices.IndexFunc(before[shot], func(t Take) bool {
				return t.Clip == given.Clip && (given.Inputs == nil || t.Asked == given.Asked && t.Seed == given.Seed)
			})
			// A cut can change both ends, never what drew the clip.
			if given.Inputs != nil || given.Parent.Valid() || was >= 0 && before[shot][was].Inputs != nil {
				var old Take
				if was >= 0 {
					old = before[shot][was]
				}
				old.From, old.To, old.Frames = given.From, given.To, given.Frames
				if !reflect.DeepEqual(old, *given) {
					changed = errors.New("branch from a take to change its inputs")
				}
			}
			if was >= 0 && before[shot][was].Frames > 0 {
				given.Frames = before[shot][was].Frames
				continue
			}
			if was >= 0 || given.Asked != "" {
				var err error
				if given.Frames, err = st.framesOf(ctx, given.Clip); err != nil {
					return fmt.Errorf("the clip of %s: %w", shot, err)
				}
				continue
			}
			err := st.stored(ctx, []artifact.ID{given.Clip}, func(folder string) error {
				const own = "own.mp4"
				args := append([]string{"-i", given.Clip.DigestHex(), "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-map", "0:v:0", "-map", "0:a:0?", "-map", "1:a", "-af", "apad", "-shortest",
					"-r", strconv.Itoa(limitsNow().FramesPerSecond.count())}, strings.Fields(encode)...)
				if _, err := ffmpeg(ctx, folder, append(args, "-c:a", "aac", own)...); err != nil {
					return err
				}
				data, err := os.ReadFile(filepath.Join(folder, own))
				if err != nil {
					return err
				}
				shape, err := media.DecodeMP4Shape(data)
				if err != nil {
					return err
				}
				given.Frames = shape.Frames
				given.Clip, err = st.keepFile(ctx, data, "video/mp4")
				return err
			})
			if err != nil {
				return fmt.Errorf("the clip of %s: %w", shot, err)
			}
		}
	}
	return errors.Join(film.cutWithin(), changed)
}

// measure checks the files that an edit gave, and says how long the recordings among them are, whatever the edit says: one of a
// second that was said to run 1e300 had its shot asked for with less than no frames.
func (st *Studio) measure(ctx context.Context, film *Film, before map[string]Made) error {
	for key, made := range film.Made {
		if !made.File.Valid() || made == before[key] {
			continue
		}
		data, mediaType, err := st.file(ctx, made.File)
		if err != nil {
			return err
		}
		if strings.HasPrefix(key, pictureKey) {
			if !strings.HasPrefix(mediaType, "image/") {
				return fmt.Errorf("%s is given a file that is no picture: %s", key, mediaType)
			}
			continue
		}
		if made.Seconds, err = seconds(ctx, data); err != nil {
			return fmt.Errorf("%s: %w", key, err)
		}
		film.Made[key] = made
	}
	return nil
}

// asJSON is a value as JSON has it: maps, lists, texts and numbers.
func asJSON(value any) (any, error) {
	raw, err := json.Marshal(value)
	if err != nil {
		return nil, err
	}
	var read any
	return read, json.Unmarshal(raw, &read)
}

// replaced is a value with the part that the names lead to changed, when that part is still what it was.
func replaced(value any, at []string, was, to any) (any, error) {
	if len(at) == 0 {
		if !reflect.DeepEqual(value, was) && !(blank(value) && blank(was)) {
			return nil, ErrChanged
		}
		return to, nil
	}
	switch value := value.(type) {
	case map[string]any:
		next, err := replaced(value[at[0]], at[1:], was, to)
		if next == nil {
			delete(value, at[0])
		} else {
			value[at[0]] = next
		}
		return value, err
	case []any:
		n := entry(value, at[0])
		if n < 0 {
			return nil, fmt.Errorf("there is no %q", at[0])
		}
		next, err := replaced(value[n], at[1:], was, to)
		if next == nil {
			return slices.Delete(value, n, n+1), err
		}
		value[n] = next
		return value, err
	}
	return nil, fmt.Errorf("there is no %q", at[0])
}

// restored is a value as it is now, with every part that a change made another again as it was before that change.
func restored(before, changed, now any) any {
	if reflect.DeepEqual(before, changed) {
		return now
	}
	was, isMap := before.(map[string]any)
	to, toMap := changed.(map[string]any)
	is, nowMap := now.(map[string]any)
	if (isMap || before == nil) && (toMap || changed == nil) && nowMap {
		names := map[string]any{}
		maps.Copy(names, was)
		maps.Copy(names, to)
		for name := range names {
			if is[name] = restored(was[name], to[name], is[name]); is[name] == nil {
				delete(is, name)
			}
		}
		if len(is) == 0 {
			return nil
		}
		return is
	}
	list, wasList := before.([]any)
	after, toList := changed.([]any)
	current, nowList := now.([]any)
	if !nowList || !wasList && before != nil || !toList && changed != nil {
		return before
	}
	then, made, since := byName(list), byName(after), byName(current)
	if then == nil || made == nil || since == nil {
		same := func(one, other any) bool { return nameOf(one) == nameOf(other) }
		if len(list) == 0 || !slices.EqualFunc(list, after, same) || !slices.EqualFunc(list, current, same) {
			return before
		}
		for n := range list {
			current[n] = restored(list[n], after[n], current[n])
		}
		return current
	}
	// Entries with names are the same entry wherever they stand: a shot was taken away, a run wrote the others, and with the
	// list put back as it was all of them were unwritten again.
	var entries []any
	for _, was := range list {
		to, stayed := made[nameOf(was)]
		is, there := since[nameOf(was)]
		switch {
		case !stayed:
			entries = append(entries, was)
		case there:
			entries = append(entries, restored(was, to, is))
		}
	}
	for _, is := range current {
		if then[nameOf(is)] == nil && made[nameOf(is)] == nil {
			entries = append(entries, is)
		}
	}
	if len(entries) == 0 {
		return before
	}
	return entries
}

// byName are the entries of a list by their names, nil when one has none or shares it.
func byName(list []any) map[any]any {
	named := map[any]any{}
	for _, each := range list {
		if name := nameOf(each); name != nil {
			named[name] = each
		}
	}
	if len(named) < len(list) {
		return nil
	}
	return named
}

// found is what the names lead to, nil for nothing.
func found(value any, at []string) any {
	for _, name := range at {
		switch within := value.(type) {
		case map[string]any:
			value = within[name]
		case []any:
			n := entry(within, name)
			if n < 0 {
				return nil
			}
			value = within[n]
		default:
			return nil
		}
	}
	return value
}

// namedBy are the fields that an entry of a list is known by.
var namedBy = []string{"id", "clip", "name", "who"}

// nameOf is what an entry of a list is known by, nil for nothing.
func nameOf(entry any) any {
	fields, _ := entry.(map[string]any)
	for _, key := range namedBy {
		if fields[key] != nil {
			return fields[key]
		}
	}
	return nil
}

// entry is where the entry of a list with that name is, -1 without one.
func entry(list []any, name string) int {
	for _, key := range namedBy {
		if n := slices.IndexFunc(list, func(each any) bool {
			fields, ok := each.(map[string]any)
			return ok && fields[key] == name
		}); n >= 0 {
			return n
		}
	}
	for n := range list {
		if strconv.Itoa(n) == name {
			return n
		}
	}
	return -1
}

// blank reports whether a value says nothing: a record leaves such a part out.
func blank(value any) bool {
	switch value := value.(type) {
	case nil:
		return true
	case map[string]any:
		return len(value) == 0
	case []any:
		return len(value) == 0
	}
	return reflect.ValueOf(value).IsZero()
}

// Rewrite has a language model change one shot as a person asks for it.
func (st *Studio) Rewrite(ctx context.Context, id, shot, wish string) (*Film, error) {
	film, err := st.Film(ctx, id)
	if err != nil {
		return nil, err
	}
	if err := film.movieReady(); err != nil {
		return nil, err
	}
	if film.Models.Write == "" {
		return nil, errors.New(noWriter)
	}
	scene, n, err := film.Script.Shot(shot)
	if err != nil {
		return nil, err
	}
	before := scene.Shots[n]
	if err := film.Script.Rewrite(ctx, st.Chat(film.Models.Write), shot, wish); err != nil {
		return nil, err
	}
	return st.Change(ctx, id, rewritten(before, scene.Shots[n]))
}

// rewritten puts a shot in the place of what it was written from, when that is still there.
func rewritten(before, after Shot) func(*Film) error {
	return func(now *Film) error {
		scene, n, err := now.Script.Shot(before.ID)
		if err != nil {
			return err
		}
		if !reflect.DeepEqual(scene.Shots[n], before) {
			return ErrChanged
		}
		scene.Shots[n] = after
		return nil
	}
}
