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
	Film string          `json:"film"`
	At   []string        `json:"at" says:"The names that lead to the part, like script, scenes, sc1, shots, sc1-sh02, action. An entry of a list is named by its id, clip, name or who, or by its number from 0."`
	Was  json.RawMessage `json:"was" says:"What the part was when the change was made, null for nothing."`
	To   json.RawMessage `json:"to" says:"What it becomes, null to take it away."`
}

// editable are the parts of a film that a person changes. Everything else follows from them.
var editable = []string{"script", "shots", "models", "retakes", "titles", "made", "takes", "keep", "again"}

// Edit changes one part of a film.
func (st *Studio) Edit(ctx context.Context, edit Edit) (*Film, error) {
	return st.Change(ctx, edit.Film, func(film *Film) error {
		if len(edit.At) == 0 || !slices.Contains(editable, edit.At[0]) {
			return fmt.Errorf("a change is made at one of %s", strings.Join(editable, ", "))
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
		case "made":
			return st.measure(ctx, film)
		case "takes":
			return st.takeIn(ctx, film, before.Takes)
		}
		return nil
	})
}

// takeIn has the clips that a person gave run at the film's rate and have sound as long as their picture: silence where they
// had none, and after theirs where it ends first.
func (st *Studio) takeIn(ctx context.Context, film *Film, before map[string][]Take) error {
	for shot, takes := range film.Takes {
		for i := range takes {
			given := &takes[i]
			if given.Asked != "" || slices.ContainsFunc(before[shot], func(t Take) bool { return t.Clip == given.Clip }) {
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
	return nil
}

// measure checks the files a person gave, and says how long the recordings among them are.
func (st *Studio) measure(ctx context.Context, film *Film) error {
	for key, made := range film.Made {
		if !made.given() || made.Seconds > 0 {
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
	list, _ := before.([]any)
	after, _ := changed.([]any)
	current, _ := now.([]any)
	if len(list) == 0 || len(list) != len(after) || len(list) != len(current) {
		return before
	}
	for n := range list {
		if nameOf(list[n]) != nameOf(after[n]) || nameOf(list[n]) != nameOf(current[n]) {
			return before
		}
	}
	for n := range list {
		current[n] = restored(list[n], after[n], current[n])
	}
	return current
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
