package bookstudio

import (
	"encoding/json"
	"errors"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestStoryReviewBindsTheShotAndChanges(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	f := m.create(river())
	plan := map[string]any{"revision": f.Revision, "mode": "faithful", "action": "Ines turns.", "camera": "Pan left", "sound": "Wind", "lines": []string{"Wait!"}}
	direct := func(shot string) (string, error) {
		return m.do("rewrite", map[string]any{"film": f.ID, "shot": shot, "story": plan})
	}
	if _, err := direct("a"); err == nil || !strings.Contains(err.Error(), "free direction") {
		t.Fatalf("replaced a line in faithful mode: %v", err)
	}
	plan["mode"] = "free"
	var preview struct{ Reviewed, Prompt string }
	testcheck.NoError(t, json.Unmarshal([]byte(testcheck.Must(direct("a"))(t)), &preview))
	if preview.Reviewed == "" || !strings.Contains(preview.Prompt, "Wait!") || m.film(f.ID).Revision != f.Revision {
		t.Fatalf("invalid preview: %+v", preview)
	}
	plan["reviewed"] = preview.Reviewed
	plan["sound"] = "Thunder"
	if _, err := direct("a"); !errors.Is(err, ErrChanged) {
		t.Fatalf("applied unreviewed sound: %v", err)
	}
	plan["sound"] = "Wind"
	if _, err := direct("b"); !errors.Is(err, ErrChanged) {
		t.Fatalf("applied review to another shot: %v", err)
	}
	testcheck.Must(direct("a"))(t)
	if shot := m.film(f.ID).Script.Scenes[0].Shots[0]; shot.Beats[0].Line != "Wait!" || shot.Sound != "Wind" {
		t.Fatalf("wrong changes: %+v", shot)
	}
	testcheck.Must(m.history(t.Context(), askHistory{Film: f.ID}))(t)
	if _, err := direct("a"); !errors.Is(err, ErrChanged) || !reflect.DeepEqual(m.film(f.ID).Script, f.Script) {
		t.Fatalf("review survived a revision change: %v", err)
	}
	if len(m.asked) != 0 {
		t.Fatal("a directed edit called a model")
	}
}

func TestStoryLocksProtectSharedCardsAndWholeScriptEdits(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	f := m.create(river())
	locks := []string{"story_locks", "a"}
	testcheck.NoError(t, m.edit(f.ID, locks, strconv.Itoa(f.Revision), `{"passage":true}`))
	locked := m.film(f.ID)
	if err := m.edit(f.ID, locks, strconv.Itoa(f.Revision), `{}`); !errors.Is(err, ErrChanged) {
		t.Fatalf("unlocked a stale revision: %v", err)
	}
	for i, change := range []func(*Script){
		func(s *Script) { s.Scenes[0].Shots[0].Beats[0].Line = "Later" },
		func(s *Script) { s.Scenes[0].Shots[0].Camera = "Pan left" },
		func(s *Script) { s.Scenes[0].Shots = s.Scenes[0].Shots[1:] },
		func(s *Script) { s.Characters[0].Outfits[1].Look = "Red" },
		func(s *Script) { s.Voices[0].Profile = "Whisper" },
		func(s *Script) { s.Places[0].Look = "Snow" },
		func(s *Script) { s.Props[0].Look = "Copper" },
	} {
		s := m.film(f.ID).Script
		change(&s)
		raw := func(v Script) string { return string(testcheck.Must(json.Marshal(v))(t)) }
		if err := m.edit(f.ID, []string{"script"}, raw(locked.Script), raw(s)); err == nil || !strings.Contains(err.Error(), "locked") {
			t.Fatalf("whole script change %d bypassed lock: %v", i, err)
		}
		if err := m.record(t.Context(), f.ID, func(f *Film) error {
			change(&f.Script)
			return nil
		}); err == nil || !strings.Contains(err.Error(), "locked") || m.film(f.ID).Revision != locked.Revision {
			t.Fatalf("background change %d bypassed lock: %v", i, err)
		}
	}
	testcheck.NoError(t, m.edit(f.ID, []string{"script", "scenes", "sc1", "shots", "b", "camera"}, `"still camera"`, `"Pan right"`))
	testcheck.NoError(t, m.edit(f.ID, locks, strconv.Itoa(m.film(f.ID).Revision), `{}`))
	testcheck.NoError(t, m.edit(f.ID, []string{"script", "scenes", "sc1", "shots", "a", "camera"}, `"still camera"`, `"Pan left"`))
}
