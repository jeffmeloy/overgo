package bookstudio

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/bookstudio/action3d"
)

func loadParlourDirectionFixture(t *testing.T) (*Project, *Scene) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("examples", "parlour_direction.json"))
	if err != nil {
		t.Fatalf("read parlour_direction.json: %v", err)
	}
	var fx struct {
		Title      string          `json:"title"`
		Characters []CharacterCard `json:"characters"`
		Locations  []AssetCard     `json:"locations"`
		Scene      Scene           `json:"scene"`
	}
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatalf("unmarshal parlour_direction.json: %v", err)
	}
	p := &Project{
		ID:         "test-parlour-m5",
		Title:      fx.Title,
		Config:     DefaultConfig(),
		Characters: fx.Characters,
		Locations:  fx.Locations,
		Chapters:   []Chapter{{ID: "ch1", Index: 1, Scenes: []Scene{fx.Scene}}},
	}
	p.Config.FPS = 24
	p.Config.Width = 960
	p.Config.Height = 544
	return p, &p.Chapters[0].Scenes[0]
}

func TestParlourDirectionFiveShotsAndHandoffContinuity(t *testing.T) {
	p, sc := loadParlourDirectionFixture(t)
	compiled, issues := CompileSceneDirection(p, sc)
	if len(issues) != 0 {
		t.Fatalf("expected 0 direction issues on canonical fixture, got %v", issues)
	}
	if len(compiled) != 5 {
		t.Fatalf("expected 5 compiled StageScenes, got %d", len(compiled))
	}

	// Verify Shot 4 -> Shot 5 handoff:
	// - ONLY Morris walked in Shot 4; Mr. White stayed stationary at table_standing.
	// - Exactly one owner for prop-paw (char-morris, right_hand) carried into Shot 5.
	// - Camera start of Shot 5 matches Shot 4's closing camera pose (continuous_latent).
	// - Shot 5 preserves full 8.40s = 202 frames (NEVER truncated at 120 frames!).
	sh4 := compiled["ch1-sc1-sh04"]
	sh5 := compiled["ch1-sc1-sh05"]
	if sh4 == nil || sh5 == nil {
		t.Fatalf("missing sh04 or sh05 compiled scene")
	}
	var morris4, white4 *action3d.ActorTrack
	for i := range sh4.Actors {
		switch sh4.Actors[i].CharacterID {
		case "char-morris":
			morris4 = &sh4.Actors[i]
		case "char-mr-white":
			white4 = &sh4.Actors[i]
		}
	}
	if morris4 == nil || white4 == nil {
		t.Fatalf("expected both Morris and Mr. White in sh04")
	}
	if math.Abs(white4.StartPos.X-white4.EndPos.X) > 1e-6 || math.Abs(white4.StartPos.Z-white4.EndPos.Z) > 1e-6 {
		t.Fatalf("Mr. White must stay stationary in sh04, got %+v -> %+v", white4.StartPos, white4.EndPos)
	}
	if white4.Action == "walking" {
		t.Fatalf("Mr. White must not be assigned 'walking' when only Morris enters")
	}
	if morris4.StartPos == morris4.EndPos {
		t.Fatalf("Morris should move from parlour_door to hearth_standing in sh04, got %+v", morris4.StartPos)
	}
	if morris4.PropID != "prop-paw" || morris4.AttachBone != "right_hand" {
		t.Fatalf("expected Morris holding prop-paw in right_hand in sh04, got prop=%q bone=%q", morris4.PropID, morris4.AttachBone)
	}
	if white4.PropID != "" {
		t.Fatalf("expected single owner for prop-paw, but Mr. White also had %q", white4.PropID)
	}

	// Verify Shot 5 camera continuity + prop persistence + >120 frame duration!
	if sh5.Camera.StartPos != sh4.Camera.EndPos {
		t.Fatalf("Shot 5 camera start %+v must match Shot 4 end %+v", sh5.Camera.StartPos, sh4.Camera.EndPos)
	}
	if sh5.Frames <= 120 {
		t.Fatalf("Shot 5 (8.40s @ 24fps) must not be capped at 120 frames, got %d", sh5.Frames)
	}
	if len(sh5.HeroProps) != 1 || sh5.HeroProps[0].OwnerCharacterID != "char-morris" || sh5.HeroProps[0].AttachBone != "right_hand" {
		t.Fatalf("expected prop-paw carried in char-morris right_hand in sh05, got %+v", sh5.HeroProps)
	}

	// Verify Yedp export payload surfaces missing local motion clip warning cleanly without failing.
	yedp := action3d.ExportYedpPayload(sh4, map[string]bool{"idle_seated": true})
	if yedp.Format != "bookstudio-yedp-v1" || len(yedp.Warnings) == 0 {
		t.Fatalf("expected Yedp export warning for missing motion_clip_id, got %+v", yedp)
	}
}

func TestParlourDirectionOrderInvariantAcrossCastReordering(t *testing.T) {
	p1, sc1 := loadParlourDirectionFixture(t)
	c1, issues1 := CompileSceneDirection(p1, sc1)
	if len(issues1) != 0 {
		t.Fatalf("unexpected issues: %v", issues1)
	}

	p2, sc2 := loadParlourDirectionFixture(t)
	// Reverse CharacterIDs order in Shots 1, 2, 4, 5 — seats and positions MUST stay identical!
	for i := range sc2.Shots {
		ids := sc2.Shots[i].CharacterIDs
		for l, r := 0, len(ids)-1; l < r; l, r = l+1, r-1 {
			ids[l], ids[r] = ids[r], ids[l]
		}
	}
	c2, issues2 := CompileSceneDirection(p2, sc2)
	if len(issues2) != 0 {
		t.Fatalf("unexpected issues after cast reorder: %v", issues2)
	}
	for shotID, st1 := range c1 {
		st2 := c2[shotID]
		if len(st1.Actors) != len(st2.Actors) {
			t.Fatalf("%s actor count mismatch", shotID)
		}
		for i := range st1.Actors {
			if st1.Actors[i].CharacterID != st2.Actors[i].CharacterID ||
				st1.Actors[i].StartPos != st2.Actors[i].StartPos ||
				st1.Actors[i].EndPos != st2.Actors[i].EndPos {
				t.Fatalf("%s cast reorder changed blocking: %+v vs %+v", shotID, st1.Actors[i], st2.Actors[i])
			}
		}
	}
}

func TestDirectionValidationRejectsBadReferencesConflictsAndPropTheft(t *testing.T) {
	p, sc := loadParlourDirectionFixture(t)
	// Inject 4 deliberate contract violations:
	// 1. Unknown mark
	sc.Shots[0].Direction.ActorCues[0].FromMark = "nonexistent_mark"
	// 2. Overlapping actor cues on char-mr-white
	sc.Shots[0].Direction.ActorCues[1].StartSec = 1.0
	// 3. Out-of-bounds cue timing
	sc.Shots[1].Direction.ActorCues[0].EndSec = 9.9
	// 4. Impossible prop ownership conflict (Mr. White grabs Morris's paw without handoff)
	sc.Shots[3].Direction.ActorCues[2].PropID = "prop-paw"
	sc.Shots[3].Direction.ActorCues[2].AttachBone = "left_hand"

	_, issues := CompileSceneDirection(p, sc)
	codes := map[string]bool{}
	for _, iss := range issues {
		codes[iss.Code] = true
	}
	for _, want := range []string{"unknown_mark", "overlapping_actor_cues", "cue_out_of_bounds", "prop_ownership_conflict"} {
		if !codes[want] {
			t.Fatalf("expected validation issue %q, got %v", want, issues)
		}
	}
}
