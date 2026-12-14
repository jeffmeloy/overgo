package bookstudio

import (
	"context"
	"path/filepath"
	"testing"
)

func TestOvergoDBRecordStoreExactShotStalenessAndZeroRerenderUndo(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()

	// 1. Create a legacy JSON project and migrate it into OvergoDB records.
	legacyStore, err := NewStore(filepath.Join(tmp, "legacy"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	p, err := legacyStore.Create("The Monkey's Paw — OvergoDB", "W.W. Jacobs", cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	p.Characters = []CharacterCard{{ID: "c1", Name: "Mr. White", Handle: "@mr_white"}}
	p.Locations = []AssetCard{{ID: "l1", Name: "Parlour", Handle: "@parlour"}}
	p.Chapters = []Chapter{{
		ID: "ch1", Index: 1, Title: "Act I",
		Scenes: []Scene{{
			ID: "ch1-sc1", LocationID: "l1",
			Shots: []Shot{
				{ID: "ch1-sc1-sh01", Mode: "t2v", TargetSeconds: 6.0, CharacterIDs: []string{"c1"}, SpeakerID: "c1", VisualPrompt: "@mr_white in @parlour", DialogText: "Hark at the wind!"},
				{ID: "ch1-sc1-sh02", Mode: "continue", ParentShotID: "ch1-sc1-sh01", TransitionIn: "continuous_latent", TargetSeconds: 6.0, CharacterIDs: []string{"c1"}, SpeakerID: "c1", VisualPrompt: "@mr_white listens in @parlour", DialogText: "It is a wild night."},
			},
		}},
	}}
	if err := legacyStore.Save(p); err != nil {
		t.Fatalf("legacy Save: %v", err)
	}

	recStore, err := OpenRecordStore(filepath.Join(tmp, "overgodb"))
	if err != nil {
		t.Fatalf("OpenRecordStore: %v", err)
	}
	defer recStore.Close()

	legacyPath := filepath.Join(legacyStore.ProjectDir(p.ID), "project.json")
	r1, err := recStore.MigrateLegacyJSONProject(ctx, legacyPath)
	if err != nil {
		t.Fatalf("MigrateLegacyJSONProject: %v", err)
	}
	if !r1.SnapshotID.Valid() || len(r1.ShotSpecID) != 2 {
		t.Fatalf("expected valid snapshot and 2 shot specs, got %+v", r1)
	}

	// 2. Edit ONE dialogue line on sh01 and re-commit: ONLY sh01's ShotSpecID must change;
	// sh02's ShotSpecID must stay byte-identical (content-addressed reuse).
	loaded, snap1, err := recStore.LoadProject(ctx, p.ID)
	if err != nil {
		t.Fatalf("LoadProject: %v", err)
	}
	if snap1 != r1.SnapshotID {
		t.Fatalf("alias mismatch: got %s want %s", snap1, r1.SnapshotID)
	}
	loaded.Revision++
	loaded.Chapters[0].Scenes[0].Shots[0].DialogText = "Hark at the bitter wind tonight!"
	r2, err := recStore.CommitProject(ctx, loaded)
	if err != nil {
		t.Fatalf("CommitProject v2: %v", err)
	}
	if r2.ShotSpecID["ch1-sc1-sh01"] == r1.ShotSpecID["ch1-sc1-sh01"] {
		t.Fatalf("expected sh01 ShotSpecID to change after dialogue edit")
	}
	if r2.ShotSpecID["ch1-sc1-sh02"] != r1.ShotSpecID["ch1-sc1-sh02"] {
		t.Fatalf("expected untouched sh02 ShotSpecID to remain identical: %s vs %s", r2.ShotSpecID["ch1-sc1-sh02"], r1.ShotSpecID["ch1-sc1-sh02"])
	}

	// 3. Undo via RestoreSnapshot restores v1 with zero re-render.
	restored, err := recStore.RestoreSnapshot(ctx, p.ID, r1.SnapshotID)
	if err != nil {
		t.Fatalf("RestoreSnapshot: %v", err)
	}
	if restored.Chapters[0].Scenes[0].Shots[0].DialogText != "Hark at the wind!" {
		t.Fatalf("expected original sh01 dialogue after undo, got %q", restored.Chapters[0].Scenes[0].Shots[0].DialogText)
	}
	_, curSnap, err := recStore.LoadProject(ctx, p.ID)
	if err != nil || curSnap != r1.SnapshotID {
		t.Fatalf("expected alias restored to %s, got %s (err=%v)", r1.SnapshotID, curSnap, err)
	}
}
