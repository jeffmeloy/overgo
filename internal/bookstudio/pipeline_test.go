package bookstudio

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFullSevenStageDryRunAndRegenerate(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	runner := NewRunner(store)

	cfg := DefaultConfig()
	cfg.DryRun = true
	cfg.VRAMBudgetGB = 24.0 // Colab L4
	book := "Mara waited beneath the sodium lamps as harbor fog swallowed the pier.\n\n\"If the iron boat sails without us, we lose the map,\" Jonah whispered.\n\nThe brass lantern swung once, casting long shadows over the wet planks."

	proj, err := store.Create("Harbor Fog", book, cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}

	if err := runner.RunSync(context.Background(), proj.ID, ""); err != nil {
		t.Fatalf("RunSync: %v", err)
	}

	loaded, err := store.Load(proj.ID)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if loaded.Status != StatusCompleted {
		t.Fatalf("status=%q, want completed", loaded.Status)
	}
	for _, st := range AllStages {
		if loaded.StageStatus[st].Status != StatusCompleted {
			t.Fatalf("stage %s status=%q, want completed", st, loaded.StageStatus[st].Status)
		}
	}
	if len(loaded.Chapters) == 0 || len(loaded.Chapters[0].Scenes[0].Shots) != 3 {
		t.Fatalf("expected 3 planned shots, got %d", countShots(loaded))
	}

	shots := loaded.Chapters[0].Scenes[0].Shots
	// Shot 2 must have received native_latent_tail from Shot 1 AND been flagged by controlling-model
	// StageVideoReview, auto-edited by StageVideoEdit, and re-verified to PASS.
	if shots[1].ContinuationMode != "native_latent_tail" {
		t.Fatalf("shot 2 continuation=%q, want native_latent_tail", shots[1].ContinuationMode)
	}
	if len(shots[1].Attempts) != 2 || shots[1].Attempts[1].Kind != "edit" {
		t.Fatalf("expected shot 2 to have 1 render + 1 edit attempt, got %+v", shots[1].Attempts)
	}
	if shots[1].Review == nil || !shots[1].Review.Pass || shots[1].Review.Round != 2 || shots[1].Review.BeforeScore >= shots[1].Review.AfterScore {
		t.Fatalf("expected shot 2 closed-loop review (round 2 pass with score improvement), got %+v", shots[1].Review)
	}
	if loaded.ReviewSummary == nil || loaded.ReviewSummary.TotalReviewed != 3 || loaded.ReviewSummary.EditedShots != 1 || loaded.ReviewSummary.PassedAfterEdit != 1 {
		t.Fatalf("unexpected project review summary: %+v", loaded.ReviewSummary)
	}
	// Verify continuous-flow handoff, chained 3D Action Director blocking, baked Pose/Depth/Shaded PNGs,
	// and validated 6-section MiniMax H3 Director prompt with <d>[S1, ...] verbatim dialogue.
	if shots[1].EntryState == "" || shots[0].ExitState == "" {
		t.Fatalf("expected continuous-flow EntryState/ExitState handoff between shot 1 and shot 2")
	}
	if shots[0].StageBlocking == nil || shots[1].StageBlocking == nil {
		t.Fatalf("expected 3D StageBlocking on shots")
	}
	if shots[1].StageBlocking.Camera.StartPos != shots[0].StageBlocking.Camera.EndPos {
		t.Fatalf("expected chained camera continuity: shot2 start=%+v, shot1 end=%+v", shots[1].StageBlocking.Camera.StartPos, shots[0].StageBlocking.Camera.EndPos)
	}
	if shots[0].BlockingPasses == nil || shots[0].BlockingPasses.PosePath == "" || shots[0].BlockingPasses.DepthPath == "" {
		t.Fatalf("expected baked 3D Pose/Depth/Shaded passes, got %+v", shots[0].BlockingPasses)
	}
	if shots[0].DirectorValidation == nil || shots[0].DirectorValidation.Status != "PASS" || !strings.Contains(shots[0].DirectorPrompt, "(S1)") || !strings.Contains(shots[0].DirectorPrompt, "<d>[English]") {
		t.Fatalf("expected PASS 6-section H3 Director prompt with <d> tag, got val=%+v prompt=%q", shots[0].DirectorValidation, shots[0].DirectorPrompt)
	}
	if !strings.Contains(shots[0].ReferenceLine, "Picture 1 is ") {
		t.Fatalf("expected reference line on shot 1, got %q", shots[0].ReferenceLine)
	}
	if loaded.CompositePath == "" || loaded.UpscaledPath == "" {
		t.Fatalf("expected composite and upscaled paths, got %q / %q", loaded.CompositePath, loaded.UpscaledPath)
	}

	// Single-shot regenerate must preserve earlier attempts and select the new take.
	updated, err := runner.RegenerateShot(context.Background(), proj.ID, shots[0].ID, "", 9999)
	if err != nil {
		t.Fatalf("RegenerateShot: %v", err)
	}
	s0 := updated.Chapters[0].Scenes[0].Shots[0]
	if len(s0.Attempts) != 2 || s0.SelectedAttemptID != s0.Attempts[1].ID {
		t.Fatalf("expected 2 preserved attempts on shot 1, got %d", len(s0.Attempts))
	}

	// Backup to simulated Drive folder must copy artifacts cleanly.
	backupDir := t.TempDir()
	n, err := store.BackupTo(proj.ID, backupDir)
	if err != nil || n < 5 {
		t.Fatalf("BackupTo: count=%d err=%v", n, err)
	}
	if _, err := os.Stat(filepath.Join(backupDir, proj.ID, "project.json")); err != nil {
		t.Fatalf("backed up project.json missing: %v", err)
	}
}

func TestSplitBookChaptersPreservesMultipleChapters(t *testing.T) {
	manuscript := `Chapter 1: The Harbor
Mara stepped onto the pier.

Jonah checked the compass.

Chapter 2: The Crossing
The iron steamer cleared the fog bank.

Lightning split the horizon.`

	chapters := SplitBookChaptersWithBeatWords(manuscript, 6, 0)
	if len(chapters) != 2 {
		t.Fatalf("got %d chapters, want 2: %+v", len(chapters), chapters)
	}
	if chapters[0].Title != "Chapter 1: The Harbor" || len(chapters[0].Beats) != 2 {
		t.Fatalf("unexpected chapter 1: %+v", chapters[0])
	}
	if chapters[1].Title != "Chapter 2: The Crossing" || len(chapters[1].Beats) != 2 {
		t.Fatalf("unexpected chapter 2: %+v", chapters[1])
	}
}

func TestTheMonkeysPawBuiltInStoryPipeline(t *testing.T) {
	examples := BuiltinExamples()
	if len(examples) < 2 {
		t.Fatalf("expected >=2 built-in Monkey's Paw examples")
	}
	opening := examples[0]
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	runner := NewRunner(store)
	cfg := DefaultConfig()
	cfg.DryRun = true
	proj, err := store.Create(opening.Title, opening.BookText, cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if err := runner.RunSync(context.Background(), proj.ID, ""); err != nil {
		t.Fatalf("RunSync: %v", err)
	}
	loaded, err := store.Load(proj.ID)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if loaded.Status != StatusCompleted || countShots(loaded) != 6 {
		t.Fatalf("status=%q shots=%d (want completed, 6)", loaded.Status, countShots(loaded))
	}
	// Verify honorific character extraction ("Mr. White") and curly-quote dialog extraction.
	foundMrWhite := false
	for _, c := range loaded.Characters {
		if c.Name == "Mr. White" {
			foundMrWhite = true
		}
	}
	if !foundMrWhite {
		t.Fatalf("expected Mr. White in characters, got %+v", loaded.Characters)
	}
	if !strings.Contains(loaded.Chapters[0].Scenes[0].Shots[1].DialogText, "Hark at the wind") {
		t.Fatalf("expected curly-quote dialog extraction on shot 2, got %q", loaded.Chapters[0].Scenes[0].Shots[1].DialogText)
	}

	// Verify full story splits into all 3 parts cleanly.
	fullChapters := SplitBookChaptersWithBeatWords(examples[1].BookText, 20, 0)
	if len(fullChapters) < 3 {
		t.Fatalf("expected >=3 chapters for full Monkey's Paw, got %d", len(fullChapters))
	}
}

func TestRegenerateShotUsesH3DirectorPrompt(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	runner := NewRunner(store)
	cfg := DefaultConfig()
	cfg.DryRun = true
	cfg.VideoEngine = EngineMiniMaxH3Ref2VA
	proj, err := store.Create("Regen H3 Director Test", "Mr. White rose to open the door.", cfg)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	proj.Chapters = []Chapter{{
		ID: "ch1", Index: 1, Title: "Act I",
		Scenes: []Scene{{
			ID: "ch1-sc1", Index: 1, Title: "Parlour",
			Shots: []Shot{{
				ID:             "ch1-sc1-sh04",
				Index:          1,
				VisualPrompt:   "Old fallback prompt",
				DirectorPrompt: "DIRECTED_H3_SIX_SECTION_PROMPT: Eye-level 1902 Victorian parlour lit solely by coal firelight, NO ceiling fixture.",
				TargetSeconds:  8.0,
			}},
		}},
	}}
	if err := store.Save(proj); err != nil {
		t.Fatalf("Save: %v", err)
	}
	updated, err := runner.RegenerateShot(context.Background(), proj.ID, "ch1-sc1-sh04", "", 5555)
	if err != nil {
		t.Fatalf("RegenerateShot: %v", err)
	}
	sh := updated.Chapters[0].Scenes[0].Shots[0]
	if len(sh.Attempts) != 1 {
		t.Fatalf("expected 1 attempt, got %d", len(sh.Attempts))
	}
	if !strings.Contains(sh.Attempts[0].Prompt, "DIRECTED_H3_SIX_SECTION_PROMPT") {
		t.Fatalf("expected RegenerateShot to use sh.DirectorPrompt for MiniMax H3, got %q", sh.Attempts[0].Prompt)
	}
}

func TestHalfClipOverlapAndLongWindowPlan(t *testing.T) {
	cfg := DefaultConfig()
	cfg.VRAMBudgetGB = 24.0
	cfg.Width = 960
	cfg.Height = 544
	cfg.FPS = 24
	cfg.VideoEngine = EngineMiniMaxH3Ref2VA
	cfg.UseSparseAttention = true

	plan := DeriveVRAMPlan(cfg)
	if plan.MaxFramesPerSegment != 362 {
		t.Fatalf("expected L4 sparse H3 MaxFramesPerSegment=362 (15.08s), got %d", plan.MaxFramesPerSegment)
	}
	if plan.ContinuationOverlap != 175 {
		t.Fatalf("expected 50%% half-clip overlap=175 (7.29s on 17k+5 grid), got %d", plan.ContinuationOverlap)
	}
	if got := DeriveHalfClipOverlapFrames(192, 0.50, 175); got != 90 {
		t.Fatalf("DeriveHalfClipOverlapFrames(192, 0.50) = %d, want 90 (3.75s)", got)
	}
	if got := DeriveHalfClipOverlapFrames(294, 0.50, 175); got != 141 {
		t.Fatalf("DeriveHalfClipOverlapFrames(294, 0.50) = %d, want 141 (5.88s)", got)
	}
}
