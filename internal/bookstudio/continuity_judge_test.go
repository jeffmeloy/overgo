package bookstudio

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
)

func TestC3ContinuityJudgeRoutesAndRepairsThreeSeededRegressions(t *testing.T) {
	ctx := context.Background()
	projDir := t.TempDir()
	ledgerPath := filepath.Join(projDir, "failure_ledger.jsonl")

	p := &Project{
		ID: "proj-c3-regression-suite",
		Characters: []CharacterCard{
			{ID: "char-hero", Handle: "@hero", Name: "Hero"},
		},
		Locations: []AssetCard{
			{
				ID:   "loc-hall",
				Kind: "location",
				Name: "Front Hall",
				Constraints: &LocationConstraints{
					SettingKind:        "interior",
					DefaultDoorState:   "closed",
					ExteriorVisibility: "none",
				},
			},
			{
				ID:   "prop-lantern",
				Kind: "prop",
				Name: "Brass Lantern",
				DefaultPropState: &PropPlacementState{
					Placement:               "held_by",
					HolderID:                "char-hero",
					ExclusiveSingleInstance: true,
				},
			},
		},
		Chapters: []Chapter{{
			ID: "ch1",
			Scenes: []Scene{{
				ID:         "sc1",
				LocationID: "loc-hall",
				World: &SceneWorld{
					PeriodRules: "Dark hallway and misty cobblestone street beyond.",
				},
				Shots: []Shot{
					{
						ID:            "sh01-prop-drift",
						Mode:          "t2v",
						CharacterIDs:  []string{"char-hero"},
						PropIDs:       []string{"prop-lantern"},
						VisualPrompt:  "Hero lifts the lantern. <Subject 3> rests clearly in frame.",
						TargetSeconds: 10.0,
					},
					{
						ID:            "sh02-exterior-leak",
						Mode:          "t2v",
						CharacterIDs:  []string{"char-hero"},
						DoorState:     "closed",
						VisualPrompt:  "Hero braces the closed oak door from frame one.",
						TargetSeconds: 10.0,
					},
					{
						ID:            "sh03-dialogue-mismatch",
						Mode:          "continue",
						CharacterIDs:  []string{"char-hero"},
						DialogText:    "Do not open that door until sunrise.",
						TargetSeconds: 8.0,
					},
					{
						ID:            "sh04-unrecoverable",
						Mode:          "t2v",
						CharacterIDs:  []string{"char-hero"},
						DialogText:    "Hold the line!",
						TargetSeconds: 8.0,
					},
				},
			}},
		}},
	}
	sc := &p.Chapters[0].Scenes[0]

	// Regression 1: Prop state drift (held prop + "rests clearly in frame") -> script_lint_fix
	rep1, led1, err := RunBoundedRepairLoop(ctx, p, sc, &sc.Shots[0], projDir, ledgerPath,
		JudgeProbes{},
		RepairHandlers{
			ApplyScriptFix: func(_ context.Context, _ *Project, sc *Scene, sh *Shot, _ JudgeFinding) error {
				sh.VisualPrompt = strings.ReplaceAll(sh.VisualPrompt, "<Subject 3> rests clearly in frame.", "The single Brass Lantern appearing in this shot is <Subject 3>.")
				sc.World.PeriodRules = "Dark interior hallway at midnight."
				return nil
			},
		},
	)
	if err != nil || !rep1.Pass || len(led1) != 1 || led1[0].RepairAction != RepairActionScriptLintFix || !led1[0].Resolved {
		t.Fatalf("Regression 1 (prop state drift) failed: rep=%+v led=%+v err=%v", rep1, led1, err)
	}

	// Regression 2: Frame-1 exterior leak (door ajar at t=0.0s) -> fix_frame -> passes on retry 1
	doorFixed := false
	rep2, led2, err := RunBoundedRepairLoop(ctx, p, sc, &sc.Shots[1], projDir, ledgerPath,
		JudgeProbes{
			CheckBoundary: func(_ context.Context, _ *Project, _ *Scene, _ *Shot, _ AssembledShotRefs) ([]JudgeFinding, error) {
				if !doorFixed {
					return []JudgeFinding{{
						Axis:        "boundary_transition_integrity",
						Code:        "exterior_leak_frame1_door_ajar",
						Severity:    "error",
						DefectClass: DefectClassRender,
						TimeSec:     0.0,
						Detail:      "Frame 1 shows open doorway leaking exterior street despite door_state=closed",
						Score:       0.15,
					}}, nil
				}
				return nil, nil
			},
		},
		RepairHandlers{
			RunFixShotFrame: func(_ context.Context, _ *Project, _ *Scene, _ *Shot, _ float64, _ JudgeFinding) error {
				doorFixed = true
				return nil
			},
		},
	)
	if err != nil || !rep2.Pass || len(led2) != 1 || led2[0].RepairAction != RepairActionFixFrame || !led2[0].Resolved {
		t.Fatalf("Regression 2 (exterior leak) failed: rep=%+v led=%+v err=%v", rep2, led2, err)
	}

	// Regression 3: Dialogue mismatch (garbled ASR) -> range_repair -> passes on retry 1
	dialogueFixed := false
	rep3, led3, err := RunBoundedRepairLoop(ctx, p, sc, &sc.Shots[2], projDir, ledgerPath,
		JudgeProbes{
			TranscribeASR: func(_ context.Context, _ *Project, _ *Scene, _ *Shot) (string, error) {
				if !dialogueFixed {
					return "blurgle static whisper", nil
				}
				return "Do not open that door until sunrise.", nil
			},
		},
		RepairHandlers{
			RunRangeRepair: func(_ context.Context, _ *Project, _ *Scene, _ *Shot, _, _ float64, _ JudgeFinding) error {
				dialogueFixed = true
				return nil
			},
		},
	)
	if err != nil || !rep3.Pass || len(led3) != 1 || led3[0].RepairAction != RepairActionRangeRepair || !led3[0].Resolved {
		t.Fatalf("Regression 3 (dialogue mismatch) failed: rep=%+v led=%+v err=%v", rep3, led3, err)
	}

	// Bounded retry cap test: unrecoverable dialogue mismatch must stop at MaxAutomatedRepairRetries (2) -> human_handoff!
	rep4, led4, err := RunBoundedRepairLoop(ctx, p, sc, &sc.Shots[3], projDir, ledgerPath,
		JudgeProbes{
			TranscribeASR: func(_ context.Context, _ *Project, _ *Scene, _ *Shot) (string, error) {
				return "unintelligible noise", nil
			},
		},
		RepairHandlers{
			RunRangeRepair: func(_ context.Context, _ *Project, _ *Scene, _ *Shot, _, _ float64, _ JudgeFinding) error {
				return nil
			},
		},
	)
	if err != nil || rep4.Pass || rep4.RoutedAction != RepairActionHumanHandoff || sc.Shots[3].RepairCount != MaxAutomatedRepairRetries {
		t.Fatalf("expected bounded retry cap to escalate to human_handoff after %d retries, got rep=%+v count=%d err=%v",
			MaxAutomatedRepairRetries, rep4, sc.Shots[3].RepairCount, err)
	}
	if len(led4) != MaxAutomatedRepairRetries+1 {
		t.Fatalf("expected %d ledger records (2 attempts + 1 handoff), got %d", MaxAutomatedRepairRetries+1, len(led4))
	}

	// Verify persistent JSONL Failure Ledger + graduation of recurring defects
	allEntries, err := LoadFailureLedger(ledgerPath)
	if err != nil {
		t.Fatalf("LoadFailureLedger: %v", err)
	}
	if len(allEntries) < 6 {
		t.Fatalf("expected >= 6 ledger entries, got %d", len(allEntries))
	}
	graduated := GraduateRecurringDefects(allEntries, 2)
	foundDM := false
	for _, code := range graduated {
		if code == "dialogue_mismatch" {
			foundDM = true
		}
	}
	if !foundDM {
		t.Fatalf("expected dialogue_mismatch to graduate as recurring defect, got %v", graduated)
	}
}
