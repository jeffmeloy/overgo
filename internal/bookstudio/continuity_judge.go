package bookstudio

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// MaxAutomatedRepairRetries caps C3 automated repair loops per shot before escalating to human handoff.
const MaxAutomatedRepairRetries = 2

// DefectClass categorizes the root cause of a continuity failure for deterministic routing.
type DefectClass string

const (
	DefectClassScript DefectClass = "script_defect"
	DefectClassAsset  DefectClass = "asset_defect"
	DefectClassRender DefectClass = "render_defect"
)

// RepairAction is the concrete remediation emitted by the C3 defect router.
type RepairAction string

const (
	RepairActionNone          RepairAction = "none"
	RepairActionScriptLintFix RepairAction = "script_lint_fix"
	RepairActionCardRegen     RepairAction = "card_regen"
	RepairActionFixFrame      RepairAction = "fix_frame"
	RepairActionRangeRepair   RepairAction = "range_repair"
	RepairActionHumanHandoff  RepairAction = "human_handoff"
)

// JudgeFinding records one structured issue observed on one of the 4 C3 verification axes.
type JudgeFinding struct {
	Axis        string       `json:"axis"`         // "identity_prop_set_fidelity", "boundary_transition_integrity", "dialogue_parity"
	Code        string       `json:"code"`         // e.g. "prop_state_drift", "exterior_leak_frame1", "dialogue_mismatch", "card_identity_mismatch"
	Severity    string       `json:"severity"`     // "error" or "warn"
	DefectClass DefectClass  `json:"defect_class"` // script_defect | asset_defect | render_defect
	Action      RepairAction `json:"action"`
	TimeSec     float64      `json:"time_sec,omitempty"`
	RangeInSec  float64      `json:"range_in_sec,omitempty"`
	RangeOutSec float64      `json:"range_out_sec,omitempty"`
	CardID      string       `json:"card_id,omitempty"`
	Detail      string       `json:"detail"`
	Score       float64      `json:"score"` // 0.0 (severe fail) .. 1.0 (perfect)
}

// ShotJudgeReport aggregates the 4-axis C3 continuity evaluation for a single shot.
type ShotJudgeReport struct {
	ShotID          string         `json:"shot_id"`
	Pass            bool           `json:"pass"`
	OverallScore    float64        `json:"overall_score"`
	FidelityScore   float64        `json:"fidelity_score"`
	BoundaryScore   float64        `json:"boundary_score"`
	DialogueScore   float64        `json:"dialogue_score"`
	PrimaryDefect   DefectClass    `json:"primary_defect,omitempty"`
	RoutedAction    RepairAction   `json:"routed_action"`
	Findings        []JudgeFinding `json:"findings,omitempty"`
	ASRTranscript   string         `json:"asr_transcript,omitempty"`
	DialogueMatch   float64        `json:"dialogue_match"`
	RepairAttempted int            `json:"repair_attempted"`
}

// FailureLedgerEntry is one durable JSONL record of a failure, classification, repair action,
// and before/after score so recurring defects graduate into pre-render lints.
type FailureLedgerEntry struct {
	Timestamp    time.Time    `json:"timestamp"`
	ProjectID    string       `json:"project_id"`
	ShotID       string       `json:"shot_id"`
	Axis         string       `json:"axis"`
	DefectClass  DefectClass  `json:"defect_class"`
	DefectCode   string       `json:"defect_code"`
	Detail       string       `json:"detail"`
	RepairAction RepairAction `json:"repair_action"`
	Attempt      int          `json:"attempt"`
	ScoreBefore  float64      `json:"score_before"`
	ScoreAfter   float64      `json:"score_after"`
	Resolved     bool         `json:"resolved"`
}

// JudgeProbes decouples the 4-axis continuity judge from live VLM/ASR endpoints so both
// live Colab/Overgo checks and deterministic unit tests share the exact same evaluation & routing engine.
type JudgeProbes struct {
	CheckFidelity func(ctx context.Context, p *Project, sc *Scene, sh *Shot, refs AssembledShotRefs) ([]JudgeFinding, error)
	CheckBoundary func(ctx context.Context, p *Project, sc *Scene, sh *Shot, refs AssembledShotRefs) ([]JudgeFinding, error)
	TranscribeASR func(ctx context.Context, p *Project, sc *Scene, sh *Shot) (string, error)
}

// RepairHandlers executes the routed C3 remediation for script_defect, asset_defect, or render_defect.
type RepairHandlers struct {
	ApplyScriptFix   func(ctx context.Context, p *Project, sc *Scene, sh *Shot, f JudgeFinding) error
	RegenerateCard   func(ctx context.Context, p *Project, cardID string, f JudgeFinding) error
	RunFixShotFrame  func(ctx context.Context, p *Project, sc *Scene, sh *Shot, timeSec float64, f JudgeFinding) error
	RunRangeRepair   func(ctx context.Context, p *Project, sc *Scene, sh *Shot, inSec, outSec float64, f JudgeFinding) error
}

// RouteDefectFinding deterministically maps a finding code/axis + retry budget into a DefectClass
// and RepairAction. Once retryCount >= MaxAutomatedRepairRetries, render repairs escalate to human_handoff.
func RouteDefectFinding(f JudgeFinding, retryCount int) (DefectClass, RepairAction) {
	code := strings.ToLower(strings.TrimSpace(f.Code))
	class := f.DefectClass
	if class == "" {
		switch {
		case strings.Contains(code, "card_") || strings.Contains(code, "asset_") || strings.Contains(code, "identity_card"):
			class = DefectClassAsset
		case strings.Contains(code, "exterior_leak_prompt") || strings.Contains(code, "period_rules") || strings.Contains(code, "resting_conflict") || strings.Contains(code, "script_"):
			class = DefectClassScript
		default:
			class = DefectClassRender
		}
	}
	if retryCount >= MaxAutomatedRepairRetries {
		return class, RepairActionHumanHandoff
	}
	switch class {
	case DefectClassScript:
		return class, RepairActionScriptLintFix
	case DefectClassAsset:
		return class, RepairActionCardRegen
	default:
		if strings.Contains(code, "frame1") || strings.Contains(code, "opening_") || strings.Contains(code, "door_ajar") || (f.TimeSec >= 0 && f.RangeOutSec <= f.RangeInSec && strings.Contains(code, "frame")) {
			return class, RepairActionFixFrame
		}
		return class, RepairActionRangeRepair
	}
}

// ComputeDialogueTokenParity computes normalized token overlap [0.0..1.0] between expected
// screenplay dialogue and an ASR transcript.
func ComputeDialogueTokenParity(expected, transcript string) float64 {
	expTokens := normalizeSpeechTokens(expected)
	if len(expTokens) == 0 {
		if len(normalizeSpeechTokens(transcript)) == 0 {
			return 1.0
		}
		// Silent shot containing unexpected spoken words fails parity!
		return 0.0
	}
	gotTokens := normalizeSpeechTokens(transcript)
	if len(gotTokens) == 0 {
		return 0.0
	}
	gotCount := make(map[string]int, len(gotTokens))
	for _, tok := range gotTokens {
		gotCount[tok]++
	}
	matched := 0
	for _, tok := range expTokens {
		if gotCount[tok] > 0 {
			matched++
			gotCount[tok]--
		}
	}
	return round2(float64(matched) / float64(len(expTokens)))
}

func normalizeSpeechTokens(s string) []string {
	var b strings.Builder
	for _, r := range strings.ToLower(s) {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
		} else {
			b.WriteByte(' ')
		}
	}
	return strings.Fields(b.String())
}

func expectedShotDialogue(sh *Shot) string {
	if sh == nil {
		return ""
	}
	var parts []string
	if len(sh.PerformanceBeats) > 0 {
		for _, pb := range sh.PerformanceBeats {
			if s := strings.TrimSpace(pb.Dialog); s != "" {
				parts = append(parts, s)
			}
		}
	}
	if len(parts) == 0 && len(sh.DialogueTurns) > 0 {
		for _, dt := range sh.DialogueTurns {
			if s := strings.TrimSpace(dt.Line); s != "" {
				parts = append(parts, s)
			}
		}
	}
	if len(parts) == 0 && strings.TrimSpace(sh.DialogText) != "" {
		parts = append(parts, strings.TrimSpace(sh.DialogText))
	}
	return strings.Join(parts, " ")
}

// JudgeShotContinuity evaluates one rendered shot across all 4 C3 axes:
//  1. identity_prop_set_fidelity (VLM card comparison + schema lint check),
//  2. boundary_transition_integrity (frame-1 door/cut state, 5f seam, closed-lip voice isolation),
//  3. dialogue_parity (ASR transcript vs screenplay lines),
//  4. defect_routing (maps primary defect into script_lint_fix / card_regen / fix_frame / range_repair / human_handoff).
func JudgeShotContinuity(ctx context.Context, p *Project, sc *Scene, sh *Shot, projectDir string, probes JudgeProbes) (ShotJudgeReport, error) {
	refs, err := AssembleShotReferences(p, sc, sh, projectDir, "", 9)
	if err != nil {
		return ShotJudgeReport{}, err
	}
	rep := ShotJudgeReport{
		ShotID:          sh.ID,
		Pass:            true,
		FidelityScore:   1.0,
		BoundaryScore:   1.0,
		DialogueScore:   1.0,
		DialogueMatch:   1.0,
		RoutedAction:    RepairActionNone,
		RepairAttempted: sh.RepairCount,
	}

	// Schema-level static checks first (catches script_defect leaks immediately).
	for _, iss := range LintSchemaContinuityRules(p) {
		if iss.ShotID != sh.ID {
			continue
		}
		if iss.Severity == "error" {
			axis := "boundary_transition_integrity"
			if iss.Code == "held_prop_resting_conflict" {
				axis = "identity_prop_set_fidelity"
			}
			f := JudgeFinding{
				Axis:        axis,
				Code:        iss.Code,
				Severity:    "error",
				DefectClass: DefectClassScript,
				Detail:      iss.Detail,
				Score:       0.2,
			}
			f.DefectClass, f.Action = RouteDefectFinding(f, sh.RepairCount)
			rep.Findings = append(rep.Findings, f)
		}
	}

	// Axis 1: Identity / prop / set fidelity probe
	if probes.CheckFidelity != nil {
		fs, err := probes.CheckFidelity(ctx, p, sc, sh, refs)
		if err != nil {
			return rep, fmt.Errorf("fidelity probe %s: %w", sh.ID, err)
		}
		for _, f := range fs {
			if f.Axis == "" {
				f.Axis = "identity_prop_set_fidelity"
			}
			f.DefectClass, f.Action = RouteDefectFinding(f, sh.RepairCount)
			rep.Findings = append(rep.Findings, f)
		}
	}

	// Axis 2: Boundary & transition integrity probe
	if probes.CheckBoundary != nil {
		bs, err := probes.CheckBoundary(ctx, p, sc, sh, refs)
		if err != nil {
			return rep, fmt.Errorf("boundary probe %s: %w", sh.ID, err)
		}
		for _, f := range bs {
			if f.Axis == "" {
				f.Axis = "boundary_transition_integrity"
			}
			f.DefectClass, f.Action = RouteDefectFinding(f, sh.RepairCount)
			rep.Findings = append(rep.Findings, f)
		}
	}

	// Axis 3: Dialogue parity (ASR vs screenplay lines)
	if probes.TranscribeASR != nil {
		tx, err := probes.TranscribeASR(ctx, p, sc, sh)
		if err != nil {
			return rep, fmt.Errorf("asr probe %s: %w", sh.ID, err)
		}
		rep.ASRTranscript = strings.TrimSpace(tx)
		expected := expectedShotDialogue(sh)
		parity := ComputeDialogueTokenParity(expected, rep.ASRTranscript)
		rep.DialogueMatch = parity
		rep.DialogueScore = parity
		if expected != "" && parity < 0.72 {
			f := JudgeFinding{
				Axis:        "dialogue_parity",
				Code:        "dialogue_mismatch",
				Severity:    "error",
				DefectClass: DefectClassRender,
				RangeInSec:  0,
				RangeOutSec: math.Max(2.0, sh.TargetSeconds),
				Detail:      fmt.Sprintf("ASR dialogue parity %.2f below 0.72 threshold (expected %q, heard %q)", parity, expected, rep.ASRTranscript),
				Score:       parity,
			}
			f.DefectClass, f.Action = RouteDefectFinding(f, sh.RepairCount)
			rep.Findings = append(rep.Findings, f)
		} else if expected == "" && len(normalizeSpeechTokens(rep.ASRTranscript)) >= 2 {
			f := JudgeFinding{
				Axis:        "dialogue_parity",
				Code:        "unexpected_speech_in_silent_shot",
				Severity:    "error",
				DefectClass: DefectClassRender,
				RangeInSec:  0,
				RangeOutSec: math.Max(2.0, sh.TargetSeconds),
				Detail:      fmt.Sprintf("silent shot contains unexpected speech %q", rep.ASRTranscript),
				Score:       0.1,
			}
			f.DefectClass, f.Action = RouteDefectFinding(f, sh.RepairCount)
			rep.Findings = append(rep.Findings, f)
		}
	}

	// Compute axis scores & route highest-priority error finding.
	var primary *JudgeFinding
	for i := range rep.Findings {
		f := &rep.Findings[i]
		switch f.Axis {
		case "identity_prop_set_fidelity":
			if f.Score < rep.FidelityScore {
				rep.FidelityScore = f.Score
			}
		case "boundary_transition_integrity":
			if f.Score < rep.BoundaryScore {
				rep.BoundaryScore = f.Score
			}
		case "dialogue_parity":
			if f.Score < rep.DialogueScore {
				rep.DialogueScore = f.Score
			}
		}
		if f.Severity == "error" {
			rep.Pass = false
			if primary == nil || f.Score < primary.Score {
				primary = f
			}
		}
	}
	rep.OverallScore = round2((rep.FidelityScore + rep.BoundaryScore + rep.DialogueScore) / 3.0)
	if primary != nil {
		rep.PrimaryDefect = primary.DefectClass
		rep.RoutedAction = primary.Action
	}
	return rep, nil
}

// RunBoundedRepairLoop runs the C3 4-axis judge + routed repair loop on a shot, capped at
// MaxAutomatedRepairRetries (2) before escalating cleanly to human_handoff, and records every
// failure, repair action, and before/after score to ledgerPath (JSONL).
func RunBoundedRepairLoop(ctx context.Context, p *Project, sc *Scene, sh *Shot, projectDir, ledgerPath string, probes JudgeProbes, handlers RepairHandlers) (ShotJudgeReport, []FailureLedgerEntry, error) {
	var ledger []FailureLedgerEntry
	rep, err := JudgeShotContinuity(ctx, p, sc, sh, projectDir, probes)
	if err != nil || rep.Pass {
		return rep, ledger, err
	}

	for !rep.Pass {
		var primary JudgeFinding
		for _, f := range rep.Findings {
			if f.Severity == "error" {
				primary = f
				break
			}
		}
		scoreBefore := rep.OverallScore
		action := rep.RoutedAction

		if action == RepairActionHumanHandoff || sh.RepairCount >= MaxAutomatedRepairRetries {
			entry := FailureLedgerEntry{
				Timestamp:    time.Now().UTC(),
				ProjectID:    p.ID,
				ShotID:       sh.ID,
				Axis:         primary.Axis,
				DefectClass:  primary.DefectClass,
				DefectCode:   primary.Code,
				Detail:       primary.Detail,
				RepairAction: RepairActionHumanHandoff,
				Attempt:      sh.RepairCount,
				ScoreBefore:  scoreBefore,
				ScoreAfter:   scoreBefore,
				Resolved:     false,
			}
			ledger = append(ledger, entry)
			if ledgerPath != "" {
				_ = AppendFailureLedger(ledgerPath, entry)
			}
			rep.RoutedAction = RepairActionHumanHandoff
			return rep, ledger, nil
		}

		sh.RepairCount++
		var repairErr error
		switch action {
		case RepairActionScriptLintFix:
			if handlers.ApplyScriptFix != nil {
				repairErr = handlers.ApplyScriptFix(ctx, p, sc, sh, primary)
			}
		case RepairActionCardRegen:
			if handlers.RegenerateCard != nil {
				repairErr = handlers.RegenerateCard(ctx, p, primary.CardID, primary)
			}
		case RepairActionFixFrame:
			if handlers.RunFixShotFrame != nil {
				repairErr = handlers.RunFixShotFrame(ctx, p, sc, sh, primary.TimeSec, primary)
			}
		case RepairActionRangeRepair:
			if handlers.RunRangeRepair != nil {
				repairErr = handlers.RunRangeRepair(ctx, p, sc, sh, primary.RangeInSec, primary.RangeOutSec, primary)
			}
		}
		if repairErr != nil {
			return rep, ledger, fmt.Errorf("execute %s on %s: %w", action, sh.ID, repairErr)
		}

		nextRep, err := JudgeShotContinuity(ctx, p, sc, sh, projectDir, probes)
		if err != nil {
			return rep, ledger, err
		}
		entry := FailureLedgerEntry{
			Timestamp:    time.Now().UTC(),
			ProjectID:    p.ID,
			ShotID:       sh.ID,
			Axis:         primary.Axis,
			DefectClass:  primary.DefectClass,
			DefectCode:   primary.Code,
			Detail:       primary.Detail,
			RepairAction: action,
			Attempt:      sh.RepairCount,
			ScoreBefore:  scoreBefore,
			ScoreAfter:   nextRep.OverallScore,
			Resolved:     nextRep.Pass,
		}
		ledger = append(ledger, entry)
		if ledgerPath != "" {
			_ = AppendFailureLedger(ledgerPath, entry)
		}
		rep = nextRep
	}
	return rep, ledger, nil
}

// AppendFailureLedger appends one JSONL entry to the project's persistent failure ledger.
func AppendFailureLedger(ledgerPath string, entry FailureLedgerEntry) error {
	if err := os.MkdirAll(filepath.Dir(ledgerPath), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(ledgerPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	raw, err := json.Marshal(entry)
	if err != nil {
		return err
	}
	_, err = f.Write(append(raw, '\n'))
	return err
}

// LoadFailureLedger reads all JSONL entries from a failure ledger file.
func LoadFailureLedger(ledgerPath string) ([]FailureLedgerEntry, error) {
	f, err := os.Open(ledgerPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []FailureLedgerEntry
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var e FailureLedgerEntry
		if err := json.Unmarshal([]byte(line), &e); err == nil {
			out = append(out, e)
		}
	}
	return out, sc.Err()
}

// GraduateRecurringDefects returns sorted defect codes appearing >= minCount times in the
// failure ledger so recurring production failure classes graduate into pre-render lints.
func GraduateRecurringDefects(entries []FailureLedgerEntry, minCount int) []string {
	if minCount <= 0 {
		minCount = 2
	}
	counts := map[string]int{}
	for _, e := range entries {
		code := strings.TrimSpace(e.DefectCode)
		if code != "" {
			counts[code]++
		}
	}
	var out []string
	for code, n := range counts {
		if n >= minCount {
			out = append(out, code)
		}
	}
	sort.Strings(out)
	return out
}
