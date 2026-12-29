//go:build modeltest

package main

import (
	"bytes"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/gitauthority"
	"overgo/internal/tensorstats"
	"overgo/internal/testcheck"
)

// Bind only the 24 spent wave-one ranks to their original tests. The
// judge reads the adjacent revision. The model sees the base and the
// tests made readable by the search protocol.
func editRepairs(t *testing.T, root string) ([]panelRepair, presenceProtocol) {
	t.Helper()
	ctx := t.Context()
	panel := testcheck.Must(frozenPanel())(t)
	p := testcheck.Must(heldSearch())(t).Run.Protocol
	if panel.Wave != 1 || p.Information != panel.Shows || p.Wall != panel.Budget {
		t.Fatal("changed repair conditions")
	}
	history := strings.Fields(string(testcheck.Must(gitauthority.Query(ctx, root, "rev-list", "--first-parent", "HEAD"))(t)))
	var ranks []panelRepair
	var solutions []string
	for _, r := range panel.Repairs {
		if r.Exposure != exposureSpent {
			continue
		}
		c := *r.Case
		index := slices.Index(history, c.Base)
		if index <= 0 {
			t.Fatal("missing repair", r.Rank)
		}
		c.solution = history[index-1]
		solutions = append(solutions, c.solution)
		c.Paths = nil
		c = testcheck.Must(repairFiles(ctx, root, c))(t)
		if !slices.Equal(c.Paths, r.Case.Paths) {
			t.Fatal("changed paths", r.Rank)
		}
		r.Case = &c
		ranks = append(ranks, r)
	}
	digest := testcheck.Must(artifact.JSONID(artifact.KindEvidence, solutions))(t)
	t.Logf("spent %d solutions %s %s", len(ranks), digest, evaluation.SignPower(len(ranks)).WinDesign())
	if len(ranks) != 24 || digest.DigestHex() != "93d54e4c2beec3b6cd444ddaec4018e3b1629b695949cac14528d72074108cc4" {
		t.Fatal("changed development repairs")
	}
	return ranks, p
}

var editNames = [3]string{"release", "zero", "shuffled"}
var editSignatures = [3]string{
	"b4bf0a5190ba293f1ccd5eeeaee4d845a61e4eef90af3d7d4a39357421049f90",
	strings.Repeat("0", 64),
	"78d923e35c065cee9e07a3cbda782f19ff4c9b0d2bc4a3b47d6efe1bab9ce0a7",
}

type editRecord struct {
	Rank           int
	Arm, Signature string
	Protocol       artifact.ID
	Started        time.Time
	Attempt        presenceAttempt
	Audit          *auditedSolve
}

func TestStateEditOnTheRepairPanel(t *testing.T) {
	root := testcheck.Must(gitauthority.RepositoryRoot(t.Context(), "../.."))(t)
	ranks, original := editRepairs(t, root)
	manuals := testcheck.Must(agenttool.RepairManuals())(t)
	base, _, err := freezeSourcePresence(manuals, original.Wall)
	testcheck.NoError(t, err)
	base, _, err = base.informed(original.Information)
	testcheck.NoError(t, err)
	if !original.identical(base) {
		t.Fatal("changed panel worker")
	}
	var plan searchPlan
	for _, r := range ranks {
		plan.cases = append(plan.cases, *r.Case)
		plan.streams = append(plan.streams, r.Streams)
		plan.exposures = append(plan.exposures, r.Exposure)
	}
	p := testcheck.Must(plan.bind(base, searchRule))(t)
	protocol := testcheck.Must(artifact.JSONID(artifact.KindProfile, p))(t)
	t.Logf("protocol=%s", protocol)
	if protocol.DigestHex() != "338da78d5df6574b7d8a710e1089761f240abe00ac5c2661663a9e8cadfc8370" {
		t.Fatal("changed comparison protocol")
	}
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "lptune")
	// Keep the experimental worker with its evidence. The tree repair
	// calibration pins the ordinary worker's complete source.
	recorder := testcheck.Must(os.ReadFile(filepath.Join(dir, "recorder.patch")))(t)
	if artifact.SHA256Hex(recorder) != "942d58f1b7d0b5d8d485a3e6f198fc83376870b24c679bc573b4e84efae6ab95" {
		t.Fatal("changed state edit recorder")
	}
	raw := testcheck.Must(os.ReadFile(filepath.Join(dir, "panel.jsonl")))(t)
	if artifact.SHA256Hex(raw) != "c188e2ec17e770540ccfd2b0266160245e74c2a8f37ee7f2a8dde13de4f15cb3" {
		t.Fatal("changed state edit capture")
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	var reports [3]presenceReading
	var audits [3]solveAudit
	var auditWall [3]time.Duration
	var withdrawn, timeout [3]int
	for i := range reports {
		reports[i] = presenceReading{Cases: plan.cases, Protocol: p}
	}
	for index, r := range ranks {
		for k := range reports {
			arm := (index + k) % len(reports)
			var row editRecord
			testcheck.NoError(t, decoder.Decode(&row))
			a := row.Attempt
			if row.Rank != r.Rank || row.Arm != editNames[arm] || row.Signature != editSignatures[arm] || row.Protocol != protocol || row.Started.IsZero() || a.Base != r.Case.Base || !slices.Equal(a.Undo, r.Undo) || !slices.Equal(a.PositiveStreams, r.Streams) || (row.Audit != nil) != (a.Outcome == "verified") {
				t.Fatal("wrong task or comparison", r.Rank, arm)
			}
			report := &reports[arm]
			if index == 0 {
				report.Started = row.Started
			}
			report.Attempts = append(report.Attempts, a)
			report.CardWall += a.Wall
			if a.Outcome == "wall limit" {
				timeout[arm]++
			}
			if audit := row.Audit; audit != nil {
				auditWall[arm] += audit.Wall
				audits[arm].Solves = append(audits[arm].Solves, *audit)
				report.Solved++
				if len(audit.Broke) != 0 {
					withdrawn[arm]++
				}
			}
		}
	}
	if decoder.Decode(new(editRecord)) != io.EOF {
		t.Fatal("extra attempts")
	}
	for i := range reports {
		reports[i].finishThrough(len(ranks))
		testcheck.NoError(t, reports[i].verify(p))
		testcheck.NoError(t, audits[i].checkPrefix(reports[i]))
		t.Logf("%s verified=%d withdrawn=%d wall limits=%d attempt wall=%v audit wall=%v", editNames[i], reports[i].Solved, withdrawn[i], timeout[i], reports[i].CardWall, auditWall[i])
	}
	if timeout != [3]int{7, 8, 4} || withdrawn != [3]int{2, 2, 3} {
		t.Fatal("changed failures or withdrawals", timeout, withdrawn)
	}
	qualified := true
	for arm := 1; arm < len(reports); arm++ {
		readings := testcheck.Must(repairArmReadings(reports[arm], reports[0], audits[arm], audits[0], plan.exposures))(t)
		if len(readings) != 1 || readings[0].Exposure != exposureSpent {
			t.Fatal("wrong exposure")
		}
		result := readings[0]
		saved := make([]int64, len(ranks))
		for i := range ranks {
			for _, turn := range reports[arm].Attempts[i].Turns {
				saved[i] += int64(turn.OutputTokens)
			}
			for _, turn := range reports[0].Attempts[i].Turns {
				saved[i] -= int64(turn.OutputTokens)
			}
		}
		tail := tensorstats.GroupedSignTail(saved)
		t.Logf("release vs %s token tail=%.9g %s", editNames[arm], tail, testcheck.Must(json.Marshal(result))(t))
		qualified = qualified && result.Candidate.OutputTokens < result.Reference.OutputTokens && tail <= result.Power.Alpha && result.Candidate.Solved >= result.Reference.Solved && result.Verdict != "loss"
	}
	t.Logf("qualified against both controls=%t", qualified)
}
