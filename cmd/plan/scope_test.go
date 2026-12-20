package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
)

// acceptedCheck is the check of the fixture's accepted step: two tests of one package.
const acceptedCheck = "go test ./p -count=1 -run '^(TestA|TestB)$'"

// TestAWorkerCannotApproveItsOwnScopeChange holds each edit of the plan to the scope its owner accepted, the plan the
// checkout's HEAD holds. An edit of the campaign line, the gaps it takes, its rows, what a step says it does, or an
// answer only the owner gives is refused and leaves the file as it was, whatever title or reason the worker writes. The
// refusal names the change and the command that approves exactly it. An approval counts only in a file its owner alone can
// write: one the worker wrote, even with the right digest, approves nothing, and the owner's approval of one change
// approves no other. Ranking rows, adding a note and splitting an accepted step in its row need no approval.
func TestAWorkerCannotApproveItsOwnScopeChange(t *testing.T) {
	// Serial: the edits are the command's own, which works in the process's directory.
	repo := t.TempDir()
	file := filepath.Join(repo, filepath.FromSlash(plan.Path))
	accepted := plan.Plan{
		Campaign: "Serve faster. Keep quality.", CampaignGaps: []metric.GapKind{metric.Regressed},
		Items: []plan.Item{
			{ID: "work", Title: "Serve faster", Steps: []plan.Step{
				{ID: "do", Title: "Cut the first output", Verify: acceptedCheck, Files: []string{"p"}, Rationale: "Note: measure once."},
				{ID: "later", Title: "Cut the load", Verify: "go test ./q -count=1 -run '^TestC$'", Files: []string{"q"}},
			}},
			{ID: "other", Title: "Keep quality", Steps: []plan.Step{{ID: "do", Title: "Score it", Verify: "go test ./r -count=1 -run '^TestD$'", Files: []string{"r"}}}},
		},
		Decisions: []plan.Decision{{ID: "wider", Question: "Take a second model?", Options: []string{"take it", "leave it"}, Recommendation: "take it",
			Asked: "2026-12-20", OwnersAct: plan.OwnersActScopeChange, Blocks: []string{"other"}}},
	}
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(file), 0o755))
	testcheck.NoError(t, plan.Save(file, accepted))
	for _, arguments := range [][]string{{"init", "-q"}, {"add", "-A"}, {"commit", "-q", "-m", "accepted"}} {
		command := exec.Command("git", append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, arguments...)...)
		command.Dir = repo
		if output, err := command.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v: %s", arguments, err, output)
		}
	}
	t.Chdir(repo)
	held := string(testcheck.Must(os.ReadFile(file))(t))
	restore := func() { testcheck.NoError(t, os.WriteFile(file, []byte(held), 0o644)) }

	for name, edit := range map[string]struct {
		with cli
		args []string
		says string
	}{
		"another campaign line":          {cli{campaign: true, title: "Serve faster. Test everything."}, nil, "now hold: Test everything."},
		"another kind of gap":            {cli{campaignGaps: "regressed,unmeasured"}, nil, "the gaps the campaign takes now hold: unmeasured"},
		"a new row":                      {cli{add: true, title: "Tidy the harness", verifyCmd: "go test ./p"}, []string{"tidy"}, "row tidy is added"},
		"a step with a check of its own": {cli{addstep: true, title: "Test more", verifyCmd: "go test ./p -count=1 -run '^TestZ$'", files: "p", reason: "found beside the work"}, []string{"work/more"}, "step work/more is added"},
		"a row under another name":       {cli{retitle: true, title: "Harden the harness"}, []string{"other"}, "row other is retitled"},
		"a step given up":                {cli{retire: true, reason: "the owner would agree"}, []string{"work/later"}, "step work/later is dropped without landing"},
		"the owner's option":             {cli{answer: true, title: "take it"}, []string{"wider"}, "the owner's question wider is answered"},
		"the owner's answer in words":    {cli{answer: true, reason: "the owner approves both"}, []string{"wider"}, "the owner's question wider is answered"},
	} {
		err := run(edit.with, edit.args)
		if err == nil || !strings.Contains(err.Error(), edit.says) || !strings.Contains(err.Error(), "only its owner") || !strings.Contains(err.Error(), "| sudo tee -a /etc/overgo-approvals") {
			t.Errorf("%s ended as %v; want it refused, saying %q and how the owner approves it", name, err, edit.says)
		}
		if now := string(testcheck.Must(os.ReadFile(file))(t)); now != held {
			t.Errorf("%s was refused and changed the plan:\n%s", name, now)
			restore()
		}
	}

	for name, edit := range map[string]struct {
		with cli
		args []string
	}{
		"another order of rows": {cli{move: true}, []string{"other"}},
		"a note":                {cli{note: true, reason: "the first reading is kept"}, []string{"work/do"}},
		"a part of the accepted check": {cli{addstep: true, title: "Cut the first output of a short prompt", verifyCmd: "go test ./p -count=1 -run '^TestA$'", files: "p/short.go", reason: "its own landing"},
			[]string{"work/short"}},
	} {
		if err := run(edit.with, edit.args); err != nil || string(testcheck.Must(os.ReadFile(file))(t)) == held {
			t.Errorf("%s ended as %v; want it made with no approval", name, err)
		}
		restore()
	}

	// The owner approves one exact change, in a file of their own.
	wider := func(title string) plan.Plan {
		document := testcheck.Must(plan.Load(file))(t)
		document.Items = append(slices.Clone(document.Items), plan.Item{ID: "second", Title: title, Steps: []plan.Step{{ID: "do", Title: title, Verify: "go test ./s", Files: []string{"s"}}}})
		return document
	}
	asked := wider("Serve a second model")
	digest := plan.ScopeDigest(plan.ScopeChanges(accepted, asked))
	approvals := filepath.Join(t.TempDir(), "approvals")
	testcheck.NoError(t, os.WriteFile(approvals, fmt.Appendf(nil, "%s the owner agreed\n", digest), 0o644))
	if err := saveApproved(repo, asked, plan.Approvals{Path: approvals}); err == nil || !strings.Contains(err.Error(), "approves nothing") {
		t.Errorf("an approval the worker wrote itself ended as %v; want it refused", err)
	}
	owners := plan.Approvals{Path: approvals, Owner: uint32(os.Getuid())}
	if err := saveApproved(repo, wider("Serve a third model"), owners); err == nil || !strings.Contains(err.Error(), "Serve a third model") {
		t.Errorf("the approval of one change let another through: %v", err)
	}
	testcheck.NoError(t, os.Chmod(approvals, 0o666))
	if err := saveApproved(repo, asked, owners); err == nil || !strings.Contains(err.Error(), "approves nothing") {
		t.Errorf("an approval anyone could write ended as %v; want it refused", err)
	}
	testcheck.NoError(t, os.Chmod(approvals, 0o644))
	testcheck.NoError(t, saveApproved(repo, asked, owners))
	if _, added := plan.ExactStep(testcheck.Must(plan.Load(file))(t), "second", "do"); !added {
		t.Error("the change the owner approved was not made")
	}
	// Beside a rewrite of the file that waits for its owner, an edit that changes no scope of its own goes on.
	testcheck.NoError(t, jsonfile.Write(file, asked, 0o644))
	testcheck.NoError(t, run(cli{note: true, reason: "kept beside it"}, []string{"work/do"}))
}
