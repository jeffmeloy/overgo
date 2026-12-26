//go:build modeltest

package main

import (
	"testing"
	"time"

	"overgo/internal/agenttool"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// The plan verifies real exports only. Reconstruct the series independently
// from pinned history, the scoped reading and the held lesson digest. Live
// alias checks belong to the command, as tests cannot open the live store.
func TestRepairEditorStrategy(t *testing.T) {
	checkRepairEditor(t, "strategy")
}

func TestRepairEditorRecovery(t *testing.T) {
	checkRepairEditor(t, "recovery")
}

func checkRepairEditor(t *testing.T, name string) {
	t.Helper()
	run, ok := scopedRunOf(name)
	if !ok || !editorRule(run.rule) {
		t.Fatal("unknown editor strategy")
	}
	ctx := t.Context()
	root := testcheck.Must(gitauthority.RepositoryRoot(ctx, "../.."))(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	read := func(name string) presenceExport {
		t.Helper()
		var e presenceExport
		testcheck.NoError(t, jsonfile.DecodeStrict(lessonPath(roots, name), &e))
		return e
	}
	panel := testcheck.Must(frozenPanel())(t)
	table := testcheck.Must(scopeTable(scopeHeld, scopeRule))(t)
	held := testcheck.Must(heldLessons())(t)
	manuals := testcheck.Must(agenttool.RepairManuals())(t)
	p, _, err := freezeSourcePresence(manuals, 3*time.Minute)
	testcheck.NoError(t, err)
	p, _, err = p.informed(showTests)
	testcheck.NoError(t, err)
	base, fixed := read("scoped"), read("fixed")
	if fixed.Lessons == nil || base.Receipt != table.Run.Receipt || base.AuditReceipt != table.Run.Audit {
		t.Fatal("missing pinned editor history or scoped reading")
	}
	s := testcheck.Must(lessonWindows(ctx, root, p, table, panel, false, base.Reading, held, *fixed.Lessons))(t)
	s = testcheck.Must(s.advice(ctx, root, p, run.rule, func(name string, _ presenceProtocol) (presenceExport, error) {
		if name == "fixed" {
			return fixed, nil
		}
		return read(name), nil
	}))(t)
	protocol := testcheck.Must(s.bind(p, run.rule))(t)
	e := read(name)
	score := testcheck.Must(s.checkAdvice(ctx, root, protocol, e))(t)
	if len(s.screen.Controls) != 3 || s.screen.Controls[2].Attempted == 0 || score.Attempted == score.Interrupted ||
		score.Attempted+score.Remaining != 35 || score.Gained+score.Lost+score.Tied != score.Attempted ||
		e.Reading.Editor == nil || e.Reading.Editor.instruction(protocol) == "" {
		t.Fatalf("missing a real strategy or priced attempts: %+v", score)
	}
	instruction := e.Reading.Editor.instruction(protocol)
	if run.rule == recoveryRule {
		if e.Receipt.DigestHex() != "e5e862f667fb9a4ff84f6575a55ac1128045c5c7d9b32ada6ef6d412506c5535" ||
			e.AuditReceipt.DigestHex() != "d792a56283b9e27778d1028e49d1086b84569b787386efddd92435c989597938" ||
			score.Attempted != 13 || score.Gained != 2 || score.Lost != 0 || score.Withdrawn != 1 || score.Timeouts != 5 ||
			score.Stopped != "fewer than four possible rescues" || score.Qualifies {
			t.Fatalf("changed recovery trial or decision: %+v", score)
		}
		var reached int
		for _, a := range e.Reading.Attempts[len(e.Reading.Reused):] {
			if a.reachedRecovery() {
				reached++
			}
		}
		if reached != 11 || e.Price.Recovered != 1 {
			t.Fatalf("got %d interventions and %d retained gains after advice", reached, e.Price.Recovered)
		}
		if _, err := score.transfer(instruction); err == nil {
			t.Fatal("incomplete recovery trial released sealed evaluation")
		}
	}
	t.Logf("instruction %q", instruction)
	for _, arm := range append(s.screen.Controls, score) {
		t.Logf("%+v", arm)
	}
}
