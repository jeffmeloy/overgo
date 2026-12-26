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
	s = testcheck.Must(s.advice(ctx, root, p, strategyRule, func(name string, _ presenceProtocol) (presenceExport, error) {
		if name == "fixed" {
			return fixed, nil
		}
		return read(name), nil
	}))(t)
	protocol := testcheck.Must(s.bind(p, strategyRule))(t)
	e := read("strategy")
	score := testcheck.Must(s.checkAdvice(ctx, root, protocol, e))(t)
	if len(s.screen.Controls) != 3 || s.screen.Controls[2].Attempted == 0 || score.Attempted == score.Interrupted ||
		score.Attempted+score.Remaining != 35 || score.Gained+score.Lost+score.Tied != score.Attempted ||
		e.Reading.Editor == nil || e.Reading.Editor.instruction(protocol) == "" {
		t.Fatalf("missing a real strategy or priced attempts: %+v", score)
	}
	t.Logf("instruction %q", e.Reading.Editor.instruction(protocol))
	for _, arm := range append(s.screen.Controls, score) {
		t.Logf("%+v", arm)
	}
}
