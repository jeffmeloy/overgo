package main

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/modelapi"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestACitationLeavesTheTasksSourceInTheWindow holds the window a cited reply shows the worker: the text first, cut
// to a quarter of the window, then the task's own excerpts from the best down while they fit; the same excerpts for
// another text of the same length; and the reply itself where nothing is cited.
func TestACitationLeavesTheTasksSourceInTheWindow(t *testing.T) {
	t.Parallel()
	files := map[string]string{}
	q := repairRequest{failure: "failed TestYield", inputBytes: 1 << 10}
	for _, name := range []string{"a.go", "b.go", "c.go", "d.go", "e.go"} {
		q.paths = append(q.paths, name)
		files[name] = strings.Repeat("// yield "+name+"\n", q.inputBytes/4/len("// yield a.go\n")-1)
	}
	q.pages = q.excerpts(files)
	var shown []string
	show := func(_ context.Context, _ []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
		shown = q.pages
		return repairTurn{}, nil
	}
	window := func(text string) []string {
		t.Helper()
		_ = testcheck.Must(cited(show, text)(t.Context(), nil, q))(t)
		return slices.Clone(shown)
	}
	if plain := window(""); !slices.Equal(plain, q.pages) || len(plain) < 4 {
		t.Fatalf("with nothing cited the window shows %d excerpts of %d; want the task's own four or more", len(plain), len(q.pages))
	}
	lesson := window(strings.Repeat("l", q.inputBytes))
	placebo := window(strings.Repeat("p", q.inputBytes))
	size := 0
	for _, page := range lesson {
		size += len(page)
	}
	source := size - len(lesson[0])
	switch {
	case len(lesson[0]) != q.inputBytes/4 || !strings.HasPrefix(lesson[0], "l"):
		t.Fatalf("the cited text takes %d bytes of a %d byte window; want it first and cut to a quarter", len(lesson[0]), q.inputBytes)
	case !slices.Equal(lesson[1:], q.pages[:len(lesson)-1]) || size > q.inputBytes:
		t.Fatalf("beside the text the window shows %d bytes in %d excerpts; want the task's best excerpts within the window", size, len(lesson)-1)
	case 2*source < q.inputBytes || !slices.Equal(lesson[1:], placebo[1:]):
		t.Fatalf("the task's source keeps %d bytes of %d beside a lesson and %d excerpts beside a placebo of its length; want over half and the same excerpts", source, q.inputBytes, len(placebo)-1)
	}
}

// Exercise the screen on the kept 41 bases with synthetic worker results. The real
// reading and audit are checked on the host by "cited tests check".
func TestACitedLessonIsPricedOnWaveOne(t *testing.T) {
	table := testcheck.Must(scopeTable(scopeHeld, scopeRule))(t)
	panel := testcheck.Must(frozenPanel())(t)
	run := table.Run
	if run == nil || run.Attempts != 41 || run.Protocol.Rule != scopedRule || run.Protocol.Wall != panel.Budget {
		t.Fatal("missing scoped control")
	}
	plan := searchPlan{shown: "fixed windows"}
	p := presenceReading{Started: time.Now(), Verdict: "presence only"}
	audit := solveAudit{Rule: auditRule, Reviews: artifact.SHA256Hex(reviewsHeld)}
	// Lose rank 14 by withdrawal and rank 19 outright. Regain both withdrawn
	// controls (26, 41) and four prior misses, reaching exactly four net.
	for _, row := range table.Repairs {
		if !row.Scopes[1].Holds && !row.Credited {
			continue
		}
		r := panel.Repairs[row.Rank]
		c := presenceCase{Base: r.Case.Base, Checks: []string{"go test ./cmd/evaluate -run ^TestExample$"}}
		a := presenceAttempt{Base: c.Base, PredictedFailure: "TestExample", PredictedWall: panel.Budget, Undo: []string{"TestExample"}, UndoStreams: []string{"failed"}, PositiveStreams: []string{"passed", "neighbor"}, CPU: time.Second, Wall: time.Second, Outcome: "no single tool call"}
		turn := repairTurn{Generation: time.Second, PromptTokens: 1}
		solve := auditedSolve{Base: c.Base, Revision: run.Receipt, Held: 1, Streams: []string{"audit"}, Wall: 2 * time.Second}
		verified := slices.Contains([]int{3, 5, 7, 8}, r.Rank)
		for _, old := range run.Audited {
			if old.Base == c.Base && r.Rank != 19 {
				verified = true
			}
		}
		if verified {
			if r.Rank == 14 {
				solve.Broke = []string{"regression"}
			}
			a.Outcome, turn.Result, turn.Streams = "verified", "verified", a.PositiveStreams
			turn.Reply.ToolCalls = []modelapi.ChatToolCall{{Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: "repair.patch", Arguments: "{}"}}}
			p.Solved++
			audit.Solves = append(audit.Solves, solve)
		}
		a.Turns = []repairTurn{turn}
		plan.cases = append(plan.cases, c)
		plan.streams = append(plan.streams, a.PositiveStreams)
		p.Attempts = append(p.Attempts, a)
	}
	plan.reused, plan.sources = slices.Clone(p.Attempts[:1]), []artifact.ID{run.Receipt}
	p.Cases, p.Reused, p.CardWall = plan.cases, plan.sources, scopedCardWall-time.Second
	p.Protocol = testcheck.Must(plan.bind(run.Protocol, citedRule))(t)
	testcheck.NoError(t, p.verify(p.Protocol))
	testcheck.NoError(t, plan.checkReuse(p))
	partial := p
	partial.Attempts = slices.Clone(p.Attempts)
	partial.Solved, partial.Verdict = 1, "checkpoint"
	for i := 2; i < len(partial.Attempts); i++ {
		partial.Attempts[i].Outcome, partial.Attempts[i].Turns = "", nil
	}
	if next := testcheck.Must(partial.checkpoint(p.Protocol))(t); next != 2 {
		t.Fatalf("resume would repeat a reused or generated attempt at %d", next)
	}
	other := p.Protocol
	other.Rule = placeboRule
	if _, err := partial.checkpoint(other); err == nil {
		t.Fatal("placebo resumed the cited arm")
	}
	partial.Verdict = "in flight"
	if next := testcheck.Must(partial.forfeit(p.Protocol))(t); next != 3 || partial.Attempts[2].Outcome != interrupted {
		t.Fatal("forfeit did not charge exactly the interrupted attempt")
	}
	e := presenceExport{Reading: p, Audit: &audit, Stages: repairStages{Withdrawn: []int{14}}}
	reading := testcheck.Must(artifact.JSONContent(presenceEvidence, p))(t)
	e.Receipt, audit.Reading = reading.Descriptor.ID, reading.Descriptor.ID
	checked := testcheck.Must(artifact.JSONContent(auditEvidence, audit))(t)
	e.AuditReceipt = checked.Descriptor.ID
	e.Price = testcheck.Must(e.price(run))(t)
	if got := e.Price; got.Gained != 6 || got.Lost != 2 || got.Tied != 33 || got.Net != 4 || got.Retained != 15 || !got.Qualifies ||
		got.CardPerFix != scopedCardWall/15 || got.SearchCardPerFix != scopedCardWall/11 || got.AuditWall != 32*time.Second {
		t.Fatalf("wrong paired price %+v", got)
	}
	// Reuse changes the order, never the task an attempt is paired with.
	prior := p
	prior.Attempts = slices.Clone(p.Attempts)
	slices.Reverse(prior.Attempts)
	exposures := make([]string, len(p.Attempts))
	for i := range exposures {
		exposures[i] = exposureSpent
	}
	readings := testcheck.Must(repairArmReadings(prior, p, solveAudit{}, audit, exposures))(t)
	if len(readings) != 1 || readings[0].Candidate.Solved != 15 || readings[0].Candidate.ToolCalls != 16 || readings[0].Reference.Solved != 16 || readings[0].Losses != 1 || readings[0].Wins != 0 {
		t.Fatalf("paired repairs %+v", readings)
	}
	exposures[0] = exposureSealed
	if _, err := repairArmReadings(prior, p, solveAudit{}, audit, exposures); err == nil {
		t.Fatal("priced a sealed repair")
	}
	roots, db := overgodbtest.DataRoot(t)
	series := testcheck.Must(artifact.JSONID(artifact.KindProfile, p.Protocol))(t)
	alias := "evaluation.worker-presence." + series.String()
	testcheck.Must(artifact.CommitBatch(t.Context(), db, artifact.Batch{Key: "test/price", Contents: []artifact.Content{reading, checked}, Aliases: []artifact.AliasBinding{artifact.AliasMove(alias, e.Receipt, artifact.ID{}), artifact.AliasMove(alias+".audit", e.AuditReceipt, artifact.ID{})}}))(t)
	testcheck.NoError(t, os.MkdirAll(roots.RoleRoot(dataroot.RoleExperiments), 0700))
	path := presencePath(roots, "-cited-"+freshWorker[:12]+"-wave1")
	testcheck.NoError(t, jsonfile.Write(path, e, 0600))
	if got := testcheck.Must(plan.checkExport(t.Context(), db, roots, p.Protocol, "cited"))(t); *got != *e.Price {
		t.Fatalf("host replay changed the price to %+v", got)
	}
	e.Reading.CardWall++
	if got := testcheck.Must(e.price(run))(t); got.WithinBudget || got.Qualifies {
		t.Fatal("reused attempt was free")
	}
	e.Reading.CardWall--
	audit.Solves[0].Broke = []string{"withdrawn"}
	if _, err := e.price(run); err == nil {
		t.Fatal("accepted a changed audit")
	}
	e.AuditReceipt = testcheck.Must(artifact.JSONID(artifact.KindEvidence, audit))(t)
	if got := testcheck.Must(e.price(run))(t); got.Qualifies || got.Net != 3 {
		t.Fatal("a withdrawn gain qualified the placebo")
	}
	p.Attempts[0].Wall++
	if err := plan.checkReuse(p); err == nil {
		t.Fatal("accepted different reused attempt")
	}
}

func TestWaveOneWindowsRespectHistory(t *testing.T) {
	var d lessonDocument
	panel := panelDocument{Wave: 1}
	var history []string
	for i := range 12 {
		name := fmt.Sprintf("TestOther%d", i)
		path := fmt.Sprintf("other%d.go", i)
		if i == 0 {
			path = "assigned.go"
		}
		if i >= 5 {
			name = "TestTarget"
		}
		l := repairLesson{Wave: 1, Rank: i, Base: fmt.Sprint("base", i), Commit: fmt.Sprint("fix", i), Invariant: name, Symptom: "failure", Paths: []string{path}}
		history = append(history, l.Base, l.Commit)
		panel.Repairs = append(panel.Repairs, panelRepair{Rank: i, Case: &presenceCase{Base: l.Base}, Undo: []string{name}})
		d.Lessons = append(d.Lessons, l)
	}
	testcheck.NoError(t, d.checkOrder(panel, artifact.ID{}, history))
	history[1], history[3] = history[3], history[1]
	if err := d.checkOrder(panel, artifact.ID{}, history); err == nil {
		t.Fatal("future fix in earlier lesson")
	}
	task := lessonTask{Wave: 1, Rank: 10, Tests: []string{"TestTarget"}, Output: "failure"}
	early := testcheck.Must(d.admitted(task, func(names []string) (map[string]bool, error) {
		all := map[string]bool{}
		for _, name := range names {
			all[name] = true
		}
		return all, nil
	}))(t)
	diff := func(l repairLesson) ([]byte, error) {
		if l.Rank >= task.Rank || l.Rank == 0 {
			t.Fatalf("unrelated control read assigned file or future fix %s", l.Base)
		}
		return []byte(strings.Repeat("λ", 300)), nil
	}
	index := curation.NewLexicalIndex(repairWords)
	a, b, err := lessonTexts(index, early, task, []string{"assigned.go"}, 1024, diff)
	testcheck.NoError(t, err)
	if len(a) == 0 || len(a) > 1024 || len(a) != len(b) || !utf8.ValidString(a+b) || strings.Count(a, "TestTarget") != 4 || strings.Contains(b, "TestTarget") {
		t.Fatalf("unmatched windows %q and %q", a, b)
	}
	a, b, err = lessonTexts(index, early[:7], task, nil, 1024, diff)
	testcheck.NoError(t, err)
	if a != "" || b != "" {
		t.Fatal("a task without enough earlier lessons was not reused")
	}
}
