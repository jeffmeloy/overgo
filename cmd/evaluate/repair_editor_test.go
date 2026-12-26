package main

import (
	"context"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/modelapi"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// The untagged gate cannot open the live export. Pin the reading used for the
// per-case analysis and check its stage counts and independent audit here.
func TestRepairEditorBaseline(t *testing.T) {
	scope := testcheck.Must(scopeTable(scopeHeld, scopeRule))(t)
	search := testcheck.Must(heldSearch())(t).Run
	run := scope.Run
	if run == nil || search == nil || scope.Search != search.Receipt || !run.Protocol.identical(search.Protocol) ||
		run.Protocol.Rule != scopedRule || run.Protocol.Worker != presenceWorker ||
		run.Receipt.DigestHex() != "6859edb8d0fd0d533a10773658b3674881fdb8eaf5a4b4689812d2969919de77" {
		t.Fatal("expected the scoped Qwen4-35B-A3B reading used for the editor baseline")
	}
	s := run.Stages
	if run.Attempts != 41 || s.Reproduced != 41 || s.ReadLine != 38 || s.EditedLine != 29 ||
		run.Tested != 34 || s.Submitted != 154 || s.Tested != 95 || s.BuildOrIncomplete != 29 ||
		s.AssertionFailed != 53 || s.Verified != 13 || len(s.WallLimitRanks) != 10 {
		t.Fatalf("%d attempts, %d cases tested, stages %+v", run.Attempts, run.Tested, s)
	}

	audit := solveAudit{Rule: auditRule, Reading: run.Receipt, Reviews: artifact.SHA256Hex(reviewsHeld), Solves: run.Audited}
	if id := testcheck.Must(artifact.JSONID(artifact.KindEvidence, audit))(t); id != run.Audit || len(audit.Solves) != s.Verified {
		t.Fatalf("audit %s covers %d verified patches, want %s covering %d", id, len(audit.Solves), run.Audit, s.Verified)
	}
	var retained, withdrawn []int
	for _, r := range testcheck.Must(frozenPanel())(t).Repairs {
		if r.Case == nil {
			continue
		}
		if audit.withdrawn(r.Case.Base) {
			withdrawn = append(withdrawn, r.Rank)
		} else if slices.ContainsFunc(audit.Solves, func(s auditedSolve) bool { return s.Base == r.Case.Base }) {
			retained = append(retained, r.Rank)
		}
	}
	if !slices.Equal(retained, []int{6, 14, 19, 20, 35, 36, 38, 40, 55, 71, 75}) ||
		!slices.Equal(withdrawn, []int{26, 41}) || !slices.Equal(withdrawn, s.Withdrawn) {
		t.Fatalf("retained ranks %v, withdrawn %v, reported withdrawals %v", retained, withdrawn, s.Withdrawn)
	}

	// Reading.CardWall includes all attempts. The placebo screen needs four net credits at equal cost.
	const card time.Duration = 4494122316566
	const minimum = 4
	t.Logf("card per audited fix %v, at +%d net %v", card/time.Duration(len(retained)), minimum, card/time.Duration(len(retained)+minimum))
	for _, pair := range []struct {
		gained, lost int
		advance      bool
	}{{50, 57, false}, {5, 2, false}, {6, 2, true}} {
		if (pair.gained-pair.lost >= minimum) != pair.advance {
			t.Errorf("wrong screen decision for %+v", pair)
		}
	}
}

func TestEditorOnlyReadsAdmittedPrefix(t *testing.T) {
	call := modelapi.ChatToolCall{Function: modelapi.ChatToolFunction{Name: "repair.patch"}}
	a := presenceAttempt{Base: "early", Outcome: "wall limit", Undo: []string{"TestEarly"}, Turns: []repairTurn{{Reply: modelapi.ChatMessage{ToolCalls: []modelapi.ChatToolCall{call}}, Result: "failed TestEarly", Streams: []string{"assertion"}}}}
	early := []repairLesson{{Base: "early", Wave: 1, Rank: 2, Symptom: "early regression"}, {Base: "later", Wave: 1, Rank: 14, Symptom: "secret"}}
	diff := func(l repairLesson) ([]byte, error) {
		if l.Base != "early" {
			t.Fatal("opened an unseen answer")
		}
		return []byte("old fix"), nil
	}
	prompt := testcheck.Must(editorPrompt(early, []presenceAttempt{a}, 4096, diff))(t)
	if !strings.Contains(prompt, "largest loss, failing assertions") || !strings.Contains(prompt, "old fix") || strings.Contains(prompt, "secret") {
		t.Fatal(prompt)
	}
	p := presenceReading{Protocol: presenceProtocol{Context: 4096, Output: 512, Wall: time.Minute}}
	p.edit(t.Context(), prompt, func(_ context.Context, tools []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
		got := q.messages()
		if len(tools) != 0 || len(got) != 1 || got[0].Content != prompt || len(q.paths)+len(q.tests)+len(q.pages) != 0 {
			t.Fatal("editor had solver access")
		}
		return repairTurn{Generation: 1, PromptTokens: 10, OutputTokens: 5, Reply: modelapi.ChatMessage{Content: "Inspect the callers first."}}, nil
	})
	if p.Editor.instruction(p.Protocol) != "Inspect the callers first." {
		t.Fatal("no generated instruction")
	}
	p.Editor.Turn.Reply.ToolCalls = []modelapi.ChatToolCall{call}
	if p.Editor.instruction(p.Protocol) != "" {
		t.Fatal("accepted an editor tool call")
	}
	for _, change := range []func(*repairLesson){
		func(l *repairLesson) { l.Wave++ }, func(l *repairLesson) { l.Rank = 14 }, func(l *repairLesson) { l.Withdrawn = "reverted" },
	} {
		bad := early[0]
		change(&bad)
		if _, err := editorPrompt([]repairLesson{bad}, []presenceAttempt{a}, 4096, diff); err == nil {
			t.Fatal("accepted ineligible example")
		}
	}
}

func TestEditorChargesFailuresAndStopsOnlyOnAnUnreachableScreen(t *testing.T) {
	const sec = time.Second
	p := presenceReading{Protocol: presenceProtocol{Rule: strategyRule, Wall: 3 * time.Minute, Context: 65536, Output: 32768},
		CardWall: 17 * sec, Reused: []artifact.ID{{}}, Solved: 1,
		Editor:   &editorReply{Wall: 2 * sec, Turn: repairTurn{Generation: sec, PromptTokens: 20, OutputTokens: 10, Reply: modelapi.ChatMessage{Content: "Inspect the callers first."}}},
		Attempts: []presenceAttempt{{Wall: 3 * sec, Outcome: "verified"}, {Wall: 181 * sec, Outcome: "wall limit"}, {Wall: 4 * sec, Outcome: "malformed tool call"}, {Wall: sec, Outcome: interrupted}, {Wall: sec}, {Wall: sec}}}
	screen := adviceScreen{Target: 3, WorkLimit: time.Hour}
	fixed := p
	fixed.Protocol.Rule, fixed.Editor = fixedRule, nil
	if screen.stop(fixed, 4) != "" {
		t.Fatal("stopped at equality")
	}
	screen.Target++
	fixed.Stopped = screen.stop(fixed, 4)
	if fixed.Stopped != "insufficient remaining wins" || screen.stop(p, 4) != "" {
		t.Fatalf("wrong fixed or generated stop %q", fixed.Stopped)
	}
	testcheck.NoError(t, screen.validate(fixed))
	e := presenceExport{Reading: p, Price: &lessonPrice{WithinBudget: true, Tied: 4, AuditWall: 7 * sec}}
	score := screen.score("strategy", e)
	if score.Card != 20*sec || score.Work != (3+181+4+180+2+2+7)*sec || score.Attempted != 3 || score.Tied != 3 || score.Remaining != 2 ||
		score.Timeouts != 1 || score.Interrupted != 1 || score.Invalid != 1 || score.Qualifies || score.CardPerAdditionalFix != 0 {
		t.Fatalf("mispriced prefix %+v", score)
	}
	screen.Target--
	if screen.validate(fixed) == nil {
		t.Fatal("accepted invented stop")
	}
	p.Stopped = ""
	p.CardWall = scopedCardWall - 3*sec
	if screen.stop(p, 4) != "budget exhausted" {
		t.Fatal("ignored reused cost")
	}
	p.CardWall = 17 * sec
	p.Editor.Failure = interrupted
	if screen.stop(p, 4) != "invalid or interrupted editor" || screen.validate(p) == nil {
		t.Fatal("gave a failed editor a retry")
	}
}

func TestEditorAuditResumesOnlyTheSameVerifiedPrefix(t *testing.T) {
	scope := testcheck.Must(scopeTable(scopeHeld, scopeRule))(t)
	var p presenceReading
	for _, a := range scope.Run.Audited {
		p.Attempts = append(p.Attempts, presenceAttempt{Base: a.Base, Outcome: "verified"})
	}
	audit := solveAudit{Solves: scope.Run.Audited[:2]}
	testcheck.NoError(t, audit.checkPrefix(p))
	p.Attempts[0].Outcome = interrupted
	if audit.checkPrefix(p) == nil {
		t.Fatal("credited interrupted attempt")
	}
}

func TestEditorClaimAndStoppedReadingSurviveRestart(t *testing.T) {
	ctx, dir := t.Context(), t.TempDir()
	panel := testcheck.Must(artifact.ParseID(presencePanel))(t)
	store := overgodbtest.Open(t, dir)
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "panel", Artifacts: []artifact.Descriptor{{ID: panel}}}))(t)
	testcheck.NoError(t, store.Close())
	const alias = "evaluation.test-editor"
	run := testcheck.Must(scopeTable(scopeHeld, scopeRule))(t).Run
	s := searchPlan{shown: "frozen prompt", screen: &adviceScreen{Target: 2, WorkLimit: run.Protocol.Wall}}
	p := presenceReading{Started: time.Now(), CardWall: run.Protocol.Wall, Verdict: "editing"}
	for _, base := range []string{"earlier", "first", "last"} {
		s.cases = append(s.cases, presenceCase{Base: base, Checks: []string{"go test ./cmd/evaluate -run ^TestExample$"}})
		a := presenceAttempt{Base: base, PredictedFailure: "TestExample", PredictedWall: run.Protocol.Wall, Undo: []string{"TestExample"}, UndoStreams: []string{"failed"}, PositiveStreams: []string{"passed", "neighbor"}, Wall: time.Second, CPU: time.Second}
		if base == "earlier" {
			a.Outcome = "no single tool call"
			a.Turns = []repairTurn{{Generation: time.Millisecond, PromptTokens: 10}}
			s.reused, s.sources = []presenceAttempt{a}, []artifact.ID{run.Receipt}
		}
		s.streams = append(s.streams, a.PositiveStreams)
		p.Attempts = append(p.Attempts, a)
	}
	p.Cases, p.Reused = s.cases, s.sources
	p.Protocol = testcheck.Must(s.bind(run.Protocol, strategyRule))(t)
	claim := testcheck.Must(p.publish(ctx, dir, alias, artifact.ID{}))(t)
	if _, err := p.publish(ctx, dir, alias, artifact.ID{}); err == nil {
		t.Fatal("admitted a second editor")
	}
	p.Editor = &editorReply{Wall: time.Second, Turn: repairTurn{PromptTokens: 10, OutputTokens: 5, Generation: time.Millisecond, Reply: modelapi.ChatMessage{Content: "Read all callers first."}}}
	p.CardWall, p.Verdict = time.Second, "checkpoint"
	held := testcheck.Must(p.publish(ctx, dir, alias, claim))(t)
	db := overgodbtest.OpenReadOnly(t, dir)
	resumed := testcheck.Must(artifact.RequireJSON[presenceReading](ctx, db, presenceEvidence, held))(t)
	testcheck.NoError(t, s.checkReuse(resumed))
	if next := testcheck.Must(resumed.checkpoint(p.Protocol))(t); next != 1 || resumed.Editor.instruction(p.Protocol) != "Read all callers first." {
		t.Fatal("resume lost the one editor output")
	}
	changed := p.Protocol
	changed.Shown = "different examples"
	if _, err := resumed.checkpoint(changed); err == nil {
		t.Fatal("changed editor inputs reused a checkpoint")
	}
	resumed.Verdict = "in flight"
	resumed.CardWall += p.Protocol.Wall
	start := testcheck.Must(resumed.forfeit(p.Protocol))(t)
	resumed.Stopped, resumed.Verdict = s.screen.stop(resumed, start), "stopped"
	testcheck.NoError(t, resumed.verify(p.Protocol))
	testcheck.NoError(t, s.checkReuse(resumed))
	if start != 2 || resumed.Attempts[2].Outcome != "" || resumed.Stopped != "budget exhausted" {
		t.Fatal("invented a worker outcome")
	}
	receipt := testcheck.Must(resumed.publish(ctx, dir, alias, held))(t)
	live := overgodbtest.OpenReadOnly(t, dir)
	done := testcheck.Must(artifact.RequireJSON[presenceReading](ctx, live, presenceEvidence, receipt))(t)
	if _, err := done.checkpoint(p.Protocol); err == nil {
		t.Fatal("resumed a terminal screen")
	}
	audit := &solveAudit{Reading: receipt, Rule: auditRule, Reviews: artifact.SHA256Hex(reviewsHeld)}
	e := presenceExport{Reading: done, Receipt: receipt, Audit: audit, AuditReceipt: testcheck.Must(artifact.JSONID(artifact.KindEvidence, audit))(t)}
	control := &searchBaseline{Attempts: len(s.cases)}
	price := testcheck.Must(s.price(e, control))(t)
	if price.Qualifies || price.Tied != 2 || price.ChargedWall != run.Protocol.Wall+2*time.Second {
		t.Fatalf("wrong partial cost or denominator %+v", price)
	}
}

// Exercise the real selection, checkpoint, receipt and price checks with
// synthetic worker turns. No solver, checkout or live export is needed.
func TestEditorStrategyScreensAuditedMissesBeforeRetainedRepairs(t *testing.T) {
	table := testcheck.Must(scopeTable(scopeHeld, scopeRule))(t)
	panel := testcheck.Must(frozenPanel())(t)
	run := table.Run
	s := searchPlan{shown: "frozen instruction", screen: &adviceScreen{Target: 15, WorkLimit: time.Hour}}
	for _, row := range table.Repairs {
		if !row.Scopes[1].Holds && !row.Credited {
			continue
		}
		base := panel.Repairs[row.Rank].Case.Base
		s.cases = append(s.cases, presenceCase{Base: base, Checks: []string{"go test ./cmd/evaluate -run ^TestExample$"}})
		s.ranks = append(s.ranks, row.Rank)
		s.streams = append(s.streams, []string{base, "neighbor"})
		if row.Rank <= editorCut {
			s.reused = append(s.reused, presenceAttempt{Base: base, PositiveStreams: s.streams[len(s.streams)-1]})
			s.sources = append(s.sources, run.Receipt)
		}
	}
	fixed := testcheck.Must(s.bind(run.Protocol, fixedRule))(t)
	testcheck.NoError(t, s.orderStrategy(&solveAudit{Solves: run.Audited}))
	want := []int{2, 3, 5, 6, 7, 8, 26, 27, 37, 39, 41, 49, 63, 69, 72, 74, 78, 79, 85, 91, 14, 19, 20, 35, 36, 38, 40, 55, 71, 75, 16, 17, 34, 42, 43, 44, 50, 51, 53, 54, 65}
	if !slices.Equal(s.ranks, want) {
		t.Fatal(s.ranks)
	}
	protocol := testcheck.Must(s.bind(run.Protocol, strategyRule))(t)
	if fixed.Selection == protocol.Selection || fixed.Controls == protocol.Controls {
		t.Fatal("strategy did not bind its own case and control order")
	}
	p := presenceReading{Protocol: protocol, Started: time.Now(), CardWall: time.Minute, Cases: s.cases, Attempts: s.attempts(), Reused: s.sources,
		Editor: &editorReply{Wall: time.Second, Turn: repairTurn{PromptTokens: 10, OutputTokens: 5, Generation: time.Millisecond, Reply: modelapi.ChatMessage{Content: "Read all callers first."}}}}
	var history []auditedSolve
	for i, rank := range want {
		a := &p.Attempts[i]
		if a.Base != panel.Repairs[rank].Case.Base || a.PositiveStreams[0] != a.Base {
			t.Fatalf("unpaired control at rank %d", rank)
		}
		a.PredictedFailure, a.PredictedWall = "TestExample", protocol.Wall
		a.Undo, a.UndoStreams = []string{"TestExample"}, []string{"failed"}
		a.CPU, a.Wall, a.Outcome = time.Second, time.Second, "no single tool call"
		turn := repairTurn{Generation: time.Millisecond, PromptTokens: 10, OutputTokens: 5}
		// The last four misses are the only rescues. At ten failures
		// four are still possible. With one more failure the screen ends.
		if rank == 6 || i >= 16 && i < 30 {
			a.Outcome, turn.Result, turn.Streams = "verified", "verified", a.PositiveStreams
			turn.Reply.ToolCalls = []modelapi.ChatToolCall{{Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: "repair.patch", Arguments: "{}"}}}
			p.Solved++
			if rank == 6 {
				history = append(history, run.Audited[0])
				s.screen.historyAudit = run.Audited[0].Wall
			} else {
				p.Screened = append(p.Screened, auditedSolve{Base: a.Base, Wall: time.Second, Revision: run.Receipt, Held: 1, Streams: []string{"independent"}})
			}
		}
		a.Turns = []repairTurn{turn}
	}
	s.reused = slices.Clone(p.Attempts[:6])
	p.Verdict = "presence only"
	swapped := p
	swapped.Cases = slices.Clone(p.Cases)
	swapped.Cases[6], swapped.Cases[20] = swapped.Cases[20], swapped.Cases[6]
	if swapped.verify(protocol) == nil {
		t.Fatal("accepted a retained case before the rescues")
	}
	price := func(p presenceReading) presenceExport {
		t.Helper()
		e := presenceExport{Reading: p, Receipt: testcheck.Must(artifact.JSONID(artifact.KindEvidence, p))(t)}
		e.Audit = &solveAudit{Reading: e.Receipt, Rule: auditRule, Reviews: artifact.SHA256Hex(reviewsHeld), Solves: slices.Concat(history, p.Screened)}
		e.AuditReceipt = testcheck.Must(artifact.JSONID(artifact.KindEvidence, e.Audit))(t)
		e.Price = testcheck.Must(s.price(e, run))(t)
		return e
	}
	for done := 6; done < 41; done++ {
		if reason := s.screen.stop(p, done); reason != "" {
			t.Fatalf("early stop at %d: %s", done, reason)
		}
	}
	e := price(p)
	got := testcheck.Must(s.checkReading(e, protocol))(t)
	score := s.screen.score("strategy", e)
	if !got.Qualifies || got.Net != 4 || score.Attempted != 35 || score.CardPerAdditionalFix != (time.Minute+6*time.Second)/4 {
		t.Fatalf("wrong completed price %+v", score)
	}
	// Preserve the frozen screen's four-win result. Reprice successive
	// independently audited rescues before releasing an instruction.
	more := p
	more.Attempts = slices.Clone(p.Attempts)
	for wins := 4; wins <= 6; wins++ {
		if wins > 4 {
			i := 20 - wins
			a := &more.Attempts[i]
			a.Outcome, a.Turns = "verified", slices.Clone(p.Attempts[16].Turns)
			a.Turns[0].Streams = a.PositiveStreams
			rescue := p.Screened[0]
			rescue.Base = a.Base
			more.Screened = slices.Concat([]auditedSolve{rescue}, more.Screened)
			more.Solved++
		}
		export := price(more)
		testcheck.Must(s.checkReading(export, protocol))(t)
		recovery := more
		recovery.Protocol.Rule = recoveryRule
		if price(recovery).Price.Qualifies {
			t.Fatal("qualified a recovery strategy that never intervened")
		}
		recovery.Attempts = slices.Clone(more.Attempts)
		repeat := repairTurn{Result: repeatNotice, Reply: modelapi.ChatMessage{ToolCalls: []modelapi.ChatToolCall{{Function: modelapi.ChatToolFunction{Name: "repair.file"}}}}}
		for i := 20 - wins; i < 20; i++ {
			a := &recovery.Attempts[i]
			a.Turns = slices.Concat([]repairTurn{repeat}, a.Turns)
		}
		if priced := price(recovery); priced.Price.Qualifies != (wins >= 6) || priced.Price.Recovered != wins {
			t.Fatalf("wrong recovery threshold at %d wins", wins)
		}
		candidate, err := s.screen.score("strategy", export).transfer("Read all callers first.")
		if wins < 6 {
			if err == nil || candidate != (strategyCandidate{}) {
				t.Fatalf("released a %d-win strategy", wins)
			}
			continue
		}
		testcheck.NoError(t, err)
		if candidate.Score.Net != wins || candidate.ScreenP != 0.03125 || !(candidate.JointLower > 0 && candidate.JointLower < candidate.ProjectedPower && candidate.JointUpper == candidate.ProjectedPower) {
			t.Fatalf("invalid transfer evidence %+v", candidate)
		}
		t.Logf("screen p=%g, projected power %g per control, joint range [%g,%g]", candidate.ScreenP, candidate.ProjectedPower, candidate.JointLower, candidate.JointUpper)
	}
	// A forfeited final case leaves all four gains and every protected fix
	// intact. A charged interruption still supplies no completed comparison.
	incomplete := p
	incomplete.Attempts = slices.Clone(p.Attempts)
	incomplete.Attempts[40].Outcome = interrupted
	incomplete.Attempts[40].Turns = nil
	partial := price(incomplete)
	if testcheck.Must(s.checkReading(partial, protocol))(t).Qualifies {
		t.Fatal("qualified with only 34 completed comparisons")
	}
	partial.Price.Qualifies = true
	if _, err := s.checkReading(partial, protocol); err == nil {
		t.Fatal("accepted a fabricated qualification")
	}
	unbound := s
	unbound.screen = nil
	if _, err := unbound.checkReading(e, protocol); err == nil {
		t.Fatal("used the cited arm's decision without the strategy screen")
	}
	contaminated := p
	contaminated.Attempts = slices.Clone(p.Attempts)
	contaminated.Attempts[0].Wall++
	if _, err := s.checkReading(price(contaminated), protocol); err == nil {
		t.Fatal("accepted changed editor history with a fresh receipt")
	}
	expensive := p
	expensive.CardWall = scopedCardWall - 6*time.Second + 1
	if testcheck.Must(s.checkReading(price(expensive), protocol))(t).Qualifies {
		t.Fatal("qualified one nanosecond above the card budget")
	}
	expensive.CardWall = math.MaxInt64
	if testcheck.Must(s.checkReading(price(expensive), protocol))(t).Qualifies {
		t.Fatal("qualified a wrapped card charge")
	}
	expensive = p
	expensive.Screened = slices.Clone(p.Screened)
	expensive.Screened[0].Wall = math.MaxInt64
	if testcheck.Must(s.checkReading(price(expensive), protocol))(t).Qualifies {
		t.Fatal("qualified a wrapped audit charge")
	}
	// Withdraw a protected solve and add a fifth rescue. Even at +4
	// a regression must refuse nomination, independently of early stops.
	loss := p
	loss.Attempts = slices.Clone(p.Attempts)
	loss.Attempts[15].Outcome = "verified"
	loss.Attempts[15].Turns = p.Attempts[16].Turns
	extra := p.Screened[0]
	extra.Base = loss.Attempts[15].Base
	loss.Screened = slices.Concat([]auditedSolve{extra}, p.Screened)
	loss.Solved++
	loss.Screened[5].Broke = []string{"regression"}
	if got := price(loss).Price; got.Net != 4 || got.Lost != 1 || got.Qualifies {
		t.Fatalf("protected loss at the threshold: %+v", got)
	}
	loss = p
	loss.Screened = slices.Clone(p.Screened)
	loss.Screened[0].Broke = []string{"regression"}
	if got := price(loss).Price; got.Net != 3 || got.Qualifies {
		t.Fatalf("withdrawn rescue below the threshold: %+v", got)
	}
	for i := range loss.Screened {
		loss.Screened[i].Broke = []string{"regression"}
	}
	if got := price(loss).Price; got.Net != -10 || got.Qualifies {
		t.Fatalf("negative audited result: %+v", got)
	}
	// Reopening a complete worker reading must copy the independent
	// reviews into the terminal audit without running a judge again.
	roots, writer := overgodbtest.DataRoot(t)
	reading := testcheck.Must(artifact.JSONContent(presenceEvidence, p))(t)
	testcheck.Must(artifact.CommitBatch(t.Context(), writer, artifact.Batch{Key: "test/strategy", Contents: []artifact.Content{reading}}))(t)
	testcheck.NoError(t, writer.Close())
	for range 2 {
		db := overgodbtest.OpenReadOnly(t, roots.Store)
		held := testcheck.Must(artifact.RequireJSON[presenceReading](t.Context(), db, presenceEvidence, e.Receipt))(t)
		_, receipt, err := held.audited(t.Context(), db, roots, held.Cases, e.Receipt, "evaluation.test-strategy.audit", t.TempDir())
		testcheck.NoError(t, err)
		if receipt != e.AuditReceipt {
			t.Fatal("final audit changed after restart")
		}
	}
	s.screen.WorkLimit = score.Work
	if !price(p).Price.Qualifies {
		t.Fatal("rejected exact work limit")
	}
	s.screen.WorkLimit--
	if price(p).Price.Qualifies || s.screen.stop(p, 40) != "budget exhausted" {
		t.Fatal("free editor or audit")
	}
	s.screen.WorkLimit = time.Hour
	e.Audit.Solves[1].Wall++
	e.AuditReceipt = testcheck.Must(artifact.JSONID(artifact.KindEvidence, e.Audit))(t)
	if _, err := s.checkReading(e, protocol); err == nil {
		t.Fatal("final audit replaced a checkpoint audit")
	}
	prefix := func(done int) presenceReading {
		q := p
		q.Verdict = "checkpoint"
		q.Attempts = slices.Clone(p.Attempts)
		copy(q.Attempts[done:], s.attempts()[done:])
		q.Screened = slices.Clone(p.Screened[:done-16])
		q.Solved = len(q.Screened) + 1
		return q
	}
	failed := p
	failed.Attempts = s.attempts()
	failed.Solved, failed.Screened = 1, nil
	failed.Editor = &editorReply{Failure: interrupted, Wall: protocol.Wall}
	failed.CardWall = protocol.Wall
	failed.Stopped, failed.Verdict = s.screen.stop(failed, 6), "stopped"
	invalid := price(failed)
	testcheck.Must(s.checkReading(invalid, protocol))(t)
	if score := s.screen.score("strategy", invalid); score.Editor != protocol.Wall || score.Remaining != 35 || score.Gained+score.Lost+score.Tied != 0 || score.Qualifies {
		t.Fatalf("interrupted editor received credit or a free call %+v", score)
	}
	q := prefix(17)
	q.Screened = nil
	if !q.pendingAudit() || testcheck.Must(q.checkpoint(protocol))(t) != 17 {
		t.Fatal("lost pending audit")
	}
	testcheck.NoError(t, s.checkReuse(q))
	q.Verdict = "in flight"
	if s.checkReuse(q) == nil {
		t.Fatal("claimed another attempt before audit")
	}
	for _, tc := range []struct {
		done, losses int
		reason       string
	}{{17, 0, "fewer than four possible rescues"}, {21, 1, "lost protected repair"}} {
		q := prefix(tc.done)
		q.Screened[len(q.Screened)-1].Broke = []string{"regression"}
		q.Stopped, q.Verdict = s.screen.stop(q, tc.done), "stopped"
		if q.Stopped != tc.reason {
			t.Fatal(q.Stopped)
		}
		e := price(q)
		e.Stages.Withdrawn = []int{want[tc.done-1]}
		got := testcheck.Must(s.checkReading(e, protocol))(t)
		if got.Qualifies || got.Gained+got.Lost+got.Tied != tc.done || got.Lost != tc.losses {
			t.Fatalf("unrun cases counted at %d: %+v", tc.done, got)
		}
		e.Stages.Withdrawn[0]++
		if _, err := s.checkReading(e, protocol); err == nil {
			t.Fatal("withdrawal changed rank")
		}
		q = prefix(tc.done + 1)
		q.Screened[len(q.Screened)-2].Broke = []string{"regression"}
		if s.checkReuse(q) == nil {
			t.Fatal("advanced past required stop")
		}
	}
}

func TestStrategyQualificationRequiresStoredReceipts(t *testing.T) {
	ctx := t.Context()
	roots, db := overgodbtest.DataRoot(t)
	run := testcheck.Must(scopeTable(scopeHeld, scopeRule))(t).Run
	protocol := run.Protocol
	protocol.Rule = strategyRule
	series := testcheck.Must(artifact.JSONID(artifact.KindProfile, protocol))(t)
	alias := "evaluation.worker-presence." + series.String()
	// A matching alias and export can name a descriptor with no evidence.
	e := presenceExport{Receipt: run.Receipt, AuditReceipt: run.Audit, Reading: presenceReading{Protocol: protocol},
		Price: &lessonPrice{Search: run.Receipt, SearchAudit: run.Audit, Qualifies: true}}
	testcheck.NoError(t, os.MkdirAll(roots.RoleRoot(dataroot.RoleExperiments), 0700))
	testcheck.NoError(t, jsonfile.Write(lessonPath(roots, "strategy"), e, 0600))
	testcheck.Must(artifact.CommitBatch(ctx, db, artifact.Batch{
		Key:       "test/alias-only",
		Artifacts: []artifact.Descriptor{{ID: e.Receipt}, {ID: e.AuditReceipt}},
		Aliases:   []artifact.AliasBinding{artifact.AliasMove(alias, e.Receipt, artifact.ID{}), artifact.AliasMove(alias+".audit", e.AuditReceipt, artifact.ID{})},
	}))(t)
	if _, err := liveLesson(ctx, db, roots, protocol, "strategy"); err == nil {
		t.Fatal("accepted an export backed only by aliases")
	}
	if candidate, err := qualifyStrategy(ctx, db, roots, t.TempDir(), run.Protocol, "strategy"); err == nil || candidate != (strategyCandidate{}) {
		t.Fatal("nominated a fabricated winner without the pinned scoped reading")
	}
}

// A repeated inspection in a batch still fires once. Long-lived cached
// transcripts and a new snapshot must both show the same instruction.
func TestEditorRecoveryOnFirstUnchangedRead(t *testing.T) {
	t.Parallel()
	const instruction = "Trace the failing assertion."
	for _, cached := range []bool{true, false} {
		var shown int
		reply := recoveryReply(func(_ context.Context, _ []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
			for _, m := range q.messages() {
				if m.Role == modelapi.ChatRoleUser && m.Content == instruction {
					shown++
				}
			}
			return repairTurn{}, nil
		}, instruction)
		q := repairRequest{prompt: sourcePrompt}
		if cached {
			q.prior = []modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: "cached prompt"}}
		}
		for i, msg := range []modelapi.ChatMessage{
			{Role: modelapi.ChatRoleTool, Name: "repair.file", Content: "new page"},
			{Role: modelapi.ChatRoleTool, Name: "repair.check", Content: repeatNotice},
			{Role: modelapi.ChatRoleTool, Name: "repair.symbol", Content: repeatNotice},
			{Role: modelapi.ChatRoleTool, Name: "repair.file", Content: repeatNotice},
		} {
			q.last = []modelapi.ChatMessage{{Role: modelapi.ChatRoleAssistant}, msg, {Role: modelapi.ChatRoleTool, Name: "repair.file", Content: "other page"}}
			_, err := reply(t.Context(), nil, q)
			testcheck.NoError(t, err)
			if i < 2 && shown != 0 || i >= 2 && shown != 1 {
				t.Fatalf("cached=%t after %d: shown %d times", cached, i, shown)
			}
		}
	}
}
