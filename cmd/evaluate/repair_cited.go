package main

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
	"overgo/internal/modelapi"
)

// The arms that price a cited lesson repeat the run under the check's packages on the same repairs, with a text first
// in each window. The cited arm shows what a lookup of the kept lessons ranks first for the repair, and the placebo
// what it ranks last, to the same length: the two differ in what they say and in nothing the worker's source shows.
const (
	citedRule   = scopedRule + "; each repair that admits eight lessons, and whose last-ranked ones fill the length, is shown first in its window the four its lookup ranks first, each as its tests, its files and its known repair's diff, cut to an equal share of a quarter of the window"
	placeboRule = scopedRule + "; each repair that admits eight lessons, and whose last-ranked ones fill the length, is shown first in its window the lowest ranked other lessons sharing no assigned file or failing test, each as the cited arm shows its own, to the length of that arm's text"
)

// lessonTexts are what the two arms show a task that admits the lessons: the first few its lookup ranks, each cut to
// an equal share of room, and for the placebo the last it ranks, taken from the end until they fill the same length.
// A lesson holding no word of the task ranks below those the lookup scores, the earliest last. A task that admits
// too few lessons for the arms to show different ones, or whose last lessons fall short of the length, is shown
// nothing by either arm.
func lessonTexts(admitted []repairLesson, task lessonTask, assigned []string, room int, diff func(repairLesson) ([]byte, error)) (cited, placebo string, err error) {
	if len(admitted) < 2*lessonCitations || room < lessonCitations {
		return "", "", nil
	}
	unranked := map[string]repairLesson{}
	for _, l := range admitted {
		unranked[l.Base] = l
	}
	var order []repairLesson
	for _, c := range cite(admitted, task, len(admitted)) {
		order = append(order, unranked[c.Base])
		delete(unranked, c.Base)
	}
	for _, l := range slices.Backward(admitted) {
		if _, ok := unranked[l.Base]; ok {
			order = append(order, l)
		}
	}
	show := func(text string, l repairLesson) (string, error) {
		patch, err := diff(l)
		said := fmt.Sprintf("Not current source: an earlier repair in this repository made %s pass by changing %s.\n%s", l.Invariant, strings.Join(l.Paths, ", "), patch)
		return text + strings.ToValidUTF8(said[:min(len(said), room/lessonCitations-1)], "") + "\n", err
	}
	for _, l := range order[:lessonCitations] {
		if cited, err = show(cited, l); err != nil {
			return "", "", err
		}
	}
	for _, l := range slices.Backward(order[lessonCitations:]) {
		if len(placebo) >= len(cited) {
			break
		}
		if slices.ContainsFunc(l.Paths, func(path string) bool { return slices.Contains(assigned, path) }) || slices.ContainsFunc(strings.Fields(l.Invariant), func(test string) bool { return slices.Contains(task.Tests, test) }) {
			continue
		}
		if placebo, err = show(placebo, l); err != nil {
			return "", "", err
		}
	}
	if len(placebo) < len(cited) {
		return "", "", nil
	}
	placebo = strings.ToValidUTF8(placebo[:len(cited)], "")
	return cited, placebo + strings.Repeat("\n", len(cited)-len(placebo)), nil
}

// Check the panel order against first-parent history before fitting any ranking. Each earlier
// lesson's entire fix must already be in the target's base, including for the placebo.
func (d lessonDocument) checkOrder(panel panelDocument, search artifact.ID, history []string) error {
	next := 0
	for _, r := range panel.Repairs {
		if r.Case == nil {
			continue
		}
		if next >= len(d.Lessons) {
			return errors.New("incomplete wave one lessons")
		}
		l := d.Lessons[next]
		at := slices.Index(history, l.Base)
		if l.Wave != panel.Wave || l.Rank != r.Rank || l.Base != r.Case.Base || l.Evidence != search ||
			l.Invariant != strings.Join(r.Undo, " ") || l.Symptom == "" || at < 0 || at+1 >= len(history) || history[at+1] != l.Commit {
			return fmt.Errorf("lesson %d does not follow the frozen repair history", r.Rank)
		}
		history = history[at+1:]
		next++
	}
	if next != len(d.Lessons) {
		return errors.New("lessons outside wave one")
	}
	return nil
}

// The scoped reading binds the exact listings, neighbors, checks and controls. Reuse it verbatim
// where neither window fits. Put those attempts first so the ordinary checkpoint resumes after them.
func planLessons(ctx context.Context, store artifact.Reader, root string, protocol presenceProtocol, table scopeDocument, panel panelDocument, placebo bool) (searchPlan, error) {
	run := table.Run
	if run == nil || run.Protocol.Rule != scopedRule || !protocol.identical(run.Protocol) || run.Attempts != 41 {
		return searchPlan{}, errors.New("lessons require the qualified scoped worker and its 41 repairs")
	}
	base, err := artifact.RequireJSON[presenceReading](ctx, store, presenceEvidence, run.Receipt)
	if err != nil {
		return searchPlan{}, err
	}
	if err := base.verify(run.Protocol); err != nil || len(base.Cases) != run.Attempts || base.CardWall != scopedCardWall {
		return searchPlan{}, errors.Join(err, errors.New("changed scoped reading or cost"))
	}
	audit := solveAudit{Rule: auditRule, Reading: run.Receipt, Reviews: artifact.SHA256Hex(reviewsHeld), Solves: run.Audited}
	if id, err := artifact.JSONID(artifact.KindEvidence, audit); err != nil || id != run.Audit || len(run.Audited) != base.Solved {
		return searchPlan{}, errors.Join(err, errors.New("changed scoped audit"))
	}
	held, err := heldLessons()
	if err != nil {
		return searchPlan{}, err
	}
	d, err := artifact.RequireJSON[lessonDocument](ctx, store, lessonEvidence, held.Document)
	if err != nil || d.Panel != panel.Panel || d.Rule != lessonRule || len(d.Lessons) != held.Lessons || len(d.Lessons) == 0 {
		return searchPlan{}, errors.Join(err, errors.New("missing or changed wave one lessons"))
	}
	history, err := gitauthority.Query(ctx, root, "rev-list", "--first-parent", "--reverse", d.Lessons[0].Base+"^.."+d.Lessons[len(d.Lessons)-1].Commit)
	if err != nil {
		return searchPlan{}, err
	}
	if err := d.checkOrder(panel, table.Search, strings.Fields(string(history))); err != nil {
		return searchPlan{}, err
	}
	patches := map[string][]byte{}
	diff := func(l repairLesson) ([]byte, error) {
		if patch, ok := patches[l.Base]; ok {
			return patch, nil
		}
		patch, err := gitauthority.Query(ctx, root, append([]string{"diff", "--no-renames", l.Base, l.Commit, "--"}, l.Paths...)...)
		if err != nil || artifact.SHA256Hex(patch) != l.Fix {
			return nil, errors.Join(err, fmt.Errorf("changed lesson diff at rank %d", l.Rank))
		}
		patches[l.Base] = patch
		return patch, nil
	}
	var plan searchPlan
	var windows [][2]string
	for i, c := range base.Cases {
		at := slices.IndexFunc(d.Lessons, func(l repairLesson) bool { return l.Base == c.Base })
		if at < 0 {
			return searchPlan{}, fmt.Errorf("no lesson for scoped base %s", c.Base)
		}
		own := d.Lessons[at]
		files, err := repairFiles(ctx, root, presenceCase{Base: c.Base, solution: own.Commit})
		if err != nil {
			return searchPlan{}, err
		}
		base.Cases[i].solution, base.Cases[i].tests = own.Commit, files.tests
		task := lessonTask{Wave: own.Wave, Rank: own.Rank, Tests: strings.Fields(own.Invariant), Output: own.Symptom}
		early, err := d.admitted(task, func(names []string) (map[string]bool, error) { return declaredTests(ctx, root, c.Base, names) })
		if err != nil {
			return searchPlan{}, err
		}
		cited, other, err := lessonTexts(early, task, c.Paths, protocol.inputLimit()/4, diff)
		if err != nil {
			return searchPlan{}, err
		}
		windows = append(windows, [2]string{cited, other})
	}
	for _, reuse := range []bool{true, false} {
		for i, pair := range windows {
			if (pair[0] == "") != reuse {
				continue
			}
			a := base.Attempts[i]
			if reuse {
				plan.reused, plan.sources = append(plan.reused, a), append(plan.sources, run.Receipt)
			}
			text := pair[0]
			if placebo {
				text = pair[1]
			}
			plan.cases = append(plan.cases, base.Cases[i])
			plan.streams = append(plan.streams, a.PositiveStreams)
			plan.windows = append(plan.windows, text)
		}
	}
	if len(plan.reused) == len(plan.cases) {
		return searchPlan{}, errors.New("no wave one repair admits a matched window")
	}
	// Bind both windows together. Switching the rule alone then identifies the exact paired arm.
	id, err := artifact.JSONID(artifact.KindProfile, []any{held.Document, run.Receipt, run.Audit, windows})
	plan.shown = id.DigestHex()
	return plan, err
}

// cited is reply with text placed first in the worker's window, in the place of the excerpts it displaces. The text
// is cut to one excerpt's share of the window, a quarter (repair_source.go cuts four), and the task's own excerpts,
// which come best first, are kept from the front while they fit beside it: three quarters of the window stay for the
// task's source whatever is cited. Two texts of one length leave the same excerpts, so a cited lesson and a placebo
// differ in what they say and not in how much source the worker sees. First in the window, the text is the last
// thing an overfull prompt drops (nativeRepairTurn). No text is the reply unchanged.
func cited(reply repairReply, text string) repairReply {
	if text == "" {
		return reply
	}
	return func(ctx context.Context, offered []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
		text := strings.ToValidUTF8(text[:min(len(text), q.inputBytes/4)], "")
		kept, size := 0, len(text)
		for kept < len(q.pages) && size+len(q.pages[kept]) <= q.inputBytes {
			size += len(q.pages[kept])
			kept++
		}
		q.pages = append([]string{text}, q.pages[:kept]...)
		return reply(ctx, offered, q)
	}
}

// The scoped receipt 6859edb8 measured card occupancy across every attempt. Its individual wall times
// include host preparation too, so charging all of a reused attempt's wall is conservative.
// Audits happen after releasing the card. Retain their cost separately, even on withdrawals.
const scopedCardWall time.Duration = 4494122316566

type lessonPrice struct {
	Search, SearchAudit                            artifact.ID
	SearchRetained                                 int
	SearchWall, SearchCardPerFix                   time.Duration
	Gained, Lost, Tied, Net, Retained              int
	ReusedWall, ChargedWall, CardPerFix, AuditWall time.Duration
	WithinBudget, Qualifies                        bool
}

func (s searchPlan) checkReuse(p presenceReading) error {
	if !slices.Equal(s.sources, p.Reused) || len(s.reused) > len(p.Attempts) || !reflect.DeepEqual(s.reused, p.Attempts[:len(s.reused)]) {
		return errors.New("the reused attempts differ from the scoped search")
	}
	return nil
}

func (e presenceExport) price(run *searchBaseline) (*lessonPrice, error) {
	p, audit := e.Reading, e.Audit
	if run == nil || len(p.Attempts) != run.Attempts || audit == nil || audit.Reading != e.Receipt || audit.Rule != auditRule ||
		audit.Reviews != artifact.SHA256Hex(reviewsHeld) || len(audit.Solves) != p.Solved {
		return nil, errors.New("missing or incompatible wave one audit")
	}
	if id, err := artifact.JSONID(artifact.KindEvidence, audit); err != nil || id != e.AuditReceipt {
		return nil, errors.Join(err, errors.New("changed wave one audit receipt"))
	}
	price := &lessonPrice{Search: run.Receipt, SearchAudit: run.Audit, SearchWall: scopedCardWall}
	was := map[string]bool{}
	for _, solve := range run.Audited {
		was[solve.Base] = len(solve.Broke) == 0
		if was[solve.Base] {
			price.SearchRetained++
		}
	}
	if price.SearchRetained > 0 {
		price.SearchCardPerFix = price.SearchWall / time.Duration(price.SearchRetained)
	}
	next := 0
	for i, a := range p.Attempts {
		if i < len(p.Reused) {
			price.ReusedWall += a.Wall
		}
		kept := false
		if a.Outcome == "verified" {
			if next >= len(audit.Solves) || audit.Solves[next].Base != a.Base {
				return nil, fmt.Errorf("missing audit of %s", a.Base)
			}
			solve := audit.Solves[next]
			if !solve.Revision.Valid() || solve.Held <= 0 || len(solve.Streams) == 0 || solve.Wall <= 0 {
				return nil, fmt.Errorf("incomplete audit of %s", a.Base)
			}
			price.AuditWall += solve.Wall
			next++
			if kept = len(solve.Broke) == 0; kept {
				price.Retained++
			}
		}
		switch {
		case kept == was[a.Base]:
			price.Tied++
		case kept:
			price.Gained++
		default:
			price.Lost++
		}
		delete(was, a.Base)
	}
	if next != len(audit.Solves) || len(was) != 0 {
		return nil, errors.New("unpaired wave one solves")
	}
	price.Net = price.Gained - price.Lost
	price.ChargedWall = p.CardWall + price.ReusedWall
	if price.Retained > 0 {
		price.CardPerFix = price.ChargedWall / time.Duration(price.Retained)
	}
	price.WithinBudget = price.ChargedWall <= scopedCardWall
	price.Qualifies = price.WithinBudget && price.Net >= 4
	return price, nil
}

func lessonPath(roots dataroot.Roots, name string) string {
	return presencePath(roots, fmt.Sprintf("-%s-%s-wave1", name, freshWorker[:12]))
}

// A host check and the placebo admission read the same exported evidence. Recompute both
// receipts and the price and require the live aliases for this exact plan to agree.
func (s searchPlan) checkExport(ctx context.Context, store artifact.Reader, roots dataroot.Roots, protocol presenceProtocol, name string) (*lessonPrice, error) {
	series, err := artifact.JSONID(artifact.KindProfile, protocol)
	if err != nil {
		return nil, err
	}
	alias := "evaluation.worker-presence." + series.String()
	var e presenceExport
	if err := jsonfile.DecodeStrict(lessonPath(roots, name), &e); err != nil {
		return nil, err
	}
	if err := errors.Join(e.Reading.verify(protocol), s.checkReuse(e.Reading)); err != nil {
		return nil, err
	}
	if id, err := artifact.JSONID(artifact.KindEvidence, e.Reading); err != nil || id != e.Receipt {
		return nil, errors.Join(err, errors.New("changed wave one reading"))
	}
	for suffix, id := range map[string]artifact.ID{"": e.Receipt, ".audit": e.AuditReceipt} {
		live, found, err := store.ResolveAlias(ctx, alias+suffix)
		if err != nil || !found || live != id {
			return nil, errors.Join(err, fmt.Errorf("export differs from %s", alias+suffix))
		}
	}
	table, err := scopeTable(scopeHeld, scopeRule)
	if err != nil {
		return nil, err
	}
	price, err := e.price(table.Run)
	if err != nil {
		return nil, err
	}
	if e.Price == nil || *e.Price != *price || price.Retained != e.Reading.Solved-len(e.Stages.Withdrawn) {
		return nil, errors.New("changed wave one price or withdrawals")
	}
	return price, nil
}
