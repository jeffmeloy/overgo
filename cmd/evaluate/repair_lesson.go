package main

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/overgodb"
)

// A lesson is what a verified repair leaves for a later one. It is made from records that already stand, and from
// nothing a model wrote for it: the panel's case, the archive's ledger, the search's reading and audit, and the
// trunk's history. The document is addressed by its content, so one distilled again from the same records is the
// same document, and a lookup pinned to a document reads a fixed index whatever is distilled after it.
const lessonRule = "a lesson for every scorable repair of wave 1, in rank order: the base, the failing output of the base's checks as the search's reading holds it, the names of the tests that failed, the digests of the known repair's production diff and of its checks, and the reading as evidence; beside them the known repair with its files, its author, its gate cost and the audited revision of the local worker's own verified patch where one stood; a lookup admits the lessons before a task in the panel's order that are not withdrawn and of which the task's base still declares a failing test, and fits its statistics on those alone"

// lessonCitations is the most a lookup cites: the worker's window is cut into four excerpts (repair_source.go), and a
// citation takes the place of one.
const lessonCitations = 4

var lessonEvidence = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/repair-lessons/v1"}

//go:embed repair_lessons.json
var lessonsHeld []byte

// repairLesson holds the six fields of a distillation and, apart from them, where the repair came from. Its text is
// the trunk's known repair, which a hosted author wrote. Local is the audited revision of the local worker's own
// verified patch of the same repair, where one stood its audit: only such a lesson counts toward what the worker
// taught itself, and its credit is bound to the worker's edits and not to the hosted text. The fix is
// the digest of what git diff --no-renames says from Base to Commit of Paths, so a reader that shows it can hold it
// to the lesson.
type repairLesson struct {
	Base      string      `json:"base_commit"`
	Symptom   string      `json:"symptom"`
	Invariant string      `json:"invariant"`
	Fix       string      `json:"minimal_fix"`
	Check     string      `json:"independent_check"`
	Evidence  artifact.ID `json:"evidence"`

	Wave, Rank int
	Commit     string
	Paths      []string
	Author     string
	Cost       repairCost
	Local      artifact.ID `json:",omitzero"`
	Withdrawn  string      `json:",omitempty"`
}

type lessonDocument struct {
	Panel, Rule string
	Lessons     []repairLesson
}

// lessonReceipt is what the repository keeps of the lessons: the bases withdrawn and why, the document's receipt and
// its counts, and the wave read against itself. Of the repairs asked, Related had a lesson before them whose known
// repair changed a file theirs changes. First counts where the first citation was such a lesson, Recent where the
// latest lesson was, which is what no lookup at all would cite, and Missed where one stood and none was cited.
type lessonReceipt struct {
	Panel, Rule                           string
	Withdrawn                             map[string]string `json:",omitempty"`
	Document                              artifact.ID       `json:",omitzero"`
	Lessons, Local                        int               `json:",omitempty"`
	Asked, Related, First, Recent, Missed int               `json:",omitempty"`
}

// heldLessons reads the kept receipt and holds it to its rule.
func heldLessons() (lessonReceipt, error) {
	var held lessonReceipt
	decoder := json.NewDecoder(bytes.NewReader(lessonsHeld))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&held); err != nil {
		return held, err
	}
	if held.Panel != presencePanel || held.Rule != lessonRule {
		return held, errors.New("the lessons were kept under another panel or rule")
	}
	return held, nil
}

// distill makes a lesson of each scorable repair of the panel's wave. diff reads the known repair's change to the
// files a patch may change.
func distill(panel panelDocument, tasks []repairTask, ledger []repairLedger, reading presenceReading, run searchBaseline, withdrawn map[string]string, diff func(base, commit string, paths []string) ([]byte, error)) (lessonDocument, error) {
	d := lessonDocument{Panel: panel.Panel, Rule: lessonRule}
	said := map[string]string{}
	for _, a := range reading.Attempts {
		said[a.Base] = strings.TrimSpace(a.UndoOutput)
	}
	var wave []int
	for at, task := range tasks {
		if task.Wave == panel.Wave {
			wave = append(wave, at)
		}
	}
	taken := 0
	for _, r := range panel.Repairs {
		if r.Case == nil {
			continue
		}
		if r.Rank >= len(wave) || tasks[wave[r.Rank]].Base != r.Case.Base || said[r.Case.Base] == "" || len(r.Undo) == 0 {
			return d, fmt.Errorf("rank %d is not a repair the reading failed on its base", r.Rank)
		}
		key := ledger[wave[r.Rank]]
		patch, err := diff(r.Case.Base, key.Commit, r.Case.Paths)
		if err != nil || len(patch) == 0 {
			return d, errors.Join(err, fmt.Errorf("rank %d's known repair changes none of its files", r.Rank))
		}
		l := repairLesson{
			Base: r.Case.Base, Symptom: said[r.Case.Base], Invariant: strings.Join(r.Undo, " "),
			Fix: artifact.SHA256Hex(patch), Check: artifact.SHA256Hex([]byte(strings.Join(r.Case.Checks, "\n"))), Evidence: run.Receipt,
			Wave: panel.Wave, Rank: r.Rank, Commit: key.Commit, Paths: r.Case.Paths, Author: key.Proposer, Cost: key.Cost,
			Withdrawn: withdrawn[r.Case.Base],
		}
		for _, solve := range run.Audited {
			if solve.Base == l.Base && len(solve.Broke) == 0 {
				l.Local = solve.Revision
			}
		}
		if l.Withdrawn != "" {
			taken++
		}
		d.Lessons = append(d.Lessons, l)
	}
	if taken != len(withdrawn) {
		return d, errors.New("a withdrawal names no lesson of the wave, or gives no reason")
	}
	return d, nil
}

// lessonTask is what a lookup knows of a task: its place in the panel, and the tests that fail on its base with what
// they said.
type lessonTask struct {
	Wave, Rank int
	Tests      []string
	Output     string
}

// admitted are the lessons a lookup for the task may read: learned before it in the panel's order, which is the
// trunk's, not withdrawn, and with a failing test the task's base still declares, as stands reads it. A lesson whose
// tests the trunk has since deleted holds an invariant nobody keeps, and has expired.
func (d lessonDocument) admitted(task lessonTask, stands func(names []string) (map[string]bool, error)) ([]repairLesson, error) {
	var early []repairLesson
	var names []string
	for _, l := range d.Lessons {
		if l.Withdrawn == "" && (l.Wave < task.Wave || l.Wave == task.Wave && l.Rank < task.Rank) {
			early = append(early, l)
			names = append(names, strings.Fields(l.Invariant)...)
		}
	}
	if len(early) == 0 {
		return nil, nil
	}
	declared, err := stands(names)
	if err != nil {
		return nil, err
	}
	return slices.DeleteFunc(early, func(l repairLesson) bool {
		return !slices.ContainsFunc(strings.Fields(l.Invariant), func(name string) bool { return declared[name] })
	}), nil
}

// citation names a lesson by its base, with whether it failed a test the task fails and its score.
type citation struct {
	Base  string
	Exact bool
	Score float64
}

// cite ranks the admitted lessons for a task and cites the first few: those that failed a test the task fails, then
// by the BM25 of the task's failing names and output over each lesson's symptom, invariant and the paths its repair
// touched, ties by base. A failing output names files, and a lesson whose repair touched them is the one wanted:
// over wave 1 the paths took the lookups that cite no lesson sharing a file with the task from 11 to 5 of the 50
// that admit one. The scores are fitted on the admitted lessons alone, so a lesson that is not admitted, a sealed
// wave's or a withdrawn or expired one, cannot move a ranking by standing in the document.
func cite(index *curation.LexicalIndex, admitted []repairLesson, task lessonTask, limit int) []citation {
	documents, tests := map[string]string{}, map[string][]string{}
	for _, l := range admitted {
		documents[l.Base], tests[l.Base] = l.Symptom+" "+l.Invariant+" "+strings.Join(l.Paths, " "), strings.Fields(l.Invariant)
	}
	index.Fit(documents)
	var exact, cited []citation
	for _, hit := range index.Rank(repairWords(task.Output + " " + strings.Join(task.Tests, " "))) {
		if slices.ContainsFunc(tests[hit.Name], func(name string) bool { return slices.Contains(task.Tests, name) }) {
			exact = append(exact, citation{hit.Name, true, hit.Score})
		} else {
			cited = append(cited, citation{Base: hit.Name, Score: hit.Score})
		}
	}
	cited = append(exact, cited...)
	return cited[:min(limit, len(cited))]
}

// distillLessons distills the first wave's lessons, keeps the document in the store where it is not the one kept
// there, and reads the wave against itself: each repair looks up the lessons before it, at its own base. It prints
// the receipt the repository keeps. Run again on the same records it keeps nothing and prints the same.
func distillLessons(ctx context.Context) (err error) {
	held, err := heldLessons()
	if err != nil {
		return err
	}
	panel, err := frozenPanel()
	if err != nil {
		return err
	}
	search, err := heldSearch()
	if err != nil {
		return err
	}
	if search.Run == nil {
		return errors.New("no search of the panel is kept")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	db, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, db.Close()) }()
	tasks, ledger, err := repairWave(ctx, db)
	if err != nil {
		return err
	}
	reading, err := artifact.RequireJSON[presenceReading](ctx, db, presenceEvidence, search.Run.Receipt)
	if err != nil {
		return err
	}
	root, err := os.Getwd()
	if err != nil {
		return err
	}
	d, err := distill(panel, tasks, ledger, reading, *search.Run, held.Withdrawn, func(base, commit string, paths []string) ([]byte, error) {
		return gitauthority.Query(ctx, root, append([]string{"diff", "--no-renames", base, commit, "--"}, paths...)...)
	})
	if err != nil {
		return err
	}
	record, err := artifact.JSONContent(lessonEvidence, d)
	if err != nil {
		return err
	}
	parent, err := artifact.ParseID(presencePanel)
	if err != nil {
		return err
	}
	alias := "evaluation.repair-lessons." + parent.DigestHex()[:12]
	previous, _, err := db.ResolveAlias(ctx, alias)
	if err != nil {
		return err
	}
	if previous != record.Descriptor.ID {
		if err := keepEvidence(ctx, roots.Store, "evaluation/repair-lessons/", record, alias, previous, search.Run.Receipt); err != nil {
			return err
		}
	}
	held = lessonReceipt{Panel: held.Panel, Rule: held.Rule, Withdrawn: held.Withdrawn, Document: record.Descriptor.ID, Lessons: len(d.Lessons)}
	index := curation.NewLexicalIndex(repairWords)
	for _, l := range d.Lessons {
		if l.Local.Valid() {
			held.Local++
		}
		shares := func(e repairLesson) bool {
			return slices.ContainsFunc(e.Paths, func(path string) bool { return slices.Contains(l.Paths, path) })
		}
		task := lessonTask{Wave: l.Wave, Rank: l.Rank, Tests: strings.Fields(l.Invariant), Output: l.Symptom}
		early, err := d.admitted(task, func(names []string) (map[string]bool, error) { return declaredTests(ctx, root, l.Base, names) })
		if err != nil {
			return err
		}
		if len(early) == 0 {
			continue
		}
		held.Asked++
		at := func(c citation) bool {
			return shares(early[slices.IndexFunc(early, func(e repairLesson) bool { return e.Base == c.Base })])
		}
		cited := cite(index, early, task, lessonCitations)
		if len(cited) > 0 && at(cited[0]) {
			held.First++
		}
		if shares(early[len(early)-1]) {
			held.Recent++
		}
		if slices.ContainsFunc(early, shares) {
			held.Related++
			if !slices.ContainsFunc(cited, at) {
				held.Missed++
			}
		}
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	return encoder.Encode(held)
}

// declaredTests reads which of the named tests the tree at a commit declares.
func declaredTests(ctx context.Context, root, commit string, names []string) (map[string]bool, error) {
	said, err := gitauthority.Matches(ctx, root, "grep", "-h", "-o", "-E", "^func ("+strings.Join(names, "|")+")\\(", commit, "--", "*_test.go")
	if err != nil {
		return nil, err
	}
	declared := map[string]bool{}
	for line := range strings.Lines(string(said)) {
		declared[strings.TrimSuffix(strings.TrimPrefix(strings.TrimSpace(line), "func "), "(")] = true
	}
	return declared, nil
}
