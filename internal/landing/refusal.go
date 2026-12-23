package landing

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"slices"
	"strings"
	"syscall"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testevidence"
	"overgo/internal/textcheck"
)

// Refusal classes a refused landing by the stage that refused it, the gate
// when none did, or a cause outside the change that the owner controls and
// the probe that passes once it has cleared.
type Refusal struct {
	Reference string `json:"reference"`
	Class     string `json:"class"`
	External  string `json:"external,omitzero"`
	Probe     string `json:"probe,omitzero"`
	// Recurrences counts the earlier refusals of the class: of the row, or
	// of any row for an external cause.
	Recurrences int `json:"recurrences,omitzero"`
	// Rules names the rules a refusal of the rules stage broke, so a rule
	// whose refusals are not defects can be counted, and found.
	Rules []string `json:"rules,omitzero"`
	// Cause is the full first line of the refusal's text past the gate's prefix, led by the edit or failing assertion:
	// what each plan review counts refusals by, to find the brittle ones, where the class names only the stage (SQA-642).
	Cause string `json:"cause,omitzero"`
	// DryRun says a dry run made the refusal and no commit attempt (check-refusals/do). A change is tried in dry runs
	// before its commit, so what refuses changes most refuses them there: on 2026-11-28 five rule failures were all a
	// dry run's, and the worklist, which counted attempts alone, showed none of them.
	DryRun bool `json:"dry_run,omitzero"`
	// By names what made the refusal, read from its whole text as it is classed (madeBy): the worklist counts by it.
	By []string `json:"by,omitzero"`
	// RunStarted identifies the gate run (spent.Started) that produced this refusal
	// so loop and kill-sweeps never append a duplicate row for the same run.
	RunStarted time.Time `json:"run_started,omitzero"`
}

// stageRules are the rules the rules stage holds a change to, each by its
// name and a phrase its refusal carries, which no other rule's does.
var stageRules = []struct{ name, phrase string }{
	{"style", "new Go style findings"},
	{"legacy-forms", "new sort.Slice"},
	{"weakened-checks", weakensACheck},
	{"package-state", "runs the module's code as its package initializes"},
	{"error-branch", "unanswered error branch"},
	{"number-provenance", "has no provenance (written at "},
	{"roundoff", "duplicate roundoff"},
	{"import-boundary", "drop the first import of the chain"},
	{"kernel-manifest", "kernel manifest: "},
}

const (
	// gateClass is a refusal no stage made: the gate did not build, or it
	// refused before or after its checks.
	gateClass = "gate"
	// quarantineClass is a built binary the host's antivirus removed.
	quarantineClass = "quarantine"
	// quarantined is ERROR_VIRUS_INFECTED, whose text a build prints when
	// Windows quarantined its output.
	quarantined syscall.Errno = 225
)

// Classify classes a refusal from the text the gate, or its build, reported.
func Classify(reference, refusal string) Refusal {
	if strings.Contains(refusal, quarantined.Error()) {
		return Refusal{Reference: reference, Class: quarantineClass, Probe: "go build -o <scratch>/gate ./cmd/gate",
			External: "Windows Defender quarantined a binary the landing built; an exclusion or a false-positive submission is the owner's action"}
	}
	classified := Refusal{Reference: reference, Class: gateClass}
	_, stage, _ := strings.Cut(refusal, stagePrefix)
	cause, rest, _ := strings.Cut(cmp.Or(stage, refusal), "\n")
	classified.Cause = saidFirst(strings.TrimSpace(cause), rest)
	// The stage space is none of checks, and what it refuses is the machine, not the change.
	if strings.HasPrefix(stage, spaceClass+":") {
		classified.Class, classified.Probe = spaceClass, "go run ./cmd/gate -plan <item>/<step> -message-file - -preflight"
		classified.External = "the volume a commit's checks write to has less free space than their floor, or its free space could not be read; freeing it is the owner's action, and go run ./cmd/loop -leftovers lists what can be removed"
	}
	for _, check := range (&landing{}).checks() {
		if strings.HasPrefix(stage, check.name+":") {
			classified.Class = check.name
		}
	}
	if classified.Class == "rules" {
		for _, rule := range stageRules {
			if strings.Contains(stage, rule.phrase) && !slices.Contains(classified.Rules, rule.name) {
				classified.Rules = append(classified.Rules, rule.name)
			}
		}
	}
	classified.By = madeBy(refusal)
	return classified
}

// styleKinds are the kinds of the style findings a line of the rules stage lists, each said as a word of its file,
// its line, its kind and what it names with colons between (internal/p/p.go:57:initialism:LoadUrl).
func styleKinds(said string) []string {
	var kinds []string
	for word := range strings.FieldsSeq(said) {
		parts := strings.Split(word, ":")
		if len(parts) < 4 || !strings.HasSuffix(parts[0], ".go") {
			continue
		}
		if textcheck.Only(parts[1], textcheck.Digits) {
			kinds = append(kinds, parts[2])
		}
	}
	return kinds
}

// madeBy names what made a refusal, from every line of its text that a stage opens: of the rules stage each rule it
// names, a style finding by its kind (style initialism); of a stage whose run failed tests each of them, as "package:
// test", or the package where more than one of its tests failed (rolledUp); and a stage that names neither by its own
// name. A dry run that went on past a failure has a line for each stage that failed, and each is read.
func madeBy(refusal string) []string {
	var by []string
	add := func(name string) {
		if !slices.Contains(by, name) {
			by = append(by, name)
		}
	}
	stages := (&landing{}).checks()
	for line := range strings.Lines(refusal) {
		_, said, found := strings.Cut(line, stagePrefix)
		if !found {
			continue
		}
		at := slices.IndexFunc(stages, func(check check) bool { return strings.HasPrefix(said, check.name+":") })
		if at < 0 {
			continue
		}
		named := len(by)
		if stages[at].name == "rules" {
			for _, kind := range styleKinds(said) {
				add("style " + kind)
			}
			for _, rule := range stageRules {
				if strings.Contains(said, rule.phrase) && !(rule.name == "style" && len(by) > named) {
					add(rule.name)
				}
			}
		}
		if _, failed, tests := strings.Cut(said, testevidence.FailedTests); tests {
			names, _ := testevidence.SummaryTests(failed)
			for _, name := range names {
				add(name)
			}
		}
		if len(by) == named {
			add(stages[at].name)
		}
	}
	return rolledUp(by)
}

// rolledUp is what made one refusal, names, with the failing tests of each package that failed more than one test
// rolled up to the package, each name once: a package whose one test failed, or its subtests, keeps the test's exact
// "package: test" name. One refusal's 556 failing tests of internal/cuda/executor had been 556 entries of the
// worklist, each with the refusal's cause, 89% of status.json, and status printed each of them (SQA-743).
func rolledUp(names []string) []string {
	tests := map[string]map[string]bool{}
	for _, name := range names {
		if pkg, test, isTest := strings.Cut(name, testNamed); isTest {
			top, _, _ := strings.Cut(test, "/")
			if tests[pkg] == nil {
				tests[pkg] = map[string]bool{}
			}
			tests[pkg][top] = true
		}
	}
	var rolled []string
	listed := map[string]bool{}
	for _, name := range names {
		if pkg, _, isTest := strings.Cut(name, testNamed); isTest && len(tests[pkg]) > 1 {
			name = pkg
		}
		if !listed[name] {
			listed[name] = true
			rolled = append(rolled, name)
		}
	}
	return rolled
}

// testNamed parts a failed test's package from its name, "package: Test...", in the failed tests a stage lists.
const testNamed = ": Test"

// editSaid opens the edit a refusal says, which leads its cause.
const editSaid = "edit: "

// saidFirst is a refusal's first line led by the edit its text says (single-source/edits-said): the edit a rule names
// after its finding, or, for failed tests, the first failing test's last assertion, which says what it found and where;
// a line that says none stands as it is.
func saidFirst(first, rest string) string {
	if before, edit, found := strings.Cut(first, editSaid); found {
		return editSaid + strings.TrimSuffix(strings.TrimSpace(edit), ")") + "; " + strings.TrimRight(strings.TrimSpace(before), " (")
	}
	if strings.Contains(first, testevidence.FailedTests) {
		var assertion string
		for line := range strings.Lines(rest) {
			line = strings.TrimSpace(line)
			if assertion != "" && strings.HasPrefix(line, "--- FAIL") {
				break
			}
			if file, _, found := strings.Cut(line, ": "); found && strings.Contains(file, "_test.go:") {
				assertion = line
			}
		}
		if assertion != "" {
			return editSaid + assertion + "; " + first
		}
	}
	return first
}

// stateRecords reads the list the trunk's checkout keeps as entry in its
// process state: where the list is kept, and the records it holds, none when
// it was never written.
func stateRecords[Record any](trunk processlock.Trunk, entry processlock.TrunkEntry) (record string, earlier []Record, err error) {
	if record, err = entry.Place(trunk); err != nil {
		return "", nil, err
	}
	if err := jsonfile.Decode(record, &earlier); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return "", nil, err
	}
	return record, earlier, nil
}

// keptRecords changes the list the trunk's checkout keeps as entry, one of the landing's two records, under the lock
// every writer of them takes (processlock.LandingRecordsLock): each writer had read the list, changed it and written
// it whole, so a landing, a dry run and the loop beside one another lost each other's entries (2026-12-08). The lock is
// waited for under ctx, the writer's run's, so a signal that ends the run ends the wait (SQA-736).
func keptRecords[Record any](ctx context.Context, trunk processlock.Trunk, entry processlock.TrunkEntry, change func(earlier []Record) []Record) error {
	path, err := processlock.LandingRecordsLock.Place(trunk)
	if err != nil {
		return err
	}
	lock, err := processlock.AcquireContext(ctx, path, clioptions.PrivateFileMode)
	if err != nil {
		return err
	}
	record, earlier, err := stateRecords[Record](trunk, entry)
	if err == nil {
		err = jsonfile.Write(record, change(earlier), clioptions.PrivateFileMode)
	}
	return errors.Join(err, lock.Close())
}

// RecordRefusal adds the refusal, its recurrences counted, to the trunk's record. A refusal carrying
// a RunStarted already recorded for the same reference is returned as recorded without adding a duplicate. The record
// is waited for under ctx.
func RecordRefusal(ctx context.Context, trunk processlock.Trunk, refusal Refusal) (Refusal, error) {
	_, runs, err := stateRecords[spent](trunk, processlock.LandingWaits)
	if err != nil {
		return refusal, err
	}
	err = keptRecords(ctx, trunk, processlock.LandingRefusals, func(earlier []Refusal) []Refusal {
		if at := slices.IndexFunc(earlier, refusal.sameRun); at >= 0 {
			refusal = earlier[at]
			return earlier
		}
		for _, past := range append(slices.Clone(earlier), killedRefusals(runs, earlier)...) {
			if past.DryRun == refusal.DryRun && past.Class == refusal.Class && (refusal.External != "" || sharesRow(past.Reference, refusal.Reference)) {
				refusal.Recurrences++
			}
		}
		return append(earlier, refusal)
	})
	return refusal, err
}

// sameRun says other records the run refusal does: the same reference, by a run that started at the same moment.
func (refusal Refusal) sameRun(other Refusal) bool {
	return !refusal.RunStarted.IsZero() && other.Reference == refusal.Reference && other.RunStarted.Equal(refusal.RunStarted)
}

// sharesRow says two landing references name a row in common, so a row's refusals and attempts are counted by the row
// whatever batch it was landed in: register/sqa-696,linux-baseline/machine-records was refused, landed again with two
// rows more, and read as a first pass (2026-12-08).
func sharesRow(one, other string) bool {
	rows := referenceRows(one)
	return slices.ContainsFunc(referenceRows(other), func(row string) bool { return slices.Contains(rows, row) })
}

// referenceRows are the rows a landing reference names, comma-separated.
func referenceRows(reference string) []string {
	var rows []string
	for row := range strings.SplitSeq(reference, ",") {
		rows = append(rows, strings.TrimSpace(row))
	}
	return rows
}

// killedRefusals are the refusals of the runs whose process ended without finishing (killed or interrupted), each at
// the stage it had reached, that no refusal recorded names by its reference and start. They are read, never written:
// reading had swept them into both records, unlocked, beside the writers (2026-12-08).
func killedRefusals(runs []spent, recorded []Refusal) []Refusal {
	var killed []Refusal
	for _, run := range runs {
		if !run.Ended.IsZero() || run.Outcome == outcomeLanded || processcontrol.Running(run.Process, run.Began) {
			continue
		}
		stage := cmp.Or(run.Outcome, gateClass)
		refusal := Refusal{
			Reference:  run.Reference,
			Class:      stage,
			Cause:      fmt.Sprintf("%s: landing process %d %s", stage, run.Process, endedUnfinished),
			DryRun:     run.Kind == kindPreflight,
			By:         []string{stage},
			RunStarted: run.Started,
		}
		if !slices.ContainsFunc(recorded, refusal.sameRun) {
			killed = append(killed, refusal)
		}
	}
	return killed
}

// endedUnfinished says, in a refusal read for a run ended from outside, how it ended: the history puts it down to that.
const endedUnfinished = "ended without finishing (interrupted or killed)"

// ReadRefusals returns the refusals the trunk's checkout records, and one for each run ended without finishing
// (killedRefusals). It writes nothing.
func ReadRefusals(trunk processlock.Trunk) ([]Refusal, error) {
	_, refusals, err := stateRecords[Refusal](trunk, processlock.LandingRefusals)
	if err != nil {
		return nil, err
	}
	_, runs, err := stateRecords[spent](trunk, processlock.LandingWaits)
	if err != nil {
		return nil, err
	}
	return append(refusals, killedRefusals(runs, refusals)...), nil
}

// WorkItem is a rule or test on the worklist: the refusals it made, how many of them said the edit that clears them,
// which the tool could make instead, and the latest one's cause.
type WorkItem struct {
	By       string `json:"by"`
	Refusals int    `json:"refusals"`
	// DryRuns are those of the refusals a dry run made.
	DryRuns int    `json:"dry_runs,omitzero"`
	Edits   int    `json:"edits,omitzero"`
	Latest  string `json:"latest"`
	// Production, Tests and Other count those of the refusals whose row then landed, by what the landed tree changed
	// from the refused one: production Go, else test Go and no production, else neither (Repaired). A
	// refusal that no production change followed found no defect in production code.
	Production int `json:"then_production,omitzero"`
	Tests      int `json:"then_tests,omitzero"`
	Other      int `json:"then_other,omitzero"`
}

// Repaired counts for each entry of list what followed its refusals (WorkItem.Production): a refused run that kept its
// tree is paired with the next landed run of a row it shares, and the two trees' changed paths say which kind of file
// the refusal moved. A refusal whose run kept no tree, whose row has not landed, or whose tree the repository no longer
// holds, read by the plan each tree carries, is counted in none of the three.
func Repaired(ctx context.Context, trunk processlock.Trunk, list []WorkItem) error {
	refusals, err := ReadRefusals(trunk)
	if err != nil {
		return err
	}
	_, recorded, err := stateRecords[spent](trunk, processlock.LandingWaits)
	if err != nil {
		return err
	}
	runs := settled(recorded)
	slices.SortStableFunc(runs, func(a, b spent) int { return a.Started.Compare(b.Started) })
	followed, refused, trees := map[string][2]string{}, map[string][]spent{}, []string{}
	for _, run := range runs {
		for _, row := range referenceRows(run.Reference) {
			switch run.Outcome {
			case outcomePreflight:
			case outcomeLanded:
				for _, earlier := range refused[row] {
					if earlier.Tree != "" && run.Tree != "" {
						followed[runKey(earlier.Reference, earlier.Started)] = [2]string{earlier.Tree, run.Tree}
						trees = append(trees, earlier.Tree+":"+plan.Path, run.Tree+":"+plan.Path)
					}
				}
				delete(refused, row)
			default:
				refused[row] = append(refused[row], run)
			}
		}
	}
	held, err := gitauthority.Objects(ctx, trunk.Checkout(), trees)
	if err != nil {
		return err
	}
	at := map[string]int{}
	for i, item := range list {
		at[item.By] = i
	}
	moved := map[[2]string]int{}
	for _, refusal := range refusals {
		pair, paired := followed[runKey(refusal.Reference, refusal.RunStarted)]
		_, first := held[pair[0]+":"+plan.Path]
		_, last := held[pair[1]+":"+plan.Path]
		if !paired || !first || !last || refusal.Cause == "" {
			continue
		}
		kind, read := moved[pair]
		if !read {
			paths, err := gitauthority.Query(ctx, trunk.Checkout(), "diff", "--name-only", pair[0], pair[1])
			if err != nil {
				return err
			}
			for path := range strings.Lines(string(paths)) {
				switch path = strings.TrimSpace(path); {
				case !strings.HasSuffix(path, ".go"):
				case !strings.HasSuffix(path, "_test.go"):
					kind = 2
				default:
					kind = max(kind, 1)
				}
			}
			moved[pair] = kind
		}
		for _, by := range refusedBy(refusal) {
			if i, listed := at[by]; listed {
				*[]*int{&list[i].Other, &list[i].Tests, &list[i].Production}[kind]++
			}
		}
	}
	return nil
}

// Worklist lists the refusals the trunk's record keeps a cause for by what made each, most first: a refusal of the
// rules stage by its rules, one of failed tests by each test, or by the package where more than one of its tests
// failed (rolledUp), and any other by its stage. Of each the question is what its refusals prevented: if nothing, it
// goes; otherwise its fix moves into the fix stage (the owner's review, 2026-11-12). The record kept no cause before
// session-leftovers/ended-session, so those refusals are not listed.
func Worklist(trunk processlock.Trunk) ([]WorkItem, error) {
	refusals, err := ReadRefusals(trunk)
	if err != nil {
		return nil, err
	}
	return worklistOf(refusals), nil
}

// RulesRefusingNow are the worklist's entries a rule of the rules stage made, counted over the refusals since the newest
// measurement run began, most first, and when that was: what a session about to write a change can be told before the
// gate tells it. Since the run of 2026-12-21 two rules, number-provenance and error-branch, made 37 of 114 refusals,
// and neither the dispatch nor skill.md named them, so each session met them as a refusal.
func RulesRefusingNow(trunk processlock.Trunk) ([]WorkItem, time.Time, error) {
	refusals, err := ReadRefusals(trunk)
	if err != nil {
		return nil, time.Time{}, err
	}
	run, _, err := plan.ReadMeasurementRun(trunk)
	if err != nil {
		return nil, time.Time{}, err
	}
	refusals = slices.DeleteFunc(refusals, func(refusal Refusal) bool { return len(refusal.Rules) == 0 || refusal.RunStarted.Before(run.Started) })
	ruled := map[string]bool{}
	for _, refusal := range refusals {
		for _, rule := range refusal.Rules {
			ruled[rule] = true
		}
	}
	list := slices.DeleteFunc(worklistOf(refusals), func(item WorkItem) bool {
		rule, _, _ := strings.Cut(item.By, " ")
		return !ruled[rule]
	})
	return list, run.Started, nil
}

// worklistOf lists refusals by what made each, most first (Worklist).
func worklistOf(refusals []Refusal) []WorkItem {
	var list []WorkItem
	listed := map[string]int{}
	for _, refusal := range refusals {
		if refusal.Cause == "" {
			continue
		}
		for _, by := range refusedBy(refusal) {
			at, found := listed[by]
			if !found {
				at, listed[by] = len(list), len(list)
				list = append(list, WorkItem{By: by})
			}
			list[at].Refusals++
			if refusal.DryRun {
				list[at].DryRuns++
			}
			list[at].Latest = refusal.Cause
			if strings.HasPrefix(refusal.Cause, editSaid) {
				list[at].Edits++
			}
		}
	}
	slices.SortStableFunc(list, func(left, right WorkItem) int { return right.Refusals - left.Refusals })
	return list
}

// refusedBy names what made a refusal: what its record says made it, else its rules, else each test it names failed,
// else its stage; the failing tests of a package that failed more than one rolled up to the package (rolledUp), as a
// record written before they were names them each.
func refusedBy(refusal Refusal) []string {
	_, summary, _ := strings.Cut(refusal.Cause, testevidence.FailedTests)
	tests, interrupted := testevidence.SummaryTests(summary)
	if len(refusal.By) > 0 {
		if len(interrupted) == 0 {
			return rolledUp(refusal.By)
		}
		// Old records counted unfinished siblings, sometimes rolling up
		// the whole package. Recover its tests from the retained cause.
		affected := map[string]bool{}
		for _, name := range interrupted {
			pkg, _, _ := strings.Cut(name, ": ")
			affected[pkg] = true
		}
		for _, name := range refusal.By {
			pkg, _, _ := strings.Cut(name, ": ")
			if !affected[pkg] {
				tests = append(tests, name)
			}
		}
	} else if len(refusal.Rules) > 0 {
		return refusal.Rules
	}
	if len(tests) == 0 {
		return []string{refusal.Class}
	}
	return rolledUp(tests)
}

// lastRefusedPackages returns the module-relative package paths (such as
// "./internal/latentimage") named by the most recent lanes refusal for
// reference in the trunk's refusal record, so fail-fast ordering retries them first.
func lastRefusedPackages(trunk processlock.Trunk, reference string) (map[string]bool, error) {
	if reference == "" {
		return nil, nil
	}
	_, refusals, err := stateRecords[Refusal](trunk, processlock.LandingRefusals)
	if err != nil {
		return nil, err
	}
	for _, refusal := range slices.Backward(refusals) {

		if !sharesRow(refusal.Reference, reference) || refusal.Class != "lanes" {
			continue
		}
		packages := map[string]bool{}
		for _, entry := range refusedBy(refusal) {
			pkg, _, _ := strings.Cut(entry, ":")
			pkg = strings.TrimSpace(strings.TrimPrefix(pkg, "overgo/"))
			if pkg != "" && !strings.ContainsAny(pkg, " \t") {
				packages["./"+pkg] = true
			}
		}
		return packages, nil
	}
	return nil, nil
}
