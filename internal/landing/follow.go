package landing

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"

	"overgo/internal/atomicfile"
	"overgo/internal/authoritylock"
	"overgo/internal/clioptions"
	"overgo/internal/gitauthority"
	"overgo/internal/plan"
	"overgo/internal/processlock"
)

// followedPlan is the lead's working plan, working, with the commit's own change to the tip's plan, held, made to it
// again. The steps the commit landed leave it, and each row's count gives up what the commit took from it. What the
// commit's plan adds to the tip's is added (follow-added/do): a row the commit added and left open goes where the
// commit's plan has it, after the nearest row before it that the lead's plan holds, a step the commit landed of such a
// row being none of the lead's to give up; and an added decision goes after the lead's. Refused: a commit whose plan
// changes the tip's in any other way, since a row the lead and the commit both edited has no one reading; a landed
// step the lead's plan no longer holds; and an added row or decision the lead's plan holds under the same name. Until
// 2026-11-29 a commit whose plan was not the tip's was refused beside an edited plan, so a merge, which lands as a row
// its own plan adds, waited for another session to commit its edit.
func (l *landing) followedPlan(working, held []byte) (plan.Plan, error) {
	var document, tip, planned plan.Plan
	var err error
	for _, read := range []struct {
		into *plan.Plan
		from []byte
	}{{&document, working}, {&tip, held}, {&planned, l.planned}} {
		if *read.into, err = plan.Parse(read.from); err != nil {
			return plan.Plan{}, err
		}
	}
	row := func(items []plan.Item, id string) int {
		return slices.IndexFunc(items, func(item plan.Item) bool { return item.ID == id })
	}
	// The decisions the tip's plan asks, and those the lead's holds, open or answered.
	asked, leads := map[string]bool{}, map[string]bool{}
	for _, decision := range tip.Decisions {
		asked[decision.ID] = true
	}
	for _, decision := range slices.Concat(document.Decisions, document.Answered) {
		leads[decision.ID] = true
	}
	// The commit's plan less the rows and the decisions it adds is the tip's, or the commit edits the plan itself.
	rest := planned
	rest.Items = slices.DeleteFunc(slices.Clone(planned.Items), func(item plan.Item) bool { return row(tip.Items, item.ID) < 0 })
	rest.Decisions = slices.DeleteFunc(slices.Clone(planned.Decisions), func(decision plan.Decision) bool { return !asked[decision.ID] })
	if same, err := samePlans(rest, tip); err != nil || !same {
		return plan.Plan{}, errors.Join(errors.New("the commit edits the plan itself"), err)
	}
	for _, item := range planned.Items {
		if row(tip.Items, item.ID) < 0 && row(document.Items, item.ID) >= 0 {
			return plan.Plan{}, fmt.Errorf("the commit adds the row %s, which the edited plan holds too", item.ID)
		}
	}
	named, err := rows(l.Ref)
	if err != nil {
		return plan.Plan{}, err
	}
	original := document
	for _, landed := range named {
		if row(tip.Items, landed.item) < 0 {
			continue
		}
		step, _ := plan.ExactStep(document, landed.item, landed.step)
		committed, _ := plan.ExactStep(planned, landed.item, landed.step)
		if step.RequiresWin != committed.RequiresWin {
			return plan.Plan{}, fmt.Errorf("the edited plan changes whether %s requires a win", landed)
		}
		if document, err = plan.Advance(document, landed.item, landed.step, l.results[landed.String()]); err != nil {
			return plan.Plan{}, err
		}
	}
	// A concurrent edit must neither release an unentered step nor silently
	// retire work that was never part of this trial's recorded decision.
	retired := document.Retired[len(original.Retired):]
	if len(retired) != len(l.trialRetirements) {
		return plan.Plan{}, errors.New("the edited plan changes which steps the trial retires")
	}
	for _, entry := range retired {
		item, step, _ := strings.Cut(entry.Row, "/")
		was, _ := plan.ExactStep(planned, item, step)
		now, _ := plan.ExactStep(original, item, step)
		if !slices.Contains(l.trialRetirements, entry) || !reflect.DeepEqual(was, now) {
			return plan.Plan{}, fmt.Errorf("the edited plan changes %s retired by this trial", entry.Row)
		}
	}
	document.Retired = original.Retired
	for at, item := range l.advanced.Items {
		if row(tip.Items, item.ID) >= 0 {
			continue
		}
		place := 0
		for before := at - 1; before >= 0 && place == 0; before-- {
			place = row(document.Items, l.advanced.Items[before].ID) + 1
		}
		document.Items = slices.Insert(document.Items, place, item)
	}
	for _, decision := range planned.Decisions {
		if asked[decision.ID] {
			continue
		}
		if leads[decision.ID] {
			return plan.Plan{}, fmt.Errorf("the commit adds the decision %s, which the edited plan holds too", decision.ID)
		}
		document.Decisions = append(document.Decisions, decision)
	}
	return document, nil
}

// planLeft is the working plan a landed commit leaves: the candidate's plan advanced past its rows, or, where the
// plan was written during the landing (the measurement loop files its gap rows under the lock the commit takes), what
// was written with the commit's own change made to it again (followedPlan), less the retirements and answers the
// commit's message carries. Until 2026-12-08 a plan written during the landing was left for the lead to reconcile by
// hand, and the landing read as refused (SQA-697).
func (l *landing) planLeft(held []byte) (plan.Plan, error) {
	if bytes.Equal(held, l.planned) {
		return l.advanced, nil
	}
	document, err := l.followedPlan(held, l.planned)
	if err != nil {
		return plan.Plan{}, err
	}
	carried, err := plan.Parse(l.planned)
	if err != nil {
		return plan.Plan{}, err
	}
	document.Retired = slices.DeleteFunc(document.Retired, func(retired plan.Retirement) bool {
		return slices.Contains(carried.Retired, retired)
	})
	document.Answered = slices.DeleteFunc(document.Answered, func(answered plan.Decision) bool {
		return slices.ContainsFunc(carried.Answered, func(decision plan.Decision) bool { return decision.ID == answered.ID })
	})
	return document, nil
}

// samePlans says two plans read alike, an empty list of rows or of decisions and none being one.
func samePlans(one, other plan.Plan) (bool, error) {
	var said [2][]byte
	for at, document := range []plan.Plan{one, other} {
		if len(document.Items) == 0 {
			document.Items = nil
		}
		if len(document.Decisions) == 0 {
			document.Decisions = nil
		}
		encoded, err := json.Marshal(document)
		if err != nil {
			return false, err
		}
		said[at] = encoded
	}
	return bytes.Equal(said[0], said[1]), nil
}

// trunkFollows prepares the trunk's own checkout to follow a commit made
// from another worktree, landed on the tip the checkout stands on, and
// returns what completes it: called with true once the trunk has moved, it
// writes the checkout forward; called with false, it gives up what it holds.
//
// What the lead has uncommitted in the checkout is kept. Its files, as git
// add -A stages them over the old tip, are merged onto the commit three ways,
// and a file the lead and the commit both changed otherwise refuses the
// commit here, by name, before the trunk moves. The plan is not merged as
// text, where a row removed beside a row edited would not merge: every commit
// changes it, removing its rows, and the lead edits it in place between
// commits. So the commit's own change to it is made again to the lead's
// working plan, its rows removed, what it took from their counts taken and
// the rows and decisions it added made to it (followedPlan). A working plan
// those rows cannot be taken from, or a commit that changes the plan in any
// other way while the lead's is edited, is refused. The checkout's plan
// lock is held from here until the checkout is written, so the plan command
// and the follow do not write the plan at once; while the plan's file holds
// the tip's for the merge, the lead's is kept beside it (planAside). The
// checkout's index follows the commit in the commit's paths alone.
func (l *landing) trunkFollows(ctx context.Context, landed string) (func(moved bool) error, error) {
	lock, err := authoritylock.AcquireContext(ctx, l.home.Checkout())
	if err != nil {
		return nil, err
	}
	refuse := func(err error) (func(bool) error, error) { return nil, errors.Join(err, lock.Close()) }
	environment := append(gitauthority.RepositoryEnvironment(), "GIT_INDEX_FILE="+filepath.Join(l.scratch, "trunk-index"))
	there := func(arguments ...string) (string, error) {
		output, err := l.run(ctx, environment, "git", gitauthority.WriterArguments(append([]string{"-C", l.home.Checkout()}, arguments...)...)...)
		return strings.TrimSpace(output), err
	}
	planPath := filepath.Join(l.home.Checkout(), filepath.FromSlash(plan.Path))
	working, err := os.ReadFile(planPath)
	if err != nil {
		return refuse(err)
	}
	held, err := gitauthority.Query(ctx, l.Repo, "cat-file", "blob", l.head+":"+plan.Path)
	if err != nil {
		return refuse(err)
	}
	var edited []byte
	if !bytes.Equal(working, held) {
		document, err := l.followedPlan(working, held)
		if err != nil {
			return refuse(fmt.Errorf("land: the trunk's checkout %s holds an edited plan that %s cannot be applied to; it is committed or put back there first: %w", l.home.Checkout(), l.Ref, err))
		}
		written := filepath.Join(l.scratch, "trunk-plan.json")
		if err := plan.Save(written, document); err != nil {
			return refuse(err)
		}
		if edited, err = os.ReadFile(written); err != nil {
			return refuse(err)
		}
	}
	// own is the checkout's tree with its plan as the tip holds it; merged is what it becomes.
	blob, err := there("rev-parse", l.head+":"+plan.Path)
	staging := [][]string{{"read-tree", l.head}, {"add", "-A"}}
	if edited != nil {
		staging = append(staging, []string{"update-index", "--cacheinfo", regularFile + "," + blob + "," + plan.Path})
	}
	for _, staged := range staging {
		if err == nil {
			_, err = there(staged...)
		}
	}
	if err != nil {
		return refuse(err)
	}
	own, err := there("write-tree")
	if err != nil {
		return refuse(err)
	}
	candidate, err := there("commit-tree", own, "-p", l.head, "-m", "the trunk's checkout before "+l.Ref)
	if err != nil {
		return refuse(err)
	}
	said, err := l.run(ctx, gitauthority.RepositoryEnvironment(), "git", "merge-tree", "--write-tree", "--name-only", landed, candidate)
	merged, contested, _ := strings.Cut(strings.TrimSpace(said), "\n")
	if err != nil && contested == "" {
		return refuse(err)
	}
	if err != nil {
		contested, _, _ = strings.Cut(contested, "\n\n")
		return refuse(fmt.Errorf("land: the trunk's checkout %s has uncommitted changes of its own to files %s also changes: %s; they are committed or put aside there first", l.home.Checkout(), l.Ref, strings.ReplaceAll(contested, "\n", ", ")))
	}
	return func(moved bool) (err error) {
		defer func() { err = errors.Join(err, lock.Close()) }()
		if !moved {
			return nil
		}
		// The lead's edited plan is kept aside in the trunk checkout's process state for the moment its file holds the tip's.
		aside := processlock.PlanAside.Path(l.home)
		if edited != nil {
			// The merge reads the plan's file as the tip's; the lead's waits beside it, kept there before the tip's
			// replaces it, so a failure to keep it leaves the lead's plan as it was.
			if err := atomicfile.Write(aside, working, clioptions.PrivateFileMode); err != nil {
				return err
			}
			if err := atomicfile.Write(planPath, held, clioptions.PrivateFileMode); err != nil {
				return err
			}
			// It answers with a failure where a file differs, which the merge below refuses for itself.
			_, _ = there("update-index", "-q", "--refresh")
		}
		if _, err := there("read-tree", "-m", "-u", own, merged); err != nil {
			if edited != nil {
				err = errors.Join(err, atomicfile.Write(planPath, working, clioptions.PrivateFileMode))
			}
			return err
		}
		if edited != nil {
			// The lead's plan, merged, is in place before the copy beside it goes.
			if err := atomicfile.Write(planPath, edited, clioptions.PrivateFileMode); err != nil {
				return err
			}
			if err := os.Remove(aside); err != nil {
				return err
			}
		}
		return l.indexFollows(ctx, l.home.Checkout(), landed)
	}, nil
}

// indexFollows makes the index of the checkout at checkout follow the commit landed in the paths the commit changed
// alone: what it stages of any other path, another session's, stays staged (SQA-804). The trunk's checkout and its
// index are shared, and a reset of the whole index had unstaged another session's staged batch.
func (l *landing) indexFollows(ctx context.Context, checkout, landed string) error {
	changed, err := l.git(ctx, "diff-tree", "-r", "-z", "--name-only", "--no-renames", l.head, landed)
	if err != nil {
		return err
	}
	paths := filepath.Join(l.scratch, "followed-paths")
	if err := os.WriteFile(paths, []byte(changed), clioptions.PrivateFileMode); err != nil {
		return err
	}
	_, err = l.git(ctx, "--literal-pathspecs", "-C", checkout, "reset", "-q", "--pathspec-from-file="+paths, "--pathspec-file-nul")
	return err
}
