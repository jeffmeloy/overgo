package plan

import (
	"cmp"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"syscall"

	"overgo/internal/gitauthority"
	"overgo/internal/pathidentity"
	"overgo/internal/scorecard/metric"
	"overgo/internal/verifycmd"
)

// Approvals is where the owner approves changes of the campaign's scope: a file, each line opening with the digest of
// one exact change (ScopeDigest), that counts only while the user Owner owns it and no other may write it. The zero
// value is the owner's own, ownersApprovals, the administrator's file: the owner writes it with their password, and no
// session, hook or script that runs as the owner's user can.
type Approvals struct {
	Path  string
	Owner uint32
}

// ownersApprovals is the administrator's file the owner approves scope changes in.
const ownersApprovals = "/etc/overgo-approvals"

// othersWrite are the permission bits that let a user other than a file's owner write it.
const othersWrite fs.FileMode = 0o022

// hold says the owner approved the change digest names. No file approves nothing, and one the owner does not own alone
// is refused, whatever it says.
func (approvals Approvals) hold(digest string) (bool, error) {
	name := cmp.Or(approvals.Path, ownersApprovals)
	file, err := os.Open(name)
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return false, err
	}
	owner, known := info.Sys().(*syscall.Stat_t)
	if !known || owner.Uid != approvals.Owner || info.Mode().Perm()&othersWrite != 0 || !info.Mode().IsRegular() {
		return false, fmt.Errorf("plan: %s approves nothing: it must be a file that user %d owns and no other can write", name, approvals.Owner)
	}
	text, err := os.ReadFile(name)
	if err != nil {
		return false, err
	}
	for line := range strings.Lines(string(text)) {
		if words := strings.Fields(line); len(words) > 0 && words[0] == digest {
			return true, nil
		}
	}
	return false, nil
}

// scopeDigits is how many hex digits of a change's SHA-256 name it, few enough to type.
const scopeDigits = 12

// ScopeDigest names one exact change of scope, whatever order its parts are said in.
func ScopeDigest(changes []string) string {
	sum := sha256.Sum256([]byte(strings.Join(slices.Sorted(slices.Values(changes)), "\n")))
	return fmt.Sprintf("%x", sum)[:scopeDigits]
}

// ApproveWith is the command the owner approves the changes with, in a terminal of their own.
func ApproveWith(changes []string) string {
	return "echo " + ScopeDigest(changes) + " | sudo tee -a " + ownersApprovals
}

// RequireScope returns the digest of what after changes of before's scope (ScopeChanges), empty where it changes none,
// and refuses a change the owner has not approved: a worker may land, split and reorder accepted work, and only the
// owner says what that work is.
func RequireScope(before, after Plan, approvals Approvals) (string, error) {
	changes := ScopeChanges(before, after)
	if len(changes) == 0 {
		return "", nil
	}
	approved, err := approvals.hold(ScopeDigest(changes))
	if err != nil {
		return "", err
	}
	if !approved {
		return "", fmt.Errorf("plan: this changes the campaign's scope, which only its owner does:\n  - %s\nno answer, reason or edit of the plan approves it. The owner approves exactly this change in a terminal of their own:\n  %s",
			strings.Join(changes, "\n  - "), ApproveWith(changes))
	}
	return ScopeDigest(changes), nil
}

// heldPlan is the plan the checkout at root builds on, its HEAD's, and whether HEAD holds one: a plan in no repository,
// as a document is before any accepts it, has no scope to keep.
func heldPlan(ctx context.Context, root string) (Plan, bool, error) {
	if _, repository, err := pathidentity.Present(filepath.Join(root, ".git")); err != nil || !repository {
		return Plan{}, false, err
	}
	data, held, err := gitauthority.Blob(ctx, root, gitHeadRevision+":"+Path)
	if err != nil || !held {
		return Plan{}, false, err
	}
	document, err := Parse(data)
	return document, err == nil, err
}

// RequireEditScope refuses an edit of the plan of the checkout at root that takes it from before, as its file holds it,
// to after where the edit itself changes scope the owner has not approved. What the file already changed stays the
// landing's to judge, so a note beside the owner's own unlanded rewrite is no new change.
func RequireEditScope(ctx context.Context, root string, before, after Plan, approvals Approvals) error {
	held, holds, err := heldPlan(ctx, root)
	if err != nil || !holds {
		return err
	}
	written := ScopeChanges(held, before)
	if !slices.ContainsFunc(ScopeChanges(held, after), func(change string) bool { return !slices.Contains(written, change) }) {
		return nil
	}
	_, err = RequireScope(held, after, approvals)
	return err
}

// scopeDecision names the hold dispatch puts on steps the owner has not approved (withheldScope).
const scopeDecision = "scope-approval"

// withheldScope is document with each step its file adds to the scope of the plan the checkout at root builds on held
// for the owner, and what the owner is asked, both as they were where nothing waits: work nobody approved is given to
// nobody, and the accepted steps go on.
func withheldScope(ctx context.Context, root string, document Plan) (Plan, string, error) {
	held, changes, err := scopeWaits(ctx, root, document)
	if err != nil || len(changes) == 0 {
		return document, "", err
	}
	var added []string
	for _, item := range document.Items {
		for _, step := range item.Steps {
			if _, accepted := ExactStep(held, item.ID, step.ID); !accepted && !acceptedStep(held, item, step) {
				added = append(added, item.ID+"/"+step.ID)
			}
		}
	}
	if len(added) > 0 {
		document.Decisions = append(slices.Clone(document.Decisions), Decision{ID: scopeDecision, OwnersAct: OwnersActScopeChange, Recommendation: "approve", Blocks: added})
	}
	return document, fmt.Sprintf("%d change(s) of the campaign's scope wait for the owner, and no landing carries the plan until then (go run ./cmd/plan -decisions lists them): %s",
		len(changes), ApproveWith(changes)), nil
}

// ScopeWaits are the changes of scope the plan file of the checkout at root holds that the owner has not approved.
func ScopeWaits(ctx context.Context, root string, document Plan) ([]string, error) {
	_, changes, err := scopeWaits(ctx, root, document)
	return changes, err
}

// scopeWaits is ScopeWaits with the plan the checkout builds on.
func scopeWaits(ctx context.Context, root string, document Plan) (held Plan, changes []string, err error) {
	held, holds, err := heldPlan(ctx, root)
	if err != nil || !holds {
		return held, nil, err
	}
	if changes = ScopeChanges(held, document); len(changes) == 0 {
		return held, nil, nil
	}
	if approved, err := (Approvals{}).hold(ScopeDigest(changes)); err != nil || approved {
		return held, nil, err
	}
	return held, changes, nil
}

// ScopeChanges says each way after changes the scope of before, one line each, none where it changes none. The scope is
// what the owner accepted: the campaign line, the kinds of gap it takes, its bounds (the commit its close is judged
// against, its obligations, its paired evidence, its size, the values accepted in a target's place), its rows and steps
// with what they say, and the answers only the owner gives.
//
// Not a change of scope: landing a step, the order of rows and steps and what awaits what, a note added to a step, a
// check or file list changed (the landing holds both to what they were, preserveChecks), a step split into parts of its
// item's accepted checks and files or joined back (acceptedStep), a row the scorecard files for a gap the campaign takes
// (filesGap), a merge's own row, a question asked, and a frozen comparison approved for a pin as it stands.
func ScopeChanges(before, after Plan) []string {
	after = settled(after)
	var changes []string
	say := func(format string, arguments ...any) { changes = append(changes, fmt.Sprintf(format, arguments...)) }
	differ(say, "the campaign's line", parted(before.Campaign, sentenceBreak), parted(after.Campaign, sentenceBreak))
	kinds := func(document Plan) (names []string) {
		for _, kind := range document.CampaignGaps {
			names = append(names, string(kind))
		}
		return names
	}
	differ(say, "the gaps the campaign takes", kinds(before), kinds(after))
	tests := func(document Plan) (names []string) {
		for _, obligation := range document.Obligations {
			names = append(names, obligation.Test+" since "+obligation.Since)
		}
		return names
	}
	differ(say, "the campaign's obligations", tests(before), tests(after))
	differ(say, "the campaign's paired evidence", before.PairedEvidence, after.PairedEvidence)
	if was, now := valued(before.ClosingBaseline).Commit, valued(after.ClosingBaseline).Commit; was != now {
		say("the commit the campaign's close is judged against becomes %q, not %q", now, was)
	}
	if was, now := valued(before.Baseline), valued(after.Baseline); was != now {
		say("the campaign's recorded size becomes %+v, not %+v", now, was)
	}
	for _, item := range after.Items {
		held, accepted := exactPlanItem(before, item.ID)
		switch {
		case !accepted && (item.Class == ClassMerge || before.filesGap(item)):
			continue
		case !accepted:
			say("row %s is added: %s", item.ID, item.Title)
		case held.Title != item.Title || held.Class != item.Class:
			say("row %s is retitled: %s", item.ID, item.Title)
		}
		for _, step := range item.Steps {
			prior, accepted := ExactStep(before, item.ID, step.ID)
			switch {
			case accepted:
				if prior.Title != step.Title || prior.Run != step.Run || prior.Record != step.Record {
					say("step %s/%s becomes: %s%s", item.ID, step.ID, step.Title, ran(step))
				}
				for _, paragraph := range parted(prior.Rationale, paragraphBreak) {
					if !slices.Contains(parted(step.Rationale, paragraphBreak), paragraph) {
						say("step %s/%s no longer says: %s", item.ID, step.ID, paragraph)
					}
				}
			case !acceptedStep(before, item, step):
				say("step %s/%s is added: %s%s, checked by %s, writing %s: %s", item.ID, step.ID, step.Title, ran(step), step.Verify, strings.Join(step.Files, ", "), step.Rationale)
			}
		}
	}
	for _, item := range before.Items {
		now, _ := exactPlanItem(after, item.ID)
		for _, step := range item.Steps {
			if _, open := ExactStep(after, item.ID, step.ID); !open && !within(step.Verify, now.Steps) {
				say("step %s/%s is dropped without landing: %s", item.ID, step.ID, step.Title)
			}
		}
	}
	ownersAnswers(say, before, after)
	for _, replacement := range after.Replacements {
		if slices.Contains(before.Replacements, replacement) {
			continue
		}
		moves := slices.ContainsFunc(before.Replacements, func(held Replacement) bool { return held.Key == replacement.Key && held.Pin != replacement.Pin })
		if replacement.Accepts() || moves {
			say("the value %v is accepted for %s%s", replacement.Pin, replacement.Key, replacement.elsewhere())
		}
	}
	return slices.Sorted(slices.Values(changes))
}

// ownersAnswers says each question only the owner answers, as before holds it, that after answers, changes or drops.
func ownersAnswers(say func(string, ...any), before, after Plan) {
	for _, answered := range after.Answered {
		at := slices.IndexFunc(before.Decisions, func(held Decision) bool { return held.ID == answered.ID })
		if (answered.IsOwnersAct() || at >= 0 && before.Decisions[at].IsOwnersAct()) &&
			!slices.ContainsFunc(before.Answered, func(held Decision) bool { return held.ID == answered.ID && held.Answer == answered.Answer }) {
			say("the owner's question %s is answered %q: %s", answered.ID, answered.Answer, answered.Question)
		}
	}
	for _, held := range before.Decisions {
		if !held.IsOwnersAct() || held.Answer != "" || slices.ContainsFunc(after.Answered, func(answered Decision) bool { return answered.ID == held.ID }) {
			continue
		}
		at := slices.IndexFunc(after.Decisions, func(now Decision) bool { return now.ID == held.ID })
		if at < 0 {
			say("the owner's question %s is dropped: %s", held.ID, held.Question)
			continue
		}
		now := after.Decisions[at]
		released := slices.ContainsFunc(held.Blocks, func(row string) bool { return !slices.Contains(now.Blocks, row) && after.holdsRow(row) })
		if now.OwnersAct != held.OwnersAct || now.Question != held.Question || !slices.Equal(now.Options, held.Options) || valued(now.Replaces) != valued(held.Replaces) || released {
			say("the owner's question %s is changed: %s", held.ID, now.Question)
		}
	}
}

// differ says what a list of the scope's gains and loses, its order aside.
func differ(say func(string, ...any), what string, was, now []string) {
	for _, one := range was {
		if !slices.Contains(now, one) {
			say("%s no longer hold: %s", what, one)
		}
	}
	for _, one := range now {
		if !slices.Contains(was, one) {
			say("%s now hold: %s", what, one)
		}
	}
}

// valued is what pointer names, its zero value where it names nothing.
func valued[Value any](pointer *Value) (value Value) {
	if pointer != nil {
		value = *pointer
	}
	return value
}

// ran says a run step's command and the record it writes, nothing for any other step.
func ran(step Step) string {
	if step.Run == "" && step.Record == "" {
		return ""
	}
	return fmt.Sprintf(", running %s into %s", step.Run, step.Record)
}

// The breaks a campaign line's sentences and a step's paragraphs are parted at.
const (
	sentenceBreak  = ". "
	paragraphBreak = "\n\n"
)

// parted are the parts of text between breaks, each trimmed, the empty ones left out.
func parted(text, at string) (parts []string) {
	for part := range strings.SplitSeq(text, at) {
		if part = strings.TrimSpace(part); part != "" {
			parts = append(parts, part)
		}
	}
	return parts
}

// filesGap says item is the row the scorecard files for one gap of a kind the campaign takes: named by the gap's key, its
// one step checked by that gap closing and by nothing else.
func (document Plan) filesGap(item Item) bool {
	if len(item.Steps) != 1 || item.Steps[0].Run != "" {
		return false
	}
	parsed, err := verifycmd.ParseVerify(item.Steps[0].Verify)
	if err != nil || parsed.Composite || len(parsed.Segments) != 1 {
		return false
	}
	fields, check := parsed.Segments[0].Fields, []string{"go", "run", "./cmd/validate", "-scorecard", "-gap"}
	if len(fields) <= len(check) || !slices.Equal(fields[:len(check)], check) {
		return false
	}
	key := fields[len(check)]
	return (item.ID == key || strings.HasPrefix(item.ID, key+"-")) && slices.ContainsFunc(metric.GapKinds, func(kind metric.GapKind) bool {
		return document.TakesGap(kind) && strings.HasPrefix(key, "scorecard-"+string(kind)+"-")
	})
}

// acceptedStep says step, new to item, is work the owner accepted already: its whole check is part of what the checks of
// the item's accepted steps run, and it writes only what they write.
func acceptedStep(before Plan, item Item, step Step) bool {
	held, accepted := exactPlanItem(before, item.ID)
	if !accepted {
		return item.Class == ClassMerge || before.filesGap(item)
	}
	return step.Run == "" && len(step.Files) > 0 && within(step.Verify, held.Steps) && !slices.ContainsFunc(step.Files, func(file string) bool {
		return !slices.ContainsFunc(held.Steps, func(prior Step) bool { return covers(prior.Files, file) })
	})
}

// covers says file is one of files or stands under one.
func covers(files []string, file string) bool {
	for at := path.Clean(file); at != "." && at != "/"; at = path.Dir(at) {
		if slices.ContainsFunc(files, func(held string) bool { return path.Clean(held) == at }) {
			return true
		}
	}
	return false
}

// within says each command of check is run by the checks of steps: the same command, or tests of the same packages and
// build settings the steps' own name. A check that cannot be read is within nothing.
func within(check string, steps []Step) bool {
	part, err := verifycmd.ParseVerify(check)
	if err != nil || part.Composite || len(part.Segments) == 0 {
		return false
	}
	var whole []verifycmd.VerifySegment
	for _, step := range steps {
		parsed, err := verifycmd.ParseVerify(step.Verify)
		if err != nil || parsed.Composite {
			continue
		}
		whole = append(whole, parsed.Segments...)
	}
	for _, segment := range part.Segments {
		if slices.ContainsFunc(whole, func(held verifycmd.VerifySegment) bool {
			return slices.Equal(held.Env, segment.Env) && slices.Equal(held.Fields, segment.Fields)
		}) {
			continue
		}
		if segment.Kind != verifycmd.SegmentGoTest || segment.Target == nil || len(segment.Target.Names) == 0 {
			return false
		}
		for _, tested := range segment.Packages {
			for _, name := range segment.Target.Names {
				if !slices.ContainsFunc(whole, func(held verifycmd.VerifySegment) bool {
					return held.Kind == segment.Kind && held.Target != nil && held.Short == segment.Short && slices.Equal(held.Env, segment.Env) && slices.Equal(held.Flags, segment.Flags) &&
						slices.Contains(held.Packages, tested) && slices.Contains(held.Target.Names, name)
				}) {
					return false
				}
			}
		}
	}
	return true
}
