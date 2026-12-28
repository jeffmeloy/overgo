// Package plan owns campaign state and dispatch order.
package plan

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/scorecard/metric"
	"overgo/internal/strictjson"
	"overgo/internal/textcheck"
	"overgo/internal/verifycmd"
	"overgo/internal/worklease"
)

// AutomationRoleEnvironment is the shared lane-role input for dispatchers.
const AutomationRoleEnvironment = worklease.AutomationRoleEnvironment

// Path is the campaign plan, relative to the repo root.
const Path = "docs/plan.json"

// NotePrefix opens each working note plan -note adds to a step's reasoning, by which a step's prompt shows its notes
// apart from the rest of its reasoning.
const NotePrefix = "Note: "

// Step is one action within an item, open while the plan holds it: a landing that completes it removes it
// (single-source/step-fields). Verify is a shell command (run via sh -c) that exits 0 iff the step's acceptance holds;
// it is required before the step may be advanced, so "done" is machine-checked rather than self-declared.
type Step struct {
	ID     string `json:"id"`
	Title  string `json:"title"`
	Verify string `json:"verify,omitzero"`
	// CardWork says the step's work is live work on the graphics card that its check cannot show: the check runs on the
	// host (it reads receipts the work recorded) while producing them takes the card. Dispatch orders it as card work
	// (NeedsTheCard); where the check runs is still OnTheCard's.
	CardWork bool `json:"card_work,omitzero"`
	// RequiresWin keeps a qualification open until a verified trial wins.
	// A negative result records the experiment without satisfying its users.
	RequiresWin bool `json:"requires_win,omitzero"`
	// Run, of a run step, is the command that does its work and Record the file it writes, which Verify reads: the
	// driver runs it and lands the record with no worker.
	Run    string `json:"run,omitzero"`
	Record string `json:"record,omitzero"`
	// Files, of a code step, are the files and directories its change may write: its landing commits them, the plan and
	// what the build regenerates, widened in the same commit by what a worktree's or ref's change writes beyond them, and
	// a refused one names a changed path it left out with the landing from a clean ref that takes it. A step that lists
	// none may write anywhere a landing admits.
	Files []string `json:"files,omitempty"`
	// Campaign detail carried from the merged design record (owner directive
	// 2026-08-16: one plan document). Rationale says why the row exists;
	// DependsOn declares ordering the queue must respect; Capabilities name
	// the discipline contracts the row exercises; Outcome records the
	// measured verdict verbatim once the row has run.
	Rationale    string          `json:"rationale,omitzero"`
	DependsOn    []string        `json:"depends_on,omitempty"`
	Capabilities []string        `json:"capabilities,omitempty"`
	Outcome      json.RawMessage `json:"outcome,omitempty"`
	// VerificationBatch declares subordinate acceptance obligations. It does
	// not confer completion or permission to omit any full-gate check.
	VerificationBatch *VerificationBatch `json:"verification_batch,omitempty"`
}

// A row's class decides the rules it lands under; an undeclared row is a feature.
const (
	// ClassMerge rows land a merge: the one plan-only lane commit, not awaited by closeout.
	ClassMerge = "merge"
)

// Item is one rung of the ladder, open while the plan holds it: every item of the plan is the plan's lane's work, so it
// names neither an owner nor a status (single-source/step-fields).
type Item struct {
	ID    string `json:"id"`
	Title string `json:"title"`
	Class string `json:"class,omitzero"`
	Steps []Step `json:"steps"`
}

// Plan holds the active queue and its decisions. FinishQueue archives verification inputs on the last landing.
type Plan struct {
	Campaign string        `json:"campaign,omitempty"`
	Baseline *CampaignSize `json:"baseline,omitempty"`
	// ClosingBaseline is the published scorecard the campaign's close is judged against (ClosingBaseline).
	ClosingBaseline *ClosingBaseline `json:"closing_baseline,omitempty"`
	// CampaignGaps are the kinds of scorecard gap the campaign takes as rows (TakesGap): a publication leaves a gap of
	// another kind to the campaign that takes it. The cleanup campaign was filed twelve held-out evaluations to build and
	// a training target by the publication of 2026-12-10, which are the dataset campaign's work.
	CampaignGaps []metric.GapKind `json:"campaign_gaps,omitempty"`
	// ParagraphsBefore and DoctrineBefore are the rule text an earlier commit's plan held, as paragraphs or as one
	// string: they are read, so a landing can still judge a change by the plan it builds on, and never saved, since
	// rules written in two places disagree and a session asks which holds.
	ParagraphsBefore json.RawMessage `json:"paragraphs,omitempty"`
	DoctrineBefore   json.RawMessage `json:"doctrine,omitempty"`
	// Lane names the worktree this plan dispatches for, whose stops and resumptions hold its rows.
	Lane  string `json:"lane,omitzero"`
	Items []Item `json:"items"`
	// Decisions are the questions only the owner answers, as plain data
	// rather than prose in a rationale: plan -decisions lists the open
	// ones with how long they have waited.
	Decisions []Decision `json:"decisions,omitempty"`
	// Retired are the steps plan -retire removed since the last landing, each with why: the next landing says them in
	// its message and publishes the plan without them.
	Retired []Retirement `json:"retired,omitempty"`
	// Answered are the decisions answered since the last landing: the plan's save moves an answer here from Decisions,
	// and the next landing states each in its message and publishes the plan without it, so git keeps the record.
	Answered []Decision `json:"answered,omitempty"`
	// Replacements are the replacements of restoration pins by matched controls, or by accepted values, the owner approved,
	// each by the decision that asked (Decision.Replaces): the plan's save keeps one here as it moves its decision's answer to
	// Answered, until the final landing records them in OvergoDB.
	Replacements []Replacement `json:"replacements,omitempty"`
	// Obligations are the tests whose passes certify the campaign's current behaviour (CampaignObligation), which loop
	// -check-campaign holds to passes kept since their fixes with what they executed recorded.
	Obligations []CampaignObligation `json:"campaign_obligations,omitempty"`
	// PairedEvidence are the paired protocols, by their paths in the checkout, whose credit loop -check-campaign holds to
	// the rule frozen with each (benchmark -check-paired).
	PairedEvidence []string `json:"campaign_paired_evidence,omitempty"`
	// cardHolder names who holds the graphics card at this reading (cardHolder), empty while it is free: the machine's
	// state, not the plan's.
	cardHolder string
}

// TakesGap says the campaign takes a scorecard gap of kind as a row: one it declares (CampaignGaps), or, where it
// declares none, a loss alone, a decline or a failure. Any other gap is work nobody asked of it, which the scorecard
// keeps for the owner's triage.
func (document Plan) TakesGap(kind metric.GapKind) bool {
	if len(document.CampaignGaps) == 0 {
		return kind == metric.Regressed || kind == metric.Failing
	}
	return slices.Contains(document.CampaignGaps, kind)
}

// Retirement is a step, or a row with every step it had, removed without landing, as item/step or item, and why.
type Retirement struct {
	Row    string `json:"row"`
	Reason string `json:"reason"`
}

// decisionOptions is the fewest options a decision offers: one option is
// no choice.
const decisionOptions = 2

// Answer records the answer to an open decision. The answer is
// one of its options, given once.
func Answer(document Plan, id, option string) (Plan, error) {
	return answer(document, id, option, true)
}

// AnswerInOwnWords records the owner's answer to an open decision in their own words, when it is none of the options:
// an owner may set the question aside for another way, as they did gemma-12b-judge's choice between converting a model
// and labelling cases by hand with "just add the fix to the plan" (2026-11-09). Given once, like an option.
func AnswerInOwnWords(document Plan, id, words string) (Plan, error) {
	return answer(document, id, strings.TrimSpace(words), false)
}

// answer records given as the answer to the open decision id: one of its options where option says so, else words
// that are none of them.
func answer(document Plan, id, given string, option bool) (Plan, error) {
	at := slices.IndexFunc(document.Decisions, func(decision Decision) bool { return decision.ID == id })
	switch {
	case at < 0:
		return document, fmt.Errorf("plan: no decision %q", id)
	case document.Decisions[at].Answer != "":
		return document, fmt.Errorf("plan: decision %q is already answered: %s", id, document.Decisions[at].Answer)
	case option && !slices.Contains(document.Decisions[at].Options, given):
		return document, fmt.Errorf("plan: %q is not one of decision %q's options: %s", given, id, strings.Join(document.Decisions[at].Options, " | "))
	case !option && given == "":
		return document, fmt.Errorf("plan: decision %q's answer in words is empty", id)
	case !option && slices.Contains(document.Decisions[at].Options, given):
		return document, fmt.Errorf("plan: %q is one of decision %q's options: give it as the option it is", given, id)
	}
	document.Decisions = slices.Clone(document.Decisions)
	document.Decisions[at].Answer = given
	return document, nil
}

// MarkDoctrine records that a decision changes a standing rule.
func MarkDoctrine(document Plan, id string) (Plan, error) {
	return markDecision(document, id, func(decision *Decision) { decision.Doctrine = true })
}

// OwnersAct names the listed owner-only act a decision's answer performs.
type OwnersAct string

const (
	// OwnersActStoreMigration marks a decision whose answer migrates the store.
	OwnersActStoreMigration OwnersAct = "store-migration"
	// OwnersActDeleteData marks a decision whose answer deletes a model or data.
	OwnersActDeleteData OwnersAct = "delete-data"
	// OwnersActPublishModel marks a decision whose answer activates or publishes a model.
	OwnersActPublishModel OwnersAct = "publish-model"
	// OwnersActPush marks a decision whose answer pushes commits to a remote.
	OwnersActPush OwnersAct = "push"
	// OwnersActDownload marks a decision whose answer downloads a model or dataset.
	OwnersActDownload OwnersAct = "download"
	// OwnersActBudget marks a decision whose answer sets or raises a run budget.
	OwnersActBudget OwnersAct = "budget"
	// OwnersActScopeChange marks a decision whose answer changes campaign scope or goal.
	OwnersActScopeChange OwnersAct = "scope-change"
)

// ValidOwnersActs are the only acts for which a decision may wait on the owner.
var ValidOwnersActs = []OwnersAct{
	OwnersActStoreMigration,
	OwnersActDeleteData,
	OwnersActPublishModel,
	OwnersActPush,
	OwnersActDownload,
	OwnersActBudget,
	OwnersActScopeChange,
}

// MarkOwnersAct records which listed owner-only act a decision's answer is.
func MarkOwnersAct(document Plan, id string, act OwnersAct) (Plan, error) {
	if !slices.Contains(ValidOwnersActs, act) {
		return document, fmt.Errorf("plan: owners_act %q is not one of the listed owner-only acts (%s)", act, listed(ValidOwnersActs))
	}
	return markDecision(document, id, func(decision *Decision) { decision.OwnersAct = act })
}

// listed names each of a vocabulary's words, as a refusal lists the ones it would take.
func listed[Word ~string](words []Word) string {
	names := make([]string, len(words))
	for at, word := range words {
		names[at] = string(word)
	}
	return strings.Join(names, ", ")
}

// markDecision is the plan with mark applied to the decision id names.
func markDecision(document Plan, id string, mark func(*Decision)) (Plan, error) {
	at := slices.IndexFunc(document.Decisions, func(decision Decision) bool { return decision.ID == id })
	if at < 0 {
		return document, fmt.Errorf("plan: no decision %q", id)
	}
	document.Decisions = slices.Clone(document.Decisions)
	mark(&document.Decisions[at])
	return document, nil
}

// Decision is one question: its options, the recommended
// one, which the rows it blocks were written for, the day it was asked
// (YYYY-MM-DD) and, once given, the answer. Blocks names items, each of
// which it holds whole, and exact item/step references, each of which it
// holds alone while the item's other steps run (Covers).
type Decision struct {
	ID             string   `json:"id"`
	Question       string   `json:"question"`
	Options        []string `json:"options"`
	Recommendation string   `json:"recommendation"`
	Blocks         []string `json:"blocks,omitempty"`
	Asked          string   `json:"asked"`
	Answer         string   `json:"answer,omitzero"`
	// Doctrine marks a decision that changes a standing rule: no unattended
	// run takes its recommendation, and its rows wait for the lead's answer.
	Doctrine bool `json:"doctrine,omitzero"`
	// OwnersAct names which listed owner-only act the decision's answer is:
	// store-migration, delete-data, publish-model, or push. Its rows wait for
	// the owner's answer while the others run, and no recommendation stands in
	// for it.
	OwnersAct OwnersAct `json:"owners_act,omitzero"`
	// Replaces names one proposed comparison for the lead or one new fixed value for the owner.
	Replaces *Replacement `json:"replaces,omitempty"`
}

// Covers reports whether the decision blocks ref: its blocks name ref's item, or ref itself. Next, prompt, status,
// named work, advance, batch admission and the landing's check of a changed check all match by it: blocks had named
// items only, so a decision could not hold one step without holding its siblings (SQA-816).
func (decision Decision) Covers(ref Ref) bool {
	return slices.Contains(decision.Blocks, ref.Item) || slices.Contains(decision.Blocks, ref.String())
}

// IsOwnersAct reports whether decision names an act only the owner takes.
func (decision Decision) IsOwnersAct() bool { return decision.OwnersAct != "" }

// LeadAnswers identifies an explicit engineering decision, derived from the proposed action.
// A frozen control needs neither a routing flag nor intervention by the owner.
func (decision Decision) LeadAnswers() bool {
	return !decision.IsOwnersAct() && (decision.Doctrine || decision.Replaces != nil && !decision.Replaces.Accepts())
}

// answeredByHand says a recommendation alone cannot authorize this decision.
func (decision Decision) answeredByHand() bool {
	return decision.LeadAnswers() || decision.IsOwnersAct()
}

// Load reads the plan from path (Path when empty).
func Load(path string) (Plan, error) {
	path = cmp.Or(path, Path)
	var d Plan
	if err := jsonfile.DecodeStrict(filepath.FromSlash(path), &d); err != nil {
		return Plan{}, fmt.Errorf("parse %s: %w", path, err)
	}
	return d, nil
}

// Parse decodes an in-memory plan document.
func Parse(data []byte) (Plan, error) {
	return parsePlan(data, Validate)
}

func parsePlan(data []byte, validate func(Plan) error) (Plan, error) {
	var document Plan
	if err := strictjson.DecodeBytes(data, &document); err != nil {
		return Plan{}, err
	}
	return document, validate(document)
}

// Save writes the plan back to path (Path when empty).
func Save(path string, d Plan) error {
	d.ParagraphsBefore, d.DoctrineBefore = nil, nil
	// Check the decision while its authority and options are still present.
	if err := ValidateReplacements(d); err != nil {
		return err
	}
	// An answered decision decides nothing more: every reader passes over it, so it waits for the next landing's message.
	for _, decision := range d.Decisions {
		if decision.Answer != "" {
			d.Answered = append(d.Answered, decision)
		}
		if approved, replaces := approvedReplacement(decision); replaces {
			d.Replacements = append(d.Replacements, approved)
		}
	}
	d.Decisions = slices.DeleteFunc(slices.Clone(d.Decisions), func(decision Decision) bool { return decision.Answer != "" })
	if err := Validate(d); err != nil {
		return err
	}
	path = cmp.Or(path, Path)
	if err := forbidDroppedDecisions(path, d); err != nil {
		return err
	}
	return jsonfile.Write(filepath.FromSlash(path), d, 0o644)
}

// forbidDroppedDecisions refuses to overwrite an existing plan file when an
// open decision on disk disappears without a recorded answer in d.Answered (SQA-566).
func forbidDroppedDecisions(path string, next Plan) error {
	existing, err := Load(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	kept := map[string]bool{}
	for _, decision := range next.Decisions {
		kept[decision.ID] = true
	}
	for _, decision := range next.Answered {
		if decision.Answer != "" {
			kept[decision.ID] = true
		}
	}
	for _, prior := range existing.Decisions {
		if prior.Answer == "" && !kept[prior.ID] {
			return fmt.Errorf("plan: open decision %q cannot be dropped without a recorded answer", prior.ID)
		}
	}
	return nil
}

// MaxStepRationaleBytes bounds an open step's rationale so docs/plan.json stays
// concise at write time (plan.Save/Validate) rather than failing later in tests
// (SQA-574).
const MaxStepRationaleBytes = 1024

// Validate checks retained plan state.
func Validate(d Plan) error {
	if err := validatePlanGraph(d); err != nil {
		return err
	}
	seen := map[string]bool{}
	for _, decision := range d.Decisions {
		// The recommendation is one of the options, so an answer is one
		// choice; the rows it blocks may land and leave the plan, but each
		// is an item's name or an exact item/step: a blank one blocks
		// nothing and says it does.
		if _, err := time.Parse(time.DateOnly, decision.Asked); err != nil || decision.ID == "" || seen[decision.ID] ||
			decision.Question == "" || len(decision.Options) < decisionOptions || !slices.Contains(decision.Options, decision.Recommendation) ||
			slices.ContainsFunc(decision.Blocks, func(row string) bool {
				_, step := parseRef(row)
				return !worklease.ValidPlanID(row) && !step
			}) {
			return errors.Join(err, fmt.Errorf("plan decision %q needs a unique id, a question, two or more options, one of them recommended, the day it was asked, and item or item/step names for what it blocks", decision.ID))
		}
		if decision.OwnersAct != "" && !slices.Contains(ValidOwnersActs, decision.OwnersAct) {
			return fmt.Errorf("plan decision %q has invalid owners_act %q; want one of %s", decision.ID, decision.OwnersAct, listed(ValidOwnersActs))
		}
		seen[decision.ID] = true
	}
	if err := ValidateReplacements(d); err != nil {
		return err
	}
	if err := validObligations(d.Obligations); err != nil {
		return err
	}
	if err := validPairedEvidence(d.PairedEvidence); err != nil {
		return err
	}
	if err := validClosingBaseline(d.ClosingBaseline); err != nil {
		return err
	}
	return validateDependencies(d)
}

func validatePlanGraph(d Plan) error {
	if d.Baseline != nil && (d.Baseline.Production < 0 || d.Baseline.Test < 0 || d.Baseline.Doctrine < 0) {
		return fmt.Errorf("plan: baseline size %+v cannot hold negative counts", *d.Baseline)
	}
	if d.Lane != "" && !worklease.ValidAutomationText(d.Lane) {
		return errors.New("plan: invalid lane")
	}
	for at, kind := range d.CampaignGaps {
		if !slices.Contains(metric.GapKinds, kind) || slices.Contains(d.CampaignGaps[:at], kind) {
			return fmt.Errorf("plan: campaign gap kind %q is unknown or repeated; want each once of %s", kind, listed(metric.GapKinds))
		}
	}
	items := map[string]bool{}
	for _, item := range d.Items {
		if !worklease.ValidPlanID(item.ID) || items[item.ID] {
			return fmt.Errorf("plan item id %q is invalid or duplicated", item.ID)
		}
		items[item.ID] = true
		if !slices.Contains([]string{"", ClassMerge}, item.Class) {
			return fmt.Errorf("plan item %s has invalid class %q", item.ID, item.Class)
		}
		steps := map[string]bool{}
		for _, step := range item.Steps {
			if !worklease.ValidPlanID(step.ID) || steps[step.ID] {
				return fmt.Errorf("plan step %s/%s is invalid or duplicated", item.ID, step.ID)
			}
			steps[step.ID] = true
			if strings.TrimSpace(step.Verify) == "" {
				return fmt.Errorf("plan step %s/%s is without a verifier", item.ID, step.ID)
			}
			if step.Verify != "" && !validAutomationDetail(step.Verify) {
				return fmt.Errorf("plan step %s/%s has an invalid verifier", item.ID, step.ID)
			}
			if _, err := verifycmd.ParseVerify(step.Verify); err != nil {
				return fmt.Errorf("plan step %s/%s: %w", item.ID, step.ID, err)
			}
			if (strings.TrimSpace(step.Run) == "") != (strings.TrimSpace(step.Record) == "") {
				return fmt.Errorf("plan step %s/%s is a run step: it names both its command (-run) and the record it writes (-record)", item.ID, step.ID)
			}
			if len(step.Rationale) > MaxStepRationaleBytes {
				return fmt.Errorf("plan step %s/%s rationale is %d bytes (limit %d); keep historical prose in git and findings",
					item.ID, step.ID, len(step.Rationale), MaxStepRationaleBytes)
			}
			if err := validateVerificationBatch(step.VerificationBatch); err != nil {
				return fmt.Errorf("plan step %s/%s: %w", item.ID, step.ID, err)
			}
		}
	}
	return nil
}

// validateDependencies requires exact item/step references and refuses
// dependency cycles among retained steps. A reference to an absent step names
// one that landed: a landing removes the step it completes, and a retirement
// moves the steps that awaited it to the step that carries its work, or to none
// where it says none does (cmd/plan -retire -into, SQA-653).
func validateDependencies(d Plan) error {
	itemIndex := map[string]Item{}
	for _, item := range d.Items {
		itemIndex[item.ID] = item
	}
	edges := map[string][]string{}
	for _, item := range d.Items {
		for _, step := range item.Steps {
			source := item.ID + "/" + step.ID
			for _, reference := range step.DependsOn {
				ref, exact := parseRef(reference)
				if !exact {
					return fmt.Errorf("plan step %s: depends_on %q must name one exact item/step", source, reference)
				}
				target, targetStep := ref.Item, ref.Step
				// Only present targets join the retained cycle graph. An
				// absent target is a landed step, which dispatch counts as
				// satisfied (a retirement moves its dependents).
				targetItem, present := itemIndex[target]
				if !present {
					continue
				}
				if !slices.ContainsFunc(targetItem.Steps, func(candidate Step) bool { return candidate.ID == targetStep }) {
					// A landed sibling step likewise leaves the retained graph.
					continue
				}
				if target == item.ID && targetStep == step.ID {
					return fmt.Errorf(
						"plan step %s: depends_on %q can never satisfy: a step cannot depend on itself",
						source, reference)
				}
				edges[source] = append(edges[source], target+"/"+targetStep)
			}
		}
	}
	visiting, settled := map[string]bool{}, map[string]bool{}
	var walk func(string) error
	walk = func(id string) error {
		if visiting[id] {
			return fmt.Errorf("plan dependency cycle through item %s", id)
		}
		if settled[id] {
			return nil
		}
		visiting[id] = true
		for _, next := range edges[id] {
			if err := walk(next); err != nil {
				return err
			}
		}
		visiting[id], settled[id] = false, true
		return nil
	}
	for id := range edges {
		if err := walk(id); err != nil {
			return err
		}
	}
	return nil
}

// dependenciesSatisfied reports whether every depends_on reference is
// settled: no longer in the plan. A step leaves the plan when a landing
// completes it; a retirement moves the steps that awaited it (cmd/plan -retire
// -into), so none awaits a step that went undone.
func dependenciesSatisfied(d Plan, step Step) bool {
	for _, reference := range step.DependsOn {
		itemID, stepID, _ := strings.Cut(reference, "/")
		if _, present := ExactStep(d, itemID, stepID); present {
			return false
		}
	}
	return true
}

// Current returns the first step whose prerequisites are settled, in the plan's order.
// An item with no step yields the sentinel step "." (open the rung).
// ok is false when no item remains.
func Current(d Plan) (Item, Step, bool) {
	for _, it := range d.Items {
		blocked := false
		for _, s := range it.Steps {
			// depends_on is enforced, not descriptive: a step whose
			// dependencies are not done cannot dispatch, whatever the
			// file order says.
			if dependenciesSatisfied(d, s) {
				return it, s, true
			}
			blocked = true
		}
		if blocked {
			continue
		}
		return it, Step{ID: ".", Title: "open the rung (define its steps)"}, true
	}
	return Item{}, Step{}, false
}

// AutomationRole resolves the explicit role, then the shared environment,
// and finally the unassigned fallback used by legacy open-work rows.
func AutomationRole(explicit string) (string, error) {
	role := strings.TrimSpace(explicit)
	if role == "" {
		role = strings.TrimSpace(os.Getenv(AutomationRoleEnvironment))
	}
	role = normalizedRole(role)
	if !worklease.ValidAutomationText(role) {
		return "", errors.New("plan: invalid automation role")
	}
	return role, nil
}

func validAutomationDetail(value string) bool {
	return textcheck.Bounded(value, 2*worklease.AutomationTextMaxBytes, "\x00\r\n")
}

func normalizedRole(role string) string {
	if role = strings.TrimSpace(role); role == "" {
		return worklease.UnassignedRole
	}
	return role
}

// Advance completes one step by REMOVING it: the plan holds only
// future, blocked, and in-progress work, and completion history lives
// in Git through the gate's structured trailers, not as retained rows.
// An item whose last step completes leaves the plan with it, a paragraph
// governing rows leaves with the last of them, and the close-out row leaves
// only when no doctrine paragraph governs what it closes.
// A row a decision holds cannot leave: the landing reads no dispatch.
func Advance(d Plan, itemID, stepID, result string) (Plan, error) {
	if decision, held := holdingDecision(d, Ref{Item: itemID, Step: stepID}); held {
		return Plan{}, fmt.Errorf("plan: %s/%s is held by decision %s: %s", itemID, stepID, decision.ID, decision.holds())
	}
	if step, ok := ExactStep(d, itemID, stepID); ok {
		// Recheck against the plan as advanced so a stopped trial cannot
		// release a later member of the same batch or a concurrent edit.
		if !dependenciesSatisfied(d, step) {
			return Plan{}, fmt.Errorf("plan: %s/%s still awaits prerequisite evidence", itemID, stepID)
		}
		switch result {
		case "stop":
			return d, Validate(d)
		case "negative":
			// An ordinary experiment answers its question either way.
			if step.RequiresWin {
				return d, Validate(d)
			}
		case "positive":
		case "":
			if step.RequiresWin {
				return Plan{}, fmt.Errorf("plan: include Trial-Result: %s/%s positive, negative or stop in the landing message", itemID, stepID)
			}
		default:
			return Plan{}, fmt.Errorf("plan: invalid trial result %q for %s/%s", result, itemID, stepID)
		}
	}
	advanced, err := advancePlan(d, itemID, stepID, stepID == ".")
	if err != nil {
		return Plan{}, err
	}
	// This landing proves only its own prerequisite complete. Leave
	// historical replay and every unrelated reference intact.
	landed := itemID + "/" + stepID
	for i, item := range advanced.Items {
		copied := false
		for j, step := range item.Steps {
			if !slices.Contains(step.DependsOn, landed) {
				continue
			}
			if !copied {
				advanced.Items[i].Steps = slices.Clone(item.Steps)
				copied = true
			}
			advanced.Items[i].Steps[j].DependsOn = slices.DeleteFunc(slices.Clone(step.DependsOn), func(ref string) bool { return ref == landed })
		}
	}
	return advanced, Validate(advanced)
}

// advancePlan owns row mutation for live and historical plans. Historical
// evidence selects an exact step and leaves schema validation to its reader;
// only the live API accepts the whole-item shortcut.
func advancePlan(d Plan, itemID, stepID string, wholeItem bool) (Plan, error) {
	d.Items = slices.Clone(d.Items)
	for itemIndex := range d.Items {
		if d.Items[itemIndex].ID != itemID {
			continue
		}
		if wholeItem {
			if len(d.Items[itemIndex].Steps) != 0 {
				return Plan{}, fmt.Errorf("item %q has steps", itemID)
			}
			d.Items = slices.Delete(d.Items, itemIndex, itemIndex+1)
			return d, nil
		}
		d.Items[itemIndex].Steps = slices.Clone(d.Items[itemIndex].Steps)
		for stepIndex := range d.Items[itemIndex].Steps {
			if d.Items[itemIndex].Steps[stepIndex].ID != stepID {
				continue
			}
			d.Items[itemIndex].Steps = slices.Delete(d.Items[itemIndex].Steps, stepIndex, stepIndex+1)
			if len(d.Items[itemIndex].Steps) == 0 {
				d.Items = slices.Delete(d.Items, itemIndex, itemIndex+1)
			}
			return d, nil
		}
		return Plan{}, fmt.Errorf("step %q not found in %q", stepID, itemID)
	}
	return Plan{}, fmt.Errorf("item %q not found", itemID)
}

func exactPlanItem(document Plan, itemID string) (Item, bool) {
	for _, item := range document.Items {
		if item.ID == itemID {
			return item, true
		}
	}
	return Item{}, false
}

// Lists says a step's Files hold path: one names it, or a directory above it.
func Lists(files []string, path string) bool {
	return slices.ContainsFunc(files, func(entry string) bool {
		entry = strings.TrimSuffix(entry, "/")
		return path == entry || strings.HasPrefix(path, entry+"/")
	})
}

// ExactStep is the step itemID/stepID of the plan, and whether the plan holds it.
func ExactStep(document Plan, itemID, stepID string) (Step, bool) {
	item, _ := exactPlanItem(document, itemID)
	for _, step := range item.Steps {
		if step.ID == stepID {
			return step, true
		}
	}
	return Step{}, false
}
