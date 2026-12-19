package plan

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/jsonfile"
	"overgo/internal/processlock"
	"overgo/internal/worklease"
)

// Dispatch is the current row as data: the harness reads its fields and
// Line is the one-line prose rendered from the same fields.
type Dispatch struct {
	Stop      *StopStatus `json:"stop,omitempty"`
	Complete  bool        `json:"complete"`
	Item      string      `json:"item,omitzero"`
	Step      string      `json:"step,omitzero"`
	ItemTitle string      `json:"item_title,omitzero"`
	StepTitle string      `json:"step_title,omitzero"`
	Verify    string      `json:"verify,omitzero"`
	Line      string      `json:"line"`
	Waiting   string      `json:"waiting,omitzero"`
	// Decided names each unanswered decision the row goes on under, at its recommended option (byRecommendation).
	Decided []string `json:"decided,omitempty"`
	// Findings are the open findings in register order that no row names and no answer covers (FindingsToFile).
	Findings []string `json:"findings,omitempty"`
	// FailedTests names every test failing on the trunk (Failing) that no open row names (SQA-618).
	FailedTests []string `json:"failed_tests,omitempty"`
	// Answer names each explicit lead decision holding a waiting row: the lead answers it
	// now, and a session's turn does not end on it (doctrine-answer).
	Answer []string `json:"answer,omitempty"`
}

// Shared Git revision query used by dispatch.
const gitRevisionCommand = "rev-parse"

// Git names the current worktree revision through HEAD.
const gitHeadRevision = "HEAD"

// DispatchRequest names whose row is resolved: the role and worker a stop
// is scoped by, the execution mode, and optionally the one row the caller
// asks for.
type DispatchRequest struct {
	Mode      string
	Role      string
	Worker    string
	Reference string
}

// AutomationWorkerEnvironment is inherited by a driver and its gate subprocesses.
const AutomationWorkerEnvironment = worklease.AutomationWorkerEnvironment

func dispatchWorker(explicit string) (string, error) {
	worker := cmp.Or(strings.TrimSpace(explicit), strings.TrimSpace(os.Getenv(AutomationWorkerEnvironment)))
	if worker != "" && (!worklease.ValidAutomationText(worker) || worker == worklease.UnassignedRole) {
		return "", errors.New("plan: worker must be a stable distinct session identity")
	}
	return worker, nil
}

// DispatchOf is the step the plan alone dispatches, as -next selects it: the first ready by prerequisite and decision,
// not the first open, which a decision may hold. What the repository records beside the plan, a stop, the
// card's holder and the findings register, is ResolveDispatch's.
func DispatchOf(document Plan) Dispatch {
	dispatch, err := selectDispatch(document, "")
	if err != nil {
		return finishDispatch(Dispatch{Waiting: err.Error()})
	}
	return dispatch
}

func stepDispatch(item Item, step Step) Dispatch {
	return finishDispatch(Dispatch{Item: item.ID, Step: step.ID, ItemTitle: item.Title, StepTitle: step.Title, Verify: step.Verify})
}

func finishDispatch(dispatch Dispatch) Dispatch {
	dispatch.Line = dispatchLine(dispatch)
	return dispatch
}

func dispatchLine(dispatch Dispatch) string {
	switch {
	case len(dispatch.Answer) > 0:
		return "lead action: " + dispatch.Waiting
	case dispatch.Waiting != "":
		return "plan waiting: " + dispatch.Waiting
	case dispatch.Complete && (len(dispatch.FailedTests) != 0 || len(dispatch.Findings) != 0):
		var parts []string
		if len(dispatch.FailedTests) != 0 {
			parts = append(parts, "fix or retire the failed lane tests: "+strings.Join(dispatch.FailedTests, ", "))
		}
		if len(dispatch.Findings) != 0 {
			parts = append(parts, "file as rows the open findings no row names: "+strings.Join(dispatch.Findings, "; "))
		}
		return "plan complete: every item is done; " + strings.Join(parts, "; and ")
	case dispatch.Complete:
		return "plan complete: every item is done"
	case dispatch.Step == ".":
		return fmt.Sprintf("%s: %s -- open the rung (define its steps)", dispatch.Item, dispatch.ItemTitle) + decidedNote(dispatch)
	default:
		return fmt.Sprintf("%s / %s: %s -- %s", dispatch.Item, dispatch.Step, dispatch.ItemTitle, dispatch.StepTitle) +
			decidedNote(dispatch) + failedTestsNote(dispatch) + findingsNote(dispatch)
	}
}

func failedTestsNote(dispatch Dispatch) string {
	if len(dispatch.FailedTests) == 0 {
		return ""
	}
	return " (failed lane tests: " + strings.Join(dispatch.FailedTests, ", ") + ")"
}

// findingsNote names by id the open findings no row names, in register order, beside the dispatched step.
func findingsNote(dispatch Dispatch) string {
	ids := make([]string, 0, len(dispatch.Findings))
	for _, finding := range dispatch.Findings {
		id, _, _ := strings.Cut(finding, ": ")
		ids = append(ids, id)
	}
	if len(ids) == 0 {
		return ""
	}
	return " (findings no row names: " + strings.Join(ids, ", ") + ")"
}

// decidedNote says which unanswered decisions a row goes on under, at their recommended options.
func decidedNote(dispatch Dispatch) string {
	if len(dispatch.Decided) == 0 {
		return ""
	}
	return " (unanswered, taken at the recommended option: " + strings.Join(dispatch.Decided, "; ") + ")"
}

// Failing reads the tests failing on the trunk by the one rule a kept result is judged by
// (landing.FailingTests), which a dispatch names beside its row. ResolveDispatch takes it from every caller: it had read
// the raw records, so -next and the loop's status named a failure a fix had since owed a rerun while the gate read the
// trunk green (SQA-694). It reads the trunk's records whichever worktree dispatch runs in: read from a linked worktree's
// own, it named no failure of a red trunk (SQA-796).
type Failing func(ctx context.Context, trunk processlock.Trunk) ([]string, error)

// ResolveDispatch resolves the current row for the repository at root and
// role: the first ready row in prerequisite order, unless a scoped stop
// holds the loop. It reads the plan and the stop file and writes neither.
func ResolveDispatch(ctx context.Context, root string, request DispatchRequest, failing Failing) (Dispatch, error) {
	role, err := AutomationRole(request.Role)
	if err != nil {
		return Dispatch{}, err
	}
	if _, err := dispatchWorker(request.Worker); err != nil {
		return Dispatch{}, err
	}
	repository, head, err := resolveRevision(ctx, root, gitHeadRevision)
	if err != nil {
		return Dispatch{}, err
	}
	mode, err := ExecutionMode(request.Mode)
	if err != nil {
		return Dispatch{}, err
	}
	stop, err := ReadStop(ctx, repository, head, mode)
	if err != nil {
		return Dispatch{}, err
	}
	// A stop on an outside need lifts itself once the check it names passes.
	if stop, _, err = clearOutsideStop(ctx, repository, head, mode, stop); err != nil {
		return Dispatch{}, err
	}
	if stop.Blocked {
		return finishDispatch(Dispatch{Stop: &stop, Waiting: stop.String()}), nil
	}
	document, err := Load(filepath.Join(repository, filepath.FromSlash(Path)))
	if err != nil {
		return Dispatch{}, err
	}
	trunk, err := processlock.TrunkOf(ctx, repository)
	if err != nil {
		return Dispatch{}, err
	}
	if document, err = besideThePlan(document, trunk); err != nil {
		return Dispatch{}, err
	}
	if other := otherLane(document, role); other != "" {
		return finishDispatch(Dispatch{Waiting: other}), nil
	}
	dispatch, err := selectDispatch(document, request.Reference)
	if err != nil {
		return Dispatch{}, err
	}
	// Every dispatch reads the register's open findings no row names, in register order, so the lead files or answers
	// them in docs/plan.json without any label overriding plan order (SQA-630).
	// A checkout without the register has no findings to file.
	register, readErr := os.ReadFile(filepath.Join(repository, filepath.FromSlash(FindingsRegister)))
	if readErr != nil && !errors.Is(readErr, fs.ErrNotExist) {
		return Dispatch{}, readErr
	}
	if readErr == nil {
		if dispatch.Findings, err = FindingsToFile(document, register); err != nil {
			return Dispatch{}, err
		}
	}
	failed, err := failing(ctx, trunk)
	if err != nil {
		return Dispatch{}, err
	}
	dispatch.FailedTests = unnamedFailures(document, failed)
	dispatch.Line = dispatchLine(dispatch)
	if stop.State != stopAbsent {
		dispatch.Stop = &stop
	}
	return dispatch, nil
}

func dispatchStep(document Plan, ref string) (Item, Step, bool) {
	for _, item := range document.Items {
		for _, step := range item.Steps {
			if item.ID+"/"+step.ID == ref {
				return item, step, true
			}
		}
	}
	return Item{}, Step{}, false
}

// Visit prerequisites before the blocked objective's later siblings; retain
// document order otherwise. A step that waits for the card another holds
// (cardWaits) comes after every one that does not, its card work queued at the
// card's turn. This changes scheduling, never dependency evidence.
func dispatchPriority(document Plan) ([]Ref, error) {
	frontier, err := ReadyFrontier(document)
	if err != nil {
		return nil, err
	}
	ready := make(map[string]bool, len(frontier))
	for _, ref := range frontier {
		ready[ref.String()] = true
	}
	visited := map[string]bool{}
	var ordered, carded []Ref
	var visit func(Item, Step)
	visit = func(item Item, step Step) {
		ref := Ref{Item: item.ID, Step: step.ID}
		if visited[ref.String()] {
			return
		}
		visited[ref.String()] = true
		if ready[ref.String()] {
			switch {
			case awaitingDecision(document, ref):
			case document.cardWaits(step):
				carded = append(carded, ref)
			default:
				ordered = append(ordered, ref)
			}
			return
		}
		for _, dependency := range step.DependsOn {
			if parent, prerequisite, found := dispatchStep(document, dependency); found {
				visit(parent, prerequisite)
			}
		}
	}
	for _, item := range document.Items {
		for _, step := range item.Steps {
			visit(item, step)
		}
	}
	return append(ordered, carded...), nil
}

// selectDispatch picks the first ready row in prerequisite order, or the
// requested row when it is ready.
func selectDispatch(document Plan, reference string) (Dispatch, error) {
	ordered, err := dispatchPriority(document)
	if err != nil {
		return Dispatch{}, err
	}
	for _, ref := range ordered {
		if reference != "" && ref.String() != reference {
			continue
		}
		item, step, _ := dispatchStep(document, ref.String())
		return stepDispatch(item, step), nil
	}
	if item, step, open := Current(document); open && !awaitingDecision(document, Ref{Item: item.ID, Step: step.ID}) && reference == "" {
		// Preserve the empty-rung dispatch until the rung is given steps.
		return stepDispatch(item, step), nil
	}
	if decided, taken := byRecommendation(document); taken && slices.ContainsFunc(document.Decisions, func(decision Decision) bool {
		return decision.Answer != decision.Recommendation && slices.ContainsFunc(decision.Blocks, document.holdsRow)
	}) {
		dispatch, err := selectDispatch(decided, reference)
		if err == nil && dispatch.Item != "" {
			dispatch.Decided = decidedFor(document, Ref{Item: dispatch.Item, Step: dispatch.Step})
			dispatch.Line = dispatchLine(dispatch)
		}
		return dispatch, err
	}
	if reference != "" {
		return finishDispatch(Dispatch{Waiting: "requested row is not ready"}), nil
	}
	var held, answer []string
	for _, decision := range document.Decisions {
		if !decision.holding() {
			continue
		}
		for _, row := range decision.Blocks {
			if !document.holdsRow(row) {
				continue
			}
			held = append(held, row+" is held by decision "+decision.ID+": "+decision.holds())
			if decision.Answer == "" && decision.LeadAnswers() && !slices.Contains(answer, decision.ID) {
				answer = append(answer, decision.ID)
			}
		}
	}
	if len(held) != 0 {
		return finishDispatch(Dispatch{Waiting: strings.Join(held, "; "), Answer: answer}), nil
	}
	if len(document.Items) != 0 {
		return finishDispatch(Dispatch{Waiting: "remaining rows require prerequisite evidence"}), nil
	}
	return finishDispatch(Dispatch{Complete: true}), nil
}

// besideThePlan is document with what the repository records beside it in its trunk's checkout, which dispatch and
// admission both read from whichever worktree they run in: the card's holder while a measurement run measures or a
// pinned sweep of the lanes runs (cardHolder, lanesSweep.holder). Read from the worktree's own state, a linked
// worktree saw no run and handed out card steps (SQA-795). A record that cannot be read is no free card.
func besideThePlan(document Plan, trunk processlock.Trunk) (Plan, error) {
	run, recorded, err := ReadMeasurementRun(trunk)
	var sweep lanesSweep
	_, sweepErr := jsonfile.DecodeKept(processlock.LanesRun.Path(trunk), &sweep)
	document.cardHolder = cmp.Or(cardHolder(run, recorded), sweep.holder())
	return document, errors.Join(err, sweepErr)
}

// AdmitLanding refuses refs, landed together on document in the worktree at root, that dispatch would not give the
// request's role: any step while a recorded stop holds its mode, a step that waits on a prerequisite or a decision,
// another lane's row, and, for a worker, any step but the one dispatch names, the batch's earlier steps having left.
// It reads what dispatch reads beside the plan (besideThePlan).
func AdmitLanding(ctx context.Context, root string, document Plan, request DispatchRequest, refs []Ref) error {
	repository, _, err := resolveRevision(ctx, root, gitHeadRevision)
	if err != nil {
		return err
	}
	trunk, err := processlock.TrunkOf(ctx, repository)
	if err != nil {
		return err
	}
	if document, err = besideThePlan(document, trunk); err != nil {
		return err
	}
	role, err := AutomationRole(request.Role)
	if err != nil {
		return err
	}
	worker, err := dispatchWorker(request.Worker)
	if err != nil {
		return err
	}
	mode, err := ExecutionMode(request.Mode)
	if err != nil {
		return err
	}
	stop, err := ReadStop(ctx, root, "", mode)
	if err != nil {
		return err
	}
	for _, ref := range refs {
		if err := stop.RequireExecution(); err != nil {
			return fmt.Errorf("plan: a recorded stop holds %s: %w", ref, err)
		}
		if err := admits(document, role, worker != "", ref); err != nil {
			return err
		}
		if document, err = advancePlan(document, ref.Item, ref.Step, ref.Step == "."); err != nil {
			return err
		}
	}
	return nil
}

// admits refuses ref unless dispatch gives it to role: for a worker, or a rung with no steps, the one step dispatch
// names, and otherwise any step it would give.
func admits(document Plan, role string, worker bool, ref Ref) error {
	if other := otherLane(document, role); other != "" {
		return errors.New("plan: " + other)
	}
	reference := ref.String()
	if worker || ref.Step == "." {
		reference = ""
	}
	dispatch, err := selectDispatch(document, reference)
	switch {
	case err != nil:
		return err
	case dispatch.Item == ref.Item && dispatch.Step == ref.Step:
		return nil
	case worker:
		return fmt.Errorf("plan: a worker lands only the step dispatch gives it (%s), never %s", dispatch.Line, ref)
	}
	return fmt.Errorf("plan: %s %s to %s: %s", DispatchWithheld, ref, role, dispatch.Line)
}

// DispatchWithheld says, in the refusal of a landing of a step dispatch would not give the role landing it, what
// dispatch did: the landing's history puts such a refusal down to the request.
const DispatchWithheld = "dispatch would not give"

// otherLane says why role takes no row of the plan, which is its lane's alone: a role named that is another lane's
// (single-source/step-fields, where every row's owner was the plan's lane); empty when role takes its rows.
func otherLane(document Plan, role string) string {
	if role = normalizedRole(role); document.Lane == "" || role == worklease.UnassignedRole || role == document.Lane {
		return ""
	}
	return "the plan is lane " + document.Lane + "'s, and gives role " + role + " no row"
}

// byRecommendation is the plan with each unanswered decision taken at its recommendation, and whether it took any: once
// no row is ready but those a question blocks, they go on under the recommended option, and an answer given before then
// is the one they go on under. The loop never waits on a question, except one that changes a standing rule.
func byRecommendation(document Plan) (Plan, bool) {
	decided := slices.Clone(document.Decisions)
	taken := false
	for at := range decided {
		if decided[at].Answer == "" && !decided[at].answeredByHand() {
			decided[at].Answer = decided[at].Recommendation
			taken = true
		}
	}
	document.Decisions = decided
	return document, taken
}

// decidedFor names the unanswered decisions a step goes on under.
func decidedFor(document Plan, ref Ref) []string {
	var taken []string
	for _, decision := range document.Decisions {
		if decision.Answer == "" && !decision.answeredByHand() && decision.Covers(ref) {
			taken = append(taken, decision.ID+": "+decision.Recommendation)
		}
	}
	return taken
}

// awaitingDecision says a decision keeps ref from running as it stands: its rows were written for the recommended
// option. Dispatch moves past it while another row is ready (byRecommendation).
func awaitingDecision(document Plan, ref Ref) bool {
	return slices.ContainsFunc(document.Decisions, func(decision Decision) bool {
		return decision.Answer != decision.Recommendation && decision.Covers(ref)
	})
}

// holdingDecision is the decision ref cannot run under (holding).
func holdingDecision(document Plan, ref Ref) (Decision, bool) {
	at := slices.IndexFunc(document.Decisions, func(decision Decision) bool { return decision.holding() && decision.Covers(ref) })
	if at < 0 {
		return Decision{}, false
	}
	return document.Decisions[at], true
}

// holding says the decision requires an explicit answer and has none, or
// it was answered another way than its rows were written for, until they are rewritten or retired.
func (decision Decision) holding() bool {
	return decision.Answer != decision.Recommendation && (decision.Answer != "" || decision.answeredByHand())
}

// holdsRow says the plan holds row, an item or an exact item/step as a decision's blocks name it.
func (document Plan) holdsRow(row string) bool {
	if ref, step := parseRef(row); step {
		_, held := ExactStep(document, ref.Item, ref.Step)
		return held
	}
	_, held := exactPlanItem(document, row)
	return held
}

// holds says why a holding decision holds its rows.
func (decision Decision) holds() string {
	switch {
	case decision.Answer == "" && decision.IsOwnersAct():
		return "its answer is an act only the owner takes, so it waits for the owner's answer while other rows run"
	case decision.Answer == "" && decision.Replaces != nil:
		return "the lead answers it now (go run ./cmd/plan -answer -title <option> " + decision.ID + ") before measuring the frozen control"
	case decision.Answer == "":
		// The lead answers it, never the owner (owner 2026-11-13, "don't wait for answers from me"): a session read "waits
		// for the owner's answer" here and sat 8 hours on capacity-record-history (doctrine-answer).
		return "it changes a standing rule, so no unattended run takes its recommendation: the lead answers it now (go run ./cmd/plan -answer -title <option> " + decision.ID + "), and its rows go on"
	}
	return "answered " + strconv.Quote(decision.Answer) + ", and the row was written for another answer; rewrite or retire it"
}

// unnamedFailures are the failing tests no open plan row already names (by full key or test name).
func unnamedFailures(document Plan, failed []string) []string {
	var out []string
	for _, entry := range failed {
		_, testName, _ := strings.Cut(entry, " ")
		covered := false
		for _, item := range document.Items {
			if strings.Contains(item.Title, entry) || (testName != "" && strings.Contains(item.Title, testName)) {
				covered = true
				break
			}
			for _, step := range item.Steps {
				for _, text := range []string{step.Title, step.Verify, step.Rationale} {
					if strings.Contains(text, entry) || (testName != "" && strings.Contains(text, testName)) {
						covered = true
						break
					}
				}
				if covered {
					break
				}
			}
			if covered {
				break
			}
		}
		if !covered {
			out = append(out, entry)
		}
	}
	return out
}
