package main

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
)

// Called only inside withPlanMutation's process-owned critical section.
func savePlanMutation(root string, document plan.Plan) error {
	return plan.Save(filepath.Join(root, filepath.FromSlash(plan.Path)), document)
}

// Stop controls remain usable when the live plan cannot load. They publish
// through the control home without waiting for a running gate's mutation lock.
func recordStopControlCommand(root string, c cli, args []string, output io.Writer) error {
	role, err := plan.AutomationRole(c.role)
	if err != nil {
		return err
	}
	worker := cmp.Or(strings.TrimSpace(c.worker), strings.TrimSpace(os.Getenv(plan.AutomationWorkerEnvironment)))
	if worker == "" {
		return errors.New("plan: stop control requires -worker or OVERGO_AUTOMATION_WORKER")
	}
	root, err = filepath.Abs(root)
	if err != nil {
		return err
	}
	head, err := commandInput(root, nil, "git", "rev-parse", "HEAD")
	if err != nil {
		return err
	}
	current, err := plan.ReadStop(context.Background(), root, strings.TrimSpace(string(head)), plan.ExecutionInteractive)
	if err != nil {
		return err
	}
	event := plan.ControlEvent{Kind: plan.ControlStop, Lane: role, Worker: worker, Worktree: filepath.ToSlash(root), Mode: plan.ExecutionAll, CodeCommit: strings.TrimSpace(string(head)), Previous: current.ID}
	if c.stop {
		reason := strings.TrimSpace(strings.Join(args, commandWordSeparator))
		code, detail, err := plan.ParseStopReason(reason)
		if err != nil {
			return err
		}
		event.ReasonCode = strings.TrimSpace(code)
		event.Detail = cmp.Or(strings.TrimSpace(detail), event.ReasonCode)
		event.ClearsWhen = strings.TrimSpace(c.clearsWhen)
		if event.ReasonCode == plan.StopRequested && os.Getenv(plan.AutomationWorkerEnvironment) != "" {
			return errors.New("plan: only an explicit operator command can request a pause")
		}
	} else {
		expected, err := artifact.ParseID(c.resumeStop)
		if err != nil {
			return err
		}
		if expected != current.ID || current.Event == nil {
			return errors.New("plan: requested stop is not the current scoped authority")
		}
		event.Mode = current.Event.Mode
		event.Kind = plan.ControlResume
		event.ReasonCode = plan.ResumeCode
		event.Detail = strings.TrimSpace(strings.Join(args, commandWordSeparator))
		if event.Detail == "" {
			return errors.New("plan: explicit resume requires a reason")
		}
	}
	recorded, err := plan.RecordStop(context.Background(), event)
	if err != nil {
		return err
	}
	if c.json {
		return json.NewEncoder(output).Encode(struct {
			ID    artifact.ID       `json:"id"`
			Event plan.ControlEvent `json:"event"`
		}{recorded.ID, recorded})
	}
	fmt.Fprintf(output, "recorded %s %s lane=%s scope=%s worktree=%s\n", recorded.Kind, recorded.ID, recorded.Lane, recorded.Mode, recorded.Worktree)
	return nil
}

// nextResponse projects the existing dispatch and session notice. The
// gate decides evidence reuse and takes the holds when the command runs.
type nextResponse struct {
	plan.Dispatch
	landingGuidance
	Holders         plan.ResourceHolders `json:"holders"`
	MeasurementRun  string               `json:"measurement_run,omitzero"`
	Decisions       []string             `json:"open_decisions,omitempty"`
	Status          []string             `json:"status"`
	Leftovers       []string             `json:"leftovers"`
	Files           []string             `json:"files,omitempty"`
	DependsOn       []string             `json:"depends_on,omitempty"`
	Rationale       string               `json:"rationale,omitzero"`
	CardWork        bool                 `json:"card_work"`
	Run             string               `json:"run,omitzero"`
	Record          string               `json:"record,omitzero"`
	Check           []string             `json:"check,omitempty"`
	Land            []string             `json:"land,omitempty"`
	PendingPush     []string             `json:"pending_push,omitempty"`
	CheckpointError string               `json:"checkpoint_error,omitzero"`
}

// landingGuidance keeps the prompt, prose and JSON dispatch on the same
// file scope and result contract as the gate.
type landingGuidance struct {
	FileGuidance string `json:"file_guidance,omitzero"`
	TrialResult  string `json:"trial_result,omitzero"`
	RequiresWin  bool   `json:"requires_win,omitzero"`
}

func guidance(item string, step plan.Step) landingGuidance {
	g := landingGuidance{RequiresWin: step.RequiresWin}
	switch {
	case step.Record != "":
		g.FileGuidance = "FILES " + step.Record
	case len(step.Files) != 0:
		g.FileGuidance = "FILES " + strings.Join(step.Files, " ") + " (a clean -from ref also includes its other changes)"
	default:
		g.FileGuidance = "FILES none listed. Use a clean -from ref or go run ./cmd/plan -setfiles -files <paths> " + item + " " + step.ID
	}
	condition := "For an experiment, include"
	if step.RequiresWin {
		condition = "Required for this qualification. Only positive releases dependents. Include"
	}
	g.TrialResult = condition + " one line in -message-file with the measured result, Trial-Result: " + item + "/" + step.ID + " positive|negative|stop"
	return g
}

func writeNext(output io.Writer, trunk processlock.Trunk, dispatch plan.Dispatch, notice plan.SessionNotice, document plan.Plan, c cli) error {
	from := c.from
	response := nextResponse{
		Dispatch: dispatch, Holders: notice.Holders, MeasurementRun: notice.MeasurementRun, Decisions: notice.OpenDecisions,
		Status: []string{"go", "run", "./cmd/loop", "-status"}, Leftovers: []string{"go", "run", "./cmd/loop", "-leftovers"},
		Land: dispatch.LandingArgs(from),
	}
	if len(response.Land) != 0 {
		_, step, ok := locateStep(document, dispatch)
		if !ok || step.Verify != dispatch.Verify || step.Title != dispatch.StepTitle {
			return errors.New("plan: dispatched task changed, run plan -next again")
		}
		response.Files, response.DependsOn, response.Rationale = step.Files, step.DependsOn, step.Rationale
		response.landingGuidance = guidance(dispatch.Item, step)
		response.CardWork, response.Run, response.Record = step.NeedsTheCard(), step.Run, step.Record
		ref := dispatch.Item + "/" + dispatch.Step
		response.Check = []string{"go", "run", "./cmd/plan", "-verify", ref}
		if from != "" {
			if step.Run != "" {
				return errors.New("plan: a run step writes its own record, omit -from")
			}
			response.Check = []string{"go", "run", "./cmd/gate", "-plan", ref, "-from", from, "-preflight"}
			if step.RequiresWin {
				response.Check = append(response.Check, "-message-file", "-")
			}
		}
	}
	// Only the lead can offer a checkpoint. Failure to prove coverage must
	// neither suggest publication nor interrupt ordinary dispatch.
	if from == "" && c.worker == "" && os.Getenv(plan.AutomationWorkerEnvironment) == "" && dispatch.Stop == nil {
		commit, err := landing.PendingCheckpoint(context.Background(), trunk)
		if err != nil {
			response.CheckpointError = err.Error()
		} else if commit != "" {
			response.PendingPush = []string{"go", "run", "./cmd/loop", "-push", commit, "-confirm-push"}
		}
	}
	return json.NewEncoder(output).Encode(response)
}

// Inspection and executable prompts share one typed dispatch and stop projection.
func printDispatch(c cli, args []string, output io.Writer) error {
	if c.from != "" && (!c.next || !c.json || c.verify || c.prompt || c.add || strings.TrimSpace(c.from) == "") {
		return errors.New("plan: dispatch accepts a candidate -from only with -next -json")
	}
	if len(args) > 1 || len(args) != 0 && !c.prompt && !c.verify {
		return errors.New("plan: only -prompt and -verify accept one explicit item/step")
	}
	reference := ""
	if len(args) == 1 {
		reference = args[0]
	}
	document, loadErr := loadCommandPlan()
	if c.verify && reference != "" {
		if loadErr != nil {
			return loadErr
		}
		itemID, stepID, ok := strings.Cut(reference, "/")
		if !ok || itemID == "" || stepID == "" || strings.Contains(stepID, "/") {
			return fmt.Errorf("plan: %q is not an item/step reference", reference)
		}
		it, st, found := locateStep(document, plan.Dispatch{Item: itemID, Step: stepID})
		if !found {
			return fmt.Errorf("plan: open step %q not found", reference)
		}
		return runVerify(it, st)
	}
	err := loadErr
	var dispatch plan.Dispatch
	if err != nil {
		stop, stopErr := plan.ReadStop(context.Background(), commandWorktree, "", c.mode)
		if stopErr != nil || !stop.Blocked {
			return errors.Join(stopErr, err)
		}
		dispatch = plan.Dispatch{Stop: &stop, Waiting: stop.String(), Line: "plan waiting: " + stop.String()}
		err = nil
	} else {
		request := plan.DispatchRequest{Role: c.role, Worker: c.worker, Mode: c.mode, Reference: reference}
		dispatch, err = plan.ResolveDispatch(context.Background(), commandWorktree, request, landing.FailingTests)
	}
	if err != nil {
		return err
	}
	if c.json && !c.verify && !c.next {
		return json.NewEncoder(output).Encode(dispatch)
	}
	if c.next {
		var docPtr *plan.Plan
		if loadErr == nil {
			docPtr = &document
		}
		// The measurement run is the trunk's, whichever worktree asks (SQA-795).
		trunk, err := processlock.TrunkOf(context.Background(), commandWorktree)
		if err != nil {
			return err
		}
		notice := plan.BuildSessionNotice(trunk, dispatch, docPtr)
		if c.json {
			return writeNext(output, trunk, dispatch, notice, document, c)
		}
		fmt.Fprintln(output, dispatch.Line)
		if notice.Land != "" {
			if _, step, ok := locateStep(document, dispatch); ok {
				g := guidance(dispatch.Item, step)
				fmt.Fprintln(output, g.FileGuidance)
				fmt.Fprintln(output, g.TrialResult)
			}
		}
		if dispatch.Stop != nil && dispatch.Waiting == "" {
			fmt.Fprintln(output, dispatch.Stop.String())
		}
		if loadErr != nil {
			fmt.Fprintf(output, "plan: the plan is unread, so the notice reads none: %v\n", loadErr)
		}
		for _, line := range notice.Lines() {
			fmt.Fprintln(output, line)
		}
		return nil
	}
	if dispatch.Waiting != "" || dispatch.Complete {
		fmt.Fprintln(output, dispatch.Line)
		return nil
	}
	document, err = plan.Load("")
	if err != nil {
		return err
	}
	it, st, found := locateStep(document, dispatch)
	if !found {
		return errors.New("plan: the dispatched task changed before prompt projection")
	}
	if c.verify {
		return runVerify(it, st)
	}
	if dispatch.Stop != nil {
		fmt.Fprintln(output, dispatch.Stop.String())
	}
	printPromptStep(it, st, dispatch.Decided, output)
	trunk, err := processlock.TrunkOf(context.Background(), commandWorktree)
	if err != nil {
		return err
	}
	refusing, since, err := landing.RulesRefusingNow(trunk)
	if err != nil {
		return err
	}
	began := "the first record"
	if !since.IsZero() {
		began = since.Format(time.DateOnly)
	}
	for _, rule := range refusing {
		if rule.Refusals == 1 {
			continue
		}
		// A refusal's cause leads with the edit that clears it and names the place it was refused at after.
		edit, _, _ := strings.Cut(strings.TrimPrefix(rule.Latest, "edit: "), "; rules:")
		edit, _, _ = strings.Cut(edit, "), ")
		fmt.Fprintf(output, "REFUSED %d since %s BY %s: %s\n", rule.Refusals, began, rule.By, edit)
	}
	return nil
}

// CLI argument prose separates already-parsed words with one space.
const commandWordSeparator = " "
