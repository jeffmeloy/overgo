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
		if event.ReasonCode == plan.StopRequested {
			if err := plan.RequireStopRequest(root); err != nil {
				return err
			}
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

// Inspection and executable prompts share one typed dispatch and stop projection.
func printDispatch(c cli, args []string, output io.Writer) error {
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
			return err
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
	if c.json && !c.verify {
		return json.NewEncoder(output).Encode(dispatch)
	}
	if c.next || dispatch.Waiting != "" || dispatch.Complete {
		fmt.Fprintln(output, dispatch.Line)
		if c.next && dispatch.Stop != nil && dispatch.Waiting == "" {
			fmt.Fprintln(output, dispatch.Stop.String())
		}
		if c.next {
			var docPtr *plan.Plan
			if loadErr != nil {
				fmt.Fprintf(output, "plan: the plan is unread, so the notice reads none: %v\n", loadErr)
			} else {
				docPtr = &document
			}
			// The measurement run is the trunk's, whichever worktree asks (SQA-795).
			trunk, err := processlock.TrunkOf(context.Background(), commandWorktree)
			if err != nil {
				return err
			}
			for _, line := range plan.BuildSessionNotice(trunk, dispatch, docPtr).Lines() {
				fmt.Fprintln(output, line)
			}
		}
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
	return nil
}

// CLI argument prose separates already-parsed words with one space.
const commandWordSeparator = " "
