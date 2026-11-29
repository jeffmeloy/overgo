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
	"overgo/internal/plan"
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
	event := plan.ControlEvent{Kind: plan.ControlStop, Lane: role, Worker: worker, Worktree: filepath.ToSlash(root), Mode: cmp.Or(c.stopMode, plan.ExecutionAll), CodeCommit: strings.TrimSpace(string(head)), Previous: current.ID}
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
		expected, err := artifact.ParseID(cmp.Or(c.resumeStop, c.maintenanceStop))
		if err != nil {
			return err
		}
		if expected != current.ID || current.Event == nil {
			return errors.New("plan: requested stop is not the current scoped authority")
		}
		event.Mode = current.Event.Mode
		if c.stopMode != "" && c.stopMode != event.Mode {
			return errors.New("plan: resume cannot change stop scope")
		}
		event.Kind = plan.ControlResume
		event.ReasonCode = plan.ResumeCode
		if c.maintenanceStop != "" {
			if len(args) == 0 {
				return errors.New("plan: maintenance requires item/step and a reason")
			}
			event.Kind = plan.ControlMaintenance
			event.ReasonCode = plan.MaintenanceCode
			event.Task = args[0]
			args = args[1:]
		}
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
	if recorded.Kind == plan.ControlMaintenance {
		fmt.Fprintf(output, "For task %s only: inherit %s=%s with worker=%s; unattended work remains stopped.\n", recorded.Task, plan.AutomationMaintenanceEnvironment, recorded.ID, recorded.Worker)
	}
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
		dispatch, err = plan.ResolveDispatch(context.Background(), commandWorktree, request)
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
			if loadErr == nil {
				docPtr = &document
			}
			for _, line := range plan.BuildSessionNotice(commandWorktree, dispatch, docPtr).Lines() {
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
