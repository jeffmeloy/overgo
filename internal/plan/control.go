package plan

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/atomicfile"
	"overgo/internal/planverify"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/strictjson"
	"overgo/internal/worklease"
)

// stopFile holds a worktree's current stop or resume, in the checkout's
// process state. It is operational state,
// kept out of the evidence store: a stop neither churns the store every
// store-reading suite depends on, nor needs the store opened to be read.
const stopFile = "stop.json"

// stopLock serializes stop writers, so a writer that has not seen the
// current decision cannot replace it.
const stopLock = "stop.lock"

// stopFileMode keeps the stop state private to the account that runs the checkout.
const stopFileMode = 0o600

const (
	// AutomationModeEnvironment follows the driver into dispatch and gate subprocesses.
	AutomationModeEnvironment = "OVERGO_AUTOMATION_MODE"
	// ExecutionInteractive identifies supervised work; the loop sets unattended explicitly.
	ExecutionInteractive = "interactive"
	// ExecutionUnattended identifies the loop's own work.
	ExecutionUnattended = "unattended"
	// ExecutionAll scopes a recorded stop to both execution modes.
	ExecutionAll = "all"
)

// ControlEvent is one recorded decision on a worktree's execution: a stop or
// the resume that retires it.
type ControlEvent struct {
	Kind       string      `json:"kind"`
	Lane       string      `json:"lane"`
	ReasonCode string      `json:"reason_code"`
	Detail     string      `json:"detail"`
	CodeCommit string      `json:"code_commit"`
	ID         artifact.ID `json:"-"`
	Worktree   string      `json:"worktree"`
	Worker     string      `json:"worker"`
	Mode       string      `json:"mode"`
	Previous   artifact.ID `json:"previous,omitzero"`
	// ClearsWhen is, for a stop on an outside need, the command that exits zero once the need is met: dispatch runs it
	// while the stop stands and resumes the work when it passes (clearOutsideStop).
	ClearsWhen string `json:"clears_when,omitzero"`
}

// stopState is the stop file: the current stop or resume.
type stopState struct {
	Current ControlEvent `json:"current"`
}

func validateControl(event ControlEvent) error {
	if !worklease.ValidAutomationText(event.Lane) || !worklease.ValidAutomationText(event.ReasonCode) || !validAutomationDetail(event.Detail) ||
		!worklease.ValidCommit(event.CodeCommit) || !filepath.IsAbs(event.Worktree) || strings.Contains(event.Worktree, worklease.NonCanonicalPathSeparator) ||
		!worklease.ValidAutomationText(event.Worker) || event.Worker == worklease.UnassignedRole || !slices.Contains([]string{ExecutionAll, ExecutionInteractive, ExecutionUnattended}, event.Mode) {
		return errors.New("plan: stop control requires exact worktree, lane, worker and execution scope")
	}
	if event.Previous.Valid() && event.Previous.Kind() != artifact.KindEvidence {
		return errors.New("plan: invalid stop predecessor")
	}
	switch event.Kind {
	case ControlStop:
		// An outside need names the check that finds it met; the owner's request is lifted by the owner alone.
		if outside := event.ReasonCode != StopRequested; outside != (strings.TrimSpace(event.ClearsWhen) != "") {
			return errors.New("plan: a licence or hardware stop names the command that passes once its need is met (-clears-when), and a requested stop names none")
		}
		_, _, err := ParseStopReason(event.ReasonCode + ": " + event.Detail)
		return err
	case ControlResume:
		if event.ReasonCode != ResumeCode || !event.Previous.Valid() || event.ClearsWhen != "" {
			return errors.New("plan: resume requires an exact recorded stop")
		}
	default:
		return errors.New("plan: invalid stop control kind")
	}
	return nil
}

// identify gives an event its content identity, the ID a request names to
// resume a stop.
func identify(event ControlEvent) (ControlEvent, error) {
	id, err := artifact.JSONID(artifact.KindEvidence, event)
	event.ID = id
	return event, err
}

// ExecutionMode resolves the driver mode without inferring supervision from a PID.
func ExecutionMode(explicit string) (string, error) {
	mode := cmp.Or(strings.TrimSpace(explicit), strings.TrimSpace(os.Getenv(AutomationModeEnvironment)), ExecutionInteractive)
	if mode != ExecutionInteractive && mode != ExecutionUnattended {
		return "", errors.New("plan: execution mode must be interactive or unattended")
	}
	return mode, nil
}

// StopStatus projects the worktree's stop; a changed HEAD never grants
// resumption. An unreadable stop file blocks execution while remaining
// readable for repair.
type StopStatus struct {
	State       string        `json:"state"`
	ID          artifact.ID   `json:"id,omitzero"`
	Event       *ControlEvent `json:"event,omitempty"`
	CurrentHead string        `json:"current_head,omitzero"`
	Blocked     bool          `json:"blocked"`
	Problem     string        `json:"problem,omitzero"`
}

// ReadStop reads the worktree's stop file.
func ReadStop(ctx context.Context, root, head, mode string) (StopStatus, error) {
	mode, err := ExecutionMode(mode)
	if err != nil {
		return StopStatus{}, err
	}
	root, err = filepath.Abs(root)
	if err != nil {
		return StopStatus{}, err
	}
	root = filepath.ToSlash(root)
	raw, err := os.ReadFile(filepath.Join(root, processlock.StateDirectory, stopFile))
	if errors.Is(err, os.ErrNotExist) {
		return StopStatus{State: stopAbsent, CurrentHead: head}, nil
	}
	if err != nil {
		return StopStatus{State: stopInvalid, Blocked: true, Problem: err.Error()}, nil
	}
	var state stopState
	if err := strictjson.DecodeBytes(raw, &state); err != nil {
		return StopStatus{State: stopInvalid, Blocked: true, Problem: "stop file is malformed: " + err.Error()}, nil
	}
	current, err := identify(state.Current)
	if err != nil || validateWritten(current) != nil || !strings.EqualFold(current.Worktree, root) {
		return StopStatus{State: stopInvalid, Blocked: true, Problem: "stop file does not name a valid stop or resume for this worktree"}, nil
	}
	status := StopStatus{State: stopActive, ID: current.ID, Event: &current, CurrentHead: head}
	if current.Kind == ControlResume {
		status.State = stopResumed
	}
	if head == "" {
		if _, resolved, headErr := resolveRevision(ctx, root, gitHeadRevision); headErr == nil {
			status.CurrentHead = resolved
		}
	}
	status.Blocked = status.State == stopActive && (current.Mode == ExecutionAll || current.Mode == mode)
	return status, nil
}

// String keeps stop provenance and explicit recovery visible in command output.
func (status StopStatus) String() string {
	if status.Event == nil {
		return fmt.Sprintf("stop=%s id=%s %s", status.State, status.ID, status.Problem)
	}
	return fmt.Sprintf("stop=%s id=%s lane=%s worker=%s scope=%s worktree=%s bound_head=%s current_head=%s reason=%s: %s %s", status.State, status.ID, status.Event.Lane, status.Event.Worker, status.Event.Mode, status.Event.Worktree, status.Event.CodeCommit, status.CurrentHead, controlCode(status.Event.ReasonCode), status.Event.Detail, status.Problem)
}

// RequireExecution refuses execution under an unreadable stop or one that holds the caller's mode.
func (status StopStatus) RequireExecution() error {
	if status.State == stopInvalid || status.Blocked {
		return errors.New(status.String())
	}
	return nil
}

// RecordStop writes one recorded decision to the worktree's stop file: a
// stop or resume replaces the current decision. Each must name the decision it follows, so a stale
// decision is refused rather than overwriting a newer one.
func RecordStop(ctx context.Context, event ControlEvent) (ControlEvent, error) {
	root, err := filepath.Abs(event.Worktree)
	if err != nil {
		return ControlEvent{}, err
	}
	event.Worktree = filepath.ToSlash(root)
	if err := validateControl(event); err != nil {
		return ControlEvent{}, err
	}
	if err := processlock.EnsureStateDirectory(root); err != nil {
		return ControlEvent{}, err
	}
	lock, err := processlock.AcquireContext(ctx, filepath.Join(root, processlock.StateDirectory, stopLock), stopFileMode)
	if err != nil {
		return ControlEvent{}, err
	}
	defer lock.Close()
	current, err := ReadStop(ctx, root, event.CodeCommit, ExecutionInteractive)
	if err != nil {
		return ControlEvent{}, err
	}
	if event.Previous != current.ID {
		return ControlEvent{}, errors.New("plan: stop changed; review its current identity before retrying")
	}
	if current.Event != nil && current.State != stopResumed && (event.Lane != current.Event.Lane || event.Mode != current.Event.Mode && !(event.Kind == ControlStop && event.Mode == ExecutionAll)) {
		return ControlEvent{}, errors.New("plan: stop lane or scope mismatch")
	}
	if event.Kind != ControlStop && (current.Event == nil || current.State != stopActive || event.Mode != current.Event.Mode) {
		return ControlEvent{}, errors.New("plan: resume requires the exact scope of a valid active stop")
	}
	identified, err := identify(event)
	if err != nil {
		return ControlEvent{}, err
	}
	data, err := json.MarshalIndent(stopState{Current: identified}, "", "  ")
	if err != nil {
		return ControlEvent{}, err
	}
	if err := atomicfile.Write(filepath.Join(root, processlock.StateDirectory, stopFile), append(data, '\n'), stopFileMode); err != nil {
		return ControlEvent{}, err
	}
	if identified.Kind == ControlStop {
		if err := processcontrol.NotifyCampaignStop(ctx, root); err != nil {
			return identified, fmt.Errorf("stop recorded, but live supervisor notification failed: %w", err)
		}
	}
	return identified, nil
}

// The control vocabulary: a stop's kinds, and the code of the resume that retires a stop. A stop is the owner's request or an outside need it names; a choice between options is never a stop, since
// the work takes its default and goes on.
const (
	// StopRequested is the reason code of a stop a prompt asked for (RequireStopRequest).
	StopRequested = "requested"
	// stopLicence waits on a licence the owner accepts on their own account; its detail names the licence.
	stopLicence = "licence"
	// stopHardware waits on a device the work needs and the machine lacks; its detail names the device.
	stopHardware = "hardware"
	// ResumeCode is the code of the resume that retires a stop.
	ResumeCode = "resume"
)

var stopKinds = []string{StopRequested, stopLicence, stopHardware}

// writtenControlCodes are the codes older stop files hold, which a read judges and shows as the codes that replaced
// them while each event keeps the identity its written codes give, the ID its stop was issued with: a stop file is each
// checkout's own state, and its next stop or resume writes it in the current codes. Before 2026-10-23 the codes were
// user-stop and operator-resume; before 2026-11-07 a stop could be irreversible or
// external-prereq, each read now as a stop that holds until the owner resumes it, which is what each was.
var writtenControlCodes = map[string]string{
	"user-stop": StopRequested, "operator-resume": ResumeCode,
	"irreversible": StopRequested, "external-prereq": StopRequested,
}

// controlCode is the current code of a written one.
func controlCode(written string) string { return cmp.Or(writtenControlCodes[written], written) }

// validateWritten validates a read event in the current codes.
func validateWritten(event ControlEvent) error {
	event.ReasonCode = controlCode(event.ReasonCode)
	return validateControl(event)
}

// ParseStopReason splits a stop's reason into its kind and detail. It admits the owner's request and the two outside
// needs, each of which names what it waits on; a decision, a missing file, a download or any other kind is refused,
// since the work decides, fetches or builds it and goes on.
func ParseStopReason(reason string) (string, string, error) {
	code, detail, _ := strings.Cut(strings.TrimSpace(reason), stopReasonSeparator)
	code, detail = strings.TrimSpace(code), strings.TrimSpace(detail)
	if !slices.Contains(stopKinds, code) {
		return "", "", fmt.Errorf("stop refused: %q is no stop -- a stop is requested: when the owner asked, licence: <the licence the owner accepts> or hardware: <the device that is missing>; a choice between options takes its default and the work goes on", reason)
	}
	if code != StopRequested && detail == "" {
		return "", "", fmt.Errorf("stop refused: a %s stop names what it waits on", code)
	}
	return code, detail, nil
}

// ControlStop records a stop; it never expires with HEAD.
const ControlStop = "stop"

// ControlResume explicitly retires one scoped stop.
const ControlResume = "resume"

const (
	stopAbsent  = "absent"
	stopInvalid = "invalid"
	stopActive  = "active"
	stopResumed = "resumed"
)

// CLI stop reasons encode category and detail with a colon.
const stopReasonSeparator = ":"

// clearOutsideStop resumes the work at root when the stop that blocks it waits on an outside need and its ClearsWhen
// command now passes, recording the resume as the command that cleared it; it returns the stop as it stands after and
// whether it cleared it. A stop the owner requested, one whose check still fails, or no stop is left as it is: on
// 2026-11-07 a stop on the trunk's hook setting outlived the owner's fixing it, waiting for a resume by hand.
func clearOutsideStop(ctx context.Context, root, head, mode string, status StopStatus) (StopStatus, bool, error) {
	if !status.Blocked || status.Event == nil || status.Event.Kind != ControlStop || status.Event.ClearsWhen == "" {
		return status, false, nil
	}
	if _, err := planverify.Execute(ctx, root, status.Event.ClearsWhen, nil); err != nil {
		return status, false, nil
	}
	resume := *status.Event
	resume.Kind, resume.ReasonCode, resume.Previous, resume.ClearsWhen = ControlResume, ResumeCode, status.ID, ""
	resume.Detail = "cleared: " + status.Event.ClearsWhen + " passed"
	if head != "" {
		resume.CodeCommit = head
	}
	if _, err := RecordStop(ctx, resume); err != nil {
		return status, false, err
	}
	cleared, err := ReadStop(ctx, root, head, mode)
	return cleared, err == nil, err
}
