package plan

import (
	"fmt"
	"strings"

	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
)

// ResourceHolders reports the active cross-process holders of the graphics card
// and quiet machine at the moment of inspection.
type ResourceHolders struct {
	CardHolders  []string `json:"card_holders,omitempty"`
	QuietMachine string   `json:"quiet_machine,omitzero"`
	// CardUnread is why the card's holders could not be read.
	CardUnread string `json:"card_unread,omitzero"`
}

// SessionNotice holds the session-level operational context that both
// `go run ./cmd/plan -next` and the session hooks print beside the dispatched step.
type SessionNotice struct {
	Land           string
	MeasurementRun string
	Holders        ResourceHolders
	OpenDecisions  []string
}

// MeasurementRunNotice formats the newest measurement run record the trunk's checkout keeps (ReadMeasurementRun) as a
// single notice line, or empty when none is kept.
func MeasurementRunNotice(trunk processlock.Trunk) string {
	run, kept, err := ReadMeasurementRun(trunk)
	if err != nil {
		return "OVERGO MEASUREMENT RUN: " + err.Error() + "."
	}
	if !kept {
		return ""
	}
	return "OVERGO MEASUREMENT RUN: " + run.Report() + "."
}

// ReadResourceHolders inspects active cross-process holders of the graphics
// card and quiet machine without blocking.
func ReadResourceHolders(machine string) ResourceHolders {
	var holders ResourceHolders
	if card, err := processcontrol.TurnsHeld(processcontrol.CardTurnPrefix); err != nil {
		holders.CardUnread = err.Error()
	} else {
		holders.CardHolders = card
	}
	if machine != "" {
		holders.QuietMachine = quietmachine.Status(machine)
	}
	return holders
}

// LandingArgs returns the arguments used by both the hook notice and the
// machine-readable dispatch. A candidate path is always one argument.
func (dispatch Dispatch) LandingArgs(from string) []string {
	if dispatch.Item == "" || dispatch.Step == "" || dispatch.Step == "." || dispatch.Waiting != "" || dispatch.Complete {
		return nil
	}
	args := []string{"go", "run", "./cmd/loop", "-land", dispatch.Item + "/" + dispatch.Step}
	if from != "" {
		args = append(args, "-from", from)
	}
	return append(args, "-message-file", "-")
}

// BuildSessionNotice assembles the operational lines for a dispatched step of the repository whose trunk is trunk:
// preflight and land commands, any active measurement run, live card and quiet-machine holders, and open decisions in
// document.
func BuildSessionNotice(trunk processlock.Trunk, dispatch Dispatch, document *Plan) SessionNotice {
	notice := SessionNotice{
		MeasurementRun: MeasurementRunNotice(trunk),
		Holders:        ReadResourceHolders(quietmachine.Current()),
	}
	notice.Land = strings.Join(dispatch.LandingArgs(""), " ")
	if document != nil {
		for _, decision := range document.Decisions {
			if strings.TrimSpace(decision.Answer) != "" {
				continue
			}
			kind := "open"
			switch {
			case decision.LeadAnswers() && decision.Replaces != nil:
				kind = decision.holds()
			case decision.Doctrine:
				kind = "doctrine"
			case decision.IsOwnersAct():
				kind = "owners_act"
			}
			label := fmt.Sprintf("%s (%s)", decision.ID, kind)
			if len(decision.Blocks) > 0 {
				label += fmt.Sprintf(" blocks %s", strings.Join(decision.Blocks, ","))
			}
			notice.OpenDecisions = append(notice.OpenDecisions, label)
		}
	}
	return notice
}

// Lines renders any active card or quiet-machine holder notices.
func (h ResourceHolders) Lines() []string {
	var lines []string
	if h.CardUnread != "" {
		lines = append(lines, "card holders unread: "+h.CardUnread)
	}
	if len(h.CardHolders) > 0 {
		lines = append(lines, "card held by: "+strings.Join(h.CardHolders, "; "))
	}
	if h.QuietMachine != "" {
		lines = append(lines, "quiet machine: "+h.QuietMachine)
	}
	return lines
}

// Lines renders the non-empty notice lines for display by `plan -next` and the
// session hooks.
func (n SessionNotice) Lines() []string {
	var lines []string
	if n.Land != "" {
		lines = append(lines, "land: "+n.Land)
	}
	if n.MeasurementRun != "" {
		lines = append(lines, n.MeasurementRun)
	}
	lines = append(lines, n.Holders.Lines()...)
	if len(n.OpenDecisions) > 0 {
		lines = append(lines, fmt.Sprintf("open decisions (%d): %s -- go run ./cmd/plan -decisions", len(n.OpenDecisions), strings.Join(n.OpenDecisions, "; ")))
	}
	return lines
}
