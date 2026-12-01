package plan

import (
	"fmt"
	"strings"

	"overgo/internal/processcontrol"
	"overgo/internal/quietmachine"
)

// TestTurnName names the host-wide turn serializing full test runs across processes.
const TestTurnName = "overgo-test-turn"

// ResourceHolders reports the active cross-process holders of the graphics card,
// test turn, and quiet machine at the moment of inspection.
type ResourceHolders struct {
	CardHolders     []string
	TestTurnHolders []string
	QuietMachine    string
}

// SessionNotice holds the session-level operational context that both
// `go run ./cmd/plan -next` and the session hooks print beside the dispatched step.
type SessionNotice struct {
	Preflight      string
	Land           string
	Rules          []string
	MeasurementRun string
	Holders        ResourceHolders
	OpenDecisions  []string
}

// MeasurementRunNotice formats the checkout's newest measurement run record
// (ReadMeasurementRun) as a single notice line, or empty when none is kept.
func MeasurementRunNotice(root string) string {
	run, kept := ReadMeasurementRun(root)
	if !kept {
		return ""
	}
	return "OVERGO MEASUREMENT RUN: " + run.Report() + "."
}

// ReadResourceHolders inspects active cross-process holders of the graphics
// card, test turn, and quiet machine without blocking.
func ReadResourceHolders() ResourceHolders {
	var holders ResourceHolders
	if card, err := processcontrol.TurnsHeld(processcontrol.CardTurnPrefix); err == nil {
		holders.CardHolders = card
	}
	if testTurns, err := processcontrol.TurnsHeld(TestTurnName); err == nil {
		holders.TestTurnHolders = testTurns
	}
	holders.QuietMachine = quietmachine.Status(quietmachine.Name)
	return holders
}

// BuildSessionNotice assembles the operational lines for a dispatched step in
// root: preflight and land commands, any active measurement run, live card and
// quiet-machine holders, and open decisions in document.
func BuildSessionNotice(root string, dispatch Dispatch, document *Plan) SessionNotice {
	notice := SessionNotice{
		MeasurementRun: MeasurementRunNotice(root),
		Holders:        ReadResourceHolders(),
	}
	if dispatch.Item != "" && dispatch.Step != "" && dispatch.Step != "." && dispatch.Waiting == "" && !dispatch.Complete {
		ref := dispatch.Item + "/" + dispatch.Step
		notice.Preflight = "go run ./cmd/gate -plan " + ref + " -preflight"
		notice.Land = "go run ./cmd/loop -land " + ref + " -message-file -"
		if document != nil {
			if step, found := ExactStep(*document, dispatch.Item, dispatch.Step); found {
				notice.Rules = MatchingSkillRules(root, step.Files)
			}
		}
	}
	if document != nil {
		for _, decision := range document.Decisions {
			if strings.TrimSpace(decision.Answer) != "" {
				continue
			}
			kind := "open"
			switch {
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

// Lines renders any active card, test-turn, or quiet-machine holder notices.
func (h ResourceHolders) Lines() []string {
	var lines []string
	if len(h.CardHolders) > 0 {
		lines = append(lines, "card held by: "+strings.Join(h.CardHolders, "; "))
	}
	if len(h.TestTurnHolders) > 0 {
		lines = append(lines, "test turn held by: "+strings.Join(h.TestTurnHolders, "; "))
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
	if n.Preflight != "" {
		lines = append(lines, "preflight: "+n.Preflight)
	}
	if n.Land != "" {
		lines = append(lines, "land: "+n.Land)
	}
	for _, rule := range n.Rules {
		lines = append(lines, "rule: "+rule)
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
