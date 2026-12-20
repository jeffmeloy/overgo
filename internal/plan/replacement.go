package plan

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
)

// The answers a replacement decision offers (Decision.Replaces): its options, exactly ReplaceThePin and KeepThePin for
// a replacement by a matched control and AcceptTheValue and KeepThePin for an accepted value (Replacement.Accepts), so an
// answer approves one replacement or none and no wording stands in for either.
const (
	// ReplaceThePin approves the replacement: the key's restoration is judged against its matched control.
	ReplaceThePin = "replace the pin with the matched control"
	// AcceptTheValue approves an accepted value: the key's restoration holds while its cell stays within the value.
	AcceptTheValue = "accept the value as the pin"
	// KeepThePin declines it: the key stays judged against its pin.
	KeepThePin = "keep the pin"
)

// Replacement binds one restoration decision to one key: the key and why its pin is replaced, and either the pin it replaces, as the target value
// the plan holds and the filing that set it where the target names one, with the frozen restoration protocol of its
// matched control by its identity, judged before the control's candidate is; or, naming no control, the value the owner
// accepts in the pin's place, its reason the attribution of the change (Accepts), which holds the key only while its
// cell stays within that value in its metric's direction (scorecard.DecideReplacement). Decision names the decision that
// approved it, once it is approved and kept in Plan.Replacements; a decision's own replacement names none.
type Replacement struct {
	Key      string  `json:"key"`
	Pin      float64 `json:"pin"`
	Filing   string  `json:"filing,omitzero"`
	Control  string  `json:"control"`
	Reason   string  `json:"reason"`
	Decision string  `json:"decision,omitzero"`
	// Environment is the serving environment, by its identity, whose readings an accepted value holds for, where that is
	// another than the one its target was read under. A value accepted under one driver says nothing of another's.
	Environment string `json:"environment,omitzero"`
}

// elsewhere says the environment an accepted value names, nothing where it names none.
func (replacement Replacement) elsewhere() string {
	if replacement.Environment == "" {
		return ""
	}
	return " under environment " + replacement.Environment
}

// Accepts says the replacement names no matched control: its pin is the value the owner accepts, its reason the
// attribution of the change.
func (replacement Replacement) Accepts() bool {
	return strings.TrimSpace(replacement.Control) == ""
}

// approving is the answer that approves the replacement: AcceptTheValue for an accepted value, ReplaceThePin for a
// matched control.
func (replacement Replacement) approving() string {
	if replacement.Accepts() {
		return AcceptTheValue
	}
	return ReplaceThePin
}

// validReplacement refuses a replacement that names no one key, no finite pin or no reason: a key with a space or comma
// in it names several, a blanket answer no check can hold to one pin, and an accepted value without its attribution
// says nothing of why the owner accepts it.
func validReplacement(replacement Replacement) error {
	switch {
	case replacement.Key == "" || strings.ContainsAny(replacement.Key, " ,;\t\n"):
		return fmt.Errorf("plan: a replacement names one restoration key, not %q", replacement.Key)
	case math.IsNaN(replacement.Pin) || math.IsInf(replacement.Pin, 0) || replacement.Pin <= 0:
		return fmt.Errorf("plan: the replacement of %s names no pin", replacement.Key)
	case strings.TrimSpace(replacement.Reason) == "":
		return fmt.Errorf("plan: the replacement of %s gives no reason", replacement.Key)
	case replacement.Environment != "" && !replacement.Accepts():
		return fmt.Errorf("plan: the matched control of %s names an environment, and both its arms run in the one there is", replacement.Key)
	}
	return nil
}

// ValidateReplacements reserves a new fixed value for the owner and assigns a frozen comparison to the lead.
// One decision per key offers exactly its two options and blocks every step it gates while open (ReplacementGates).
// Each approval must name its decision and be unique for the key and control.
func ValidateReplacements(document Plan) error {
	asked := map[string]string{}
	for _, decision := range document.Decisions {
		if decision.Replaces == nil {
			continue
		}
		replacement := *decision.Replaces
		if err := validReplacement(replacement); err != nil {
			return fmt.Errorf("plan decision %q: %w", decision.ID, err)
		}
		switch {
		case !replacement.Accepts() && decision.IsOwnersAct():
			return fmt.Errorf("plan decision %q: remove owners_act for a matched control, the lead decides it before trials", decision.ID)
		case replacement.Accepts() && decision.OwnersAct != OwnersActScopeChange:
			return fmt.Errorf("plan decision %q: accepting a new fixed value requires the owner's %s", decision.ID, OwnersActScopeChange)
		case !slices.Equal(decision.Options, []string{replacement.approving(), KeepThePin}) || replacement.Decision != "":
			return fmt.Errorf("plan decision %q replaces a pin: offer exactly %q and %q without naming a prior decision", decision.ID, replacement.approving(), KeepThePin)
		}
		if other, twice := asked[replacement.Key]; twice {
			return fmt.Errorf("plan decisions %q and %q both ask to replace the pin of %s", other, decision.ID, replacement.Key)
		}
		if decision.Answer == "" {
			var unblocked []string
			for _, gated := range ReplacementGates(document, replacement.Key) {
				if !decision.Covers(gated) {
					unblocked = append(unblocked, gated.String())
				}
			}
			if len(unblocked) != 0 {
				return fmt.Errorf("plan decision %q asks to replace the pin of %s and blocks none of %s, whose checks run or judge its control before the decision is answered: name them in its blocks",
					decision.ID, replacement.Key, strings.Join(unblocked, ", "))
			}
		}
		asked[replacement.Key] = decision.ID
	}
	type approval struct{ key, control, environment string }
	approved := map[approval]bool{}
	for _, replacement := range document.Replacements {
		if err := validReplacement(replacement); err != nil {
			return err
		}
		given := approval{replacement.Key, replacement.Control, replacement.Environment}
		if replacement.Decision == "" || approved[given] {
			return errors.New("plan: an approved replacement names the decision that approved it, once for its key, control and environment")
		}
		approved[given] = true
	}
	return nil
}

// ReplacementGates are the steps of the plan a question replacing key's pin gates, which no recommendation may start
// before the decision is answered: each check running cmd/validate naming key (a decline's -gap, a control's -keys), each
// grouped check of matched controls (-check-restoration-controls), which judges every key of its column at once, and
// each whose check cannot be parsed, which might run either. A step that names another key alone is no gate of it, and
// runs while the decision is open.
func ReplacementGates(document Plan, key string) []Ref {
	var gates []Ref
	for _, item := range document.Items {
		for _, step := range item.Steps {
			if runs, err := validateRuns(step.Verify); err != nil || slices.ContainsFunc(runs, func(run validateRun) bool {
				return run.flags["check-restoration-controls"] || slices.Contains(run.values, key)
			}) {
				gates = append(gates, Ref{Item: item.ID, Step: step.ID})
			}
		}
	}
	return gates
}

// approvedReplacement is the replacement decision approves, once answered: its own, naming the decision; none where the
// decision asks for none or was answered otherwise than the answer that approves it (ReplaceThePin, AcceptTheValue).
func approvedReplacement(decision Decision) (Replacement, bool) {
	if decision.Replaces == nil || decision.Answer != decision.Replaces.approving() {
		return Replacement{}, false
	}
	approved := *decision.Replaces
	approved.Decision = decision.ID
	return approved, true
}
