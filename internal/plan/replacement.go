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

// Replacement is the replacement of one restoration key's pin, which a scope-change decision asks the owner to approve
// (linux-evidence/decisions): the key and why its pin is replaced, and either the pin it replaces, as the target value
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
	}
	return nil
}

// ValidateReplacements refuses a decision that asks for a replacement other than as one: an owner's scope-change
// offering exactly the two answers of its form (ReplaceThePin or AcceptTheValue, then KeepThePin), for one key no other
// open decision asks for,
// that, while open, blocks every step it gates (ReplacementGates); and an approved replacement that names no decision,
// or the same key and control twice. Validate holds a plan to it, and a reader of the approvals holds a plan it reads
// alone to it too.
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
		if decision.OwnersAct != OwnersActScopeChange || !slices.Equal(decision.Options, []string{replacement.approving(), KeepThePin}) || replacement.Decision != "" {
			return fmt.Errorf("plan decision %q replaces a pin: it is the owner's %s, offering exactly %q and %q", decision.ID, OwnersActScopeChange, replacement.approving(), KeepThePin)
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
				return fmt.Errorf("plan decision %q asks to replace the pin of %s and blocks none of %s, whose checks run or judge its control before the owner answers: name them in its blocks",
					decision.ID, replacement.Key, strings.Join(unblocked, ", "))
			}
		}
		asked[replacement.Key] = decision.ID
	}
	approved := map[[2]string]bool{}
	for _, replacement := range document.Replacements {
		if err := validReplacement(replacement); err != nil {
			return err
		}
		pair := [2]string{replacement.Key, replacement.Control}
		if replacement.Decision == "" || approved[pair] {
			return errors.New("plan: an approved replacement names the decision that approved it, once for its key and control")
		}
		approved[pair] = true
	}
	return nil
}

// ReplacementGates are the steps of the plan a question replacing key's pin gates, which no recommendation may start
// before the owner answers it: each whose check runs cmd/validate naming key (a decline's -gap, a control's -keys), each
// grouped check of matched controls (-check-restoration-controls), which judges every key of its column at once, and
// each whose check cannot be parsed, which might run either. A step that names another key alone is no gate of it, and
// runs while the owner considers.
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
