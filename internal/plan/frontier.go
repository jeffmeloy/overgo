package plan

import (
	"slices"
	"strings"

	"overgo/internal/worklease"
)

// Ref names one plan row as an exact item/step identity.
type Ref struct {
	Item string `json:"item"`
	Step string `json:"step"`
}

// String renders the canonical item/step reference.
func (r Ref) String() string { return r.Item + stepReferenceSeparator + r.Step }

// parseRef is the step reference names, and whether it names one exact item/step.
func parseRef(reference string) (Ref, bool) {
	item, step, found := strings.Cut(reference, stepReferenceSeparator)
	return Ref{Item: item, Step: step}, found && worklease.ValidPlanID(item) && worklease.ValidPlanID(step)
}

// AbsentReferences are the exact steps document's open steps await and its open decisions block that it does not
// hold, each once, in document order. A step leaves the plan by landing or by retirement, and only a landing settles
// what a reference awaits, which the plan alone cannot show: the landing proves each new one by its Landed-Row trailer,
// so no dispatch reads history (SQA-816).
func AbsentReferences(document Plan) []Ref {
	var absent []Ref
	note := func(reference string) {
		ref, exact := parseRef(reference)
		if !exact || slices.Contains(absent, ref) {
			return
		}
		if _, held := ExactStep(document, ref.Item, ref.Step); !held {
			absent = append(absent, ref)
		}
	}
	for _, item := range document.Items {
		for _, step := range item.Steps {
			for _, reference := range step.DependsOn {
				note(reference)
			}
		}
	}
	for _, decision := range document.Decisions {
		for _, row := range decision.Blocks {
			note(row)
		}
	}
	return absent
}

// ReadyFrontier returns every dispatchable open step in deterministic
// document order: each open step whose dependencies are all proven by gated
// completion evidence or retained done state. Current remains the
// single-lane compatibility selector; its selection is always a member of
// this frontier, so a single-lane driver and a leased multi-lane driver can
// never disagree about what is dispatchable.
func ReadyFrontier(d Plan) ([]Ref, error) {
	frontier := []Ref{}
	for _, item := range d.Items {
		for _, step := range item.Steps {
			if dependenciesSatisfied(d, step) {
				frontier = append(frontier, Ref{Item: item.ID, Step: step.ID})
			}
		}
	}
	return frontier, nil
}

// A plan reference joins its item and step with a slash.
const stepReferenceSeparator = "/"
