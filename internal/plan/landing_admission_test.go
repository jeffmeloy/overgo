package plan

import (
	"testing"

	"overgo/internal/worklease"
)

// TestALandingTakesAnyReadyStep holds a landing to what dispatch would give its role: any ready step, first in the plan
// or not, and none whose prerequisite is open; a batch's later steps count once its earlier ones have left the plan.
func TestALandingTakesAnyReadyStep(t *testing.T) {
	t.Parallel()
	step := func(id string, after ...string) Step {
		return Step{ID: id, Verify: "go test ./...", DependsOn: after}
	}
	document := Plan{Items: []Item{
		{ID: "first", Steps: []Step{step("one"), step("two")}},
		{ID: "later", Steps: []Step{step("do", "first/two")}},
	}}
	role := worklease.UnassignedRole
	for _, check := range []struct {
		refs     []Ref
		admitted bool
	}{
		{[]Ref{{"first", "two"}}, true},
		{[]Ref{{"later", "do"}}, false},
		{[]Ref{{"first", "one"}, {"first", "two"}, {"later", "do"}}, true},
		{[]Ref{{"first", "one"}, {"later", "do"}}, false},
	} {
		current, err := document, error(nil)
		for _, ref := range check.refs {
			if err = admits(current, role, ref); err != nil {
				break
			}
			if current, err = advancePlan(current, ref.Item, ref.Step, false); err != nil {
				t.Fatal(err)
			}
		}
		if admitted := err == nil; admitted != check.admitted {
			t.Errorf("landing %v: admitted=%v (%v), want %v", check.refs, admitted, err, check.admitted)
		}
	}
}
