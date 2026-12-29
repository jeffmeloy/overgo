package plan

import (
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func dependencyFixture() Plan {
	return Plan{
		Campaign: "dependency-fixture",
		Items: []Item{
			{ID: "root", Steps: []Step{{
				ID: "do", Title: "root work", Verify: "exit 0",
			}}},
			{ID: "dependent", Steps: []Step{{
				ID: "do", Title: "dependent work", Verify: "exit 0",
				DependsOn: []string{"root/do"},
			}}},
		},
	}
}

// TestDependencyDispatchSkipsBlocked pins enforcement: a step whose
// dependencies are not done never dispatches, whatever the file order
// says, and dispatches as soon as they are.
func TestDependencyDispatchSkipsBlocked(t *testing.T) {
	t.Parallel()
	document := dependencyFixture()
	document.Items[0], document.Items[1] = document.Items[1], document.Items[0]
	item, _, ok := Current(document)
	if !ok || item.ID != "root" {
		t.Fatalf("dispatch = (%s, %t), want the unblocked root despite file order", item.ID, ok)
	}
	// A landing that completes or retires the root removes it; its absence
	// settles the dependency.
	document.Items = document.Items[:1]
	item, _, ok = Current(document)
	if !ok || item.ID != "dependent" {
		t.Fatalf("dispatch = (%s, %t), want the dependent once its root completed and left", item.ID, ok)
	}
	// A reference to a PRESENT but unfinished sibling step still blocks.
	document.Items[0].Steps = append(document.Items[0].Steps,
		Step{ID: "later", Verify: "go test ./..."})
	document.Items[0].Steps[0].DependsOn = []string{"dependent/later"}
	if item, step, ok := Current(document); !ok || step.ID != "later" {
		t.Fatalf("dispatch = (%s/%s, %t), want the unblocked sibling", item.ID, step.ID, ok)
	}
}

// TestDependencyValidationRefusesCycles pins the load-time contract:
// the dependency graph must be acyclic among PRESENT rows; a reference
// to an absent row remains representable because completion removes rows,
// while dispatch separately requires its completion authority.
func TestDependencyValidationRefusesCycles(t *testing.T) {
	t.Parallel()
	valid := dependencyFixture()
	if err := Validate(valid); err != nil {
		t.Fatalf("valid dependency graph refused: %v", err)
	}
	completed := dependencyFixture()
	completed.Items[1].Steps[0].DependsOn = []string{"ghost/do"}
	if err := Validate(completed); err != nil {
		t.Fatalf("reference to a completed-and-removed row refused: %v", err)
	}
	cyclic := dependencyFixture()
	cyclic.Items[0].Steps[0].DependsOn = []string{"dependent/do"}
	if err := Validate(cyclic); err == nil || !strings.Contains(err.Error(), "cycle") {
		t.Fatalf("dependency cycle accepted: %v", err)
	}
}

func TestDependencyValidationRequiresExactSteps(t *testing.T) {
	t.Parallel()
	for _, reference := range []string{"root", "/do", "root/", "root/do/extra", " root/do", "root/ do", "root\\do"} {
		document := dependencyFixture()
		document.Items[1].Steps[0].DependsOn = []string{reference}
		if err := Validate(document); err == nil || !strings.Contains(err.Error(), "exact item/step") {
			t.Errorf("depends_on %q error = %v, want exact-step refusal", reference, err)
		}
	}
	completed := dependencyFixture()
	completed.Items[1].Steps[0].DependsOn = []string{"completed/do", "root/completed-step"}
	if err := Validate(completed); err != nil {
		t.Fatalf("exact pruned step refused: %v", err)
	}
	for _, mutate := range []func(*Plan){
		func(document *Plan) { document.Items[0].ID = "root/item" },
		func(document *Plan) { document.Items[0].Steps[0].ID = "bad step" },
	} {
		document := dependencyFixture()
		mutate(&document)
		if err := Validate(document); err == nil || !strings.Contains(err.Error(), "invalid") {
			t.Errorf("malformed plan identity accepted: %v", err)
		}
	}
}

// TestDependencySameItemEdges pins the same-item contract: a step may depend
// on a sibling step, but never on itself, and mutually dependent siblings are
// a cycle.
func TestDependencySameItemEdges(t *testing.T) {
	t.Parallel()
	sibling := dependencyFixture()
	sibling.Items[0].Steps = append(sibling.Items[0].Steps, Step{
		ID: "verify", Title: "verify root", Verify: "exit 0",
		DependsOn: []string{"root/do"},
	})
	if err := Validate(sibling); err != nil {
		t.Fatalf("sibling step dependency refused: %v", err)
	}
	self := dependencyFixture()
	self.Items[0].Steps[0].DependsOn = []string{"root/do"}
	if err := Validate(self); err == nil || !strings.Contains(err.Error(), "itself") {
		t.Fatalf("self step dependency accepted: %v", err)
	}
	mutual := dependencyFixture()
	mutual.Items[1].Steps[0].DependsOn = nil
	mutual.Items[0].Steps = []Step{
		{ID: "a", Title: "a", Verify: "exit 0", DependsOn: []string{"root/b"}},
		{ID: "b", Title: "b", Verify: "exit 0", DependsOn: []string{"root/a"}},
	}
	if err := Validate(mutual); err == nil || !strings.Contains(err.Error(), "cycle") {
		t.Fatalf("mutually dependent siblings accepted: %v", err)
	}
}

// A trial can complete without proving the result the next step needs.
func TestDependencyTrialOutcome(t *testing.T) {
	t.Parallel()
	d := dependencyFixture()
	d.Items[0].Steps[0].RequiresWin = true
	d.Items[0].Steps = append(d.Items[0].Steps, Step{ID: "sibling", Verify: "true", DependsOn: []string{"root/do"}})
	d.Items = append(d.Items, Item{ID: "other", Steps: []Step{{ID: "do", Verify: "true"}}})
	for _, result := range []string{"", "tie"} {
		if _, err := Advance(d, "root", "do", result); err == nil {
			t.Errorf("accepted result %q", result)
		}
	}
	for _, result := range []string{"negative", "stop"} {
		next, err := Advance(d, "root", "do", result)
		testcheck.NoError(t, err)
		ready, err := ReadyFrontier(next)
		if result == "negative" {
			if err != nil || len(ready) != 1 || ready[0].String() != "other/do" || len(next.Retired) != 3 {
				t.Fatalf("negative frontier: %v, %v, retired %v", ready, err, next.Retired)
			}
		} else if err != nil || len(ready) != 2 || ready[0].String() != "root/do" || ready[1].String() != "other/do" {
			t.Fatalf("%s frontier: %v, %v", result, ready, err)
		}
		if _, err := Advance(next, "dependent", "do", ""); err == nil {
			t.Errorf("%s allowed dependent in the same batch", result)
		}
	}
	// A qualification cannot silently dispose of a filed scorecard loss.
	protected := dependencyFixture()
	protected.Items[0].Steps[0].RequiresWin = true
	protected.Items[1].Steps[0].Verify = "go run ./cmd/validate -scorecard -gap scorecard-regressed-dbb460b2b672d2ab -target 5"
	if _, err := Advance(protected, "root", "do", "negative"); err == nil || !strings.Contains(err.Error(), "gap still open") {
		t.Fatalf("a failed trial dropped a scorecard gap: %v", err)
	}
	won, err := Advance(d, "root", "do", "positive")
	testcheck.NoError(t, err)
	ready, err := ReadyFrontier(won)
	if err != nil || len(ready) != 3 || ready[0].String() != "root/sibling" || ready[1].String() != "dependent/do" {
		t.Fatalf("positive frontier: %v, %v", ready, err)
	}
}
