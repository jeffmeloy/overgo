package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/authoritylock"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

func TestPlanMutationRefusesSharedGateLock(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	document := mutationPlan(t, "before")
	path := saveMutationPlan(t, root, document)
	before, err := os.ReadFile(path)
	testcheck.NoError(t, err)
	lock := testcheck.Must(authoritylock.Acquire(root))(t)
	defer lock.Close()
	called := false
	err = withPlanMutation(root, func(plan.Plan) error {
		called = true
		return nil
	})
	if err == nil || !strings.Contains(err.Error(), "mutation is active") || called {
		t.Fatalf("locked plan mutation = (called=%t, err=%v)", called, err)
	}
	after := testcheck.Must(os.ReadFile(path))(t)
	if string(after) != string(before) {
		t.Fatal("refused plan mutation changed plan bytes")
	}
}

func TestPlanMutationReloadsAfterAcquiringAuthority(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	stale := mutationPlan(t, "stale")
	current := mutationPlan(t, "current")
	saveMutationPlan(t, root, current)
	seen := ""
	testcheck.NoError(t, withPlanMutation(root, func(document plan.Plan) error {
		seen = document.Items[0].Title
		return nil
	}))
	if seen != "current" || stale.Items[0].Title != "stale" {
		t.Fatalf("mutation saw %q from stale snapshot %+v", seen, stale.Items[0])
	}
	if err := withPlanMutation(root, nil); err == nil {
		t.Fatal("nil mutation callback was accepted")
	}
}

// TestSetVerifyReleasesAuthorityBeforeChecking lets another writer publish
// during the check, as a lane must do before it gives up its card turn.
func TestSetVerifyReleasesAuthorityBeforeChecking(t *testing.T) {
	root := initializePlanTestRepository(t, mutationPlan(t, "before"))
	t.Setenv("PLAN_WRITER", testcheck.Must(os.Executable())(t))
	const check = `"$PLAN_WRITER" -note -reason published row/do && false`
	out, err := planCommand(t, root, "-setverify", "-vcmd", check, "row", "do")
	step := editedPlan(t, root).Items[0].Steps[0]
	if err == nil || !strings.Contains(out, "FAILED") || step.Verify != check || !strings.Contains(step.Rationale, "published") {
		t.Fatalf("expected a saved check, concurrent publication and failed verdict, got %+v, %v\n%s", step, err, out)
	}
}

func saveMutationPlan(t *testing.T, root string, document plan.Plan) string {
	t.Helper()
	path := filepath.Join(root, filepath.FromSlash(plan.Path))
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o700))
	testcheck.NoError(t, plan.Save(path, document))
	return path
}

func mutationPlan(t *testing.T, title string) plan.Plan {
	t.Helper()
	return plan.Plan{Items: []plan.Item{{
		ID: "row", Title: title,
		Steps: []plan.Step{{ID: "do", Verify: "go test ./cmd/plan"}},
	}}}
}
