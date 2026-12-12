package landing

import (
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

func TestOrderFailFastPackages(t *testing.T) {
	t.Parallel()
	pkgs := []string{"./cmd/evaluate", "./cmd/recipe", "./internal/inference", "./internal/modelcli", "./internal/server"}
	pkgTests := map[string][]string{
		"./cmd/evaluate":       make([]string, 21),
		"./cmd/recipe":         make([]string, 1),
		"./internal/inference": make([]string, 30),
		"./internal/modelcli":  make([]string, 1),
		"./internal/server":    make([]string, 4),
	}
	got := orderFailFastPackages(pkgs, pkgTests, []string{"internal/inference/runner_generation.go", "internal/server/generation_store_workspace_model_test.go"}, nil)
	want := []string{"./internal/server", "./internal/inference", "./internal/modelcli", "./cmd/recipe", "./cmd/evaluate"}
	if !slices.Equal(got, want) {
		t.Fatalf("orderFailFastPackages = %v, want %v", got, want)
	}
	root := t.TempDir()
	testcheck.Must(RecordRefusal(t.Context(), trunkAt(t, root), Classify("row/do", "gate: land: lanes: lane models: failed tests/packages: overgo/internal/inference: TestSlow, overgo/internal/inference")))(t)
	refused := testcheck.Must(lastRefusedPackages(trunkAt(t, root), "row/do"))(t)
	gotRetry := orderFailFastPackages(pkgs, pkgTests, []string{"internal/inference/runner_generation.go", "internal/server/generation_store_workspace_model_test.go"}, refused)
	wantRetry := []string{"./internal/inference", "./internal/server", "./internal/modelcli", "./cmd/recipe", "./cmd/evaluate"}
	if !slices.Equal(gotRetry, wantRetry) {
		t.Fatalf("orderFailFastPackages retry = %v, want %v (refused=%v)", gotRetry, wantRetry, refused)
	}
}
