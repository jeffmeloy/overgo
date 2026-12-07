package landing

import (
	"bytes"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestTestEventLoggerStreamsTopLevelTests(t *testing.T) {
	var out bytes.Buffer
	logger := &testEventLogger{lane: "models", log: &out}
	lines := strings.Join([]string{
		`{"Action":"run","Package":"overgo/cmd/recipe","Test":"TestFractale"}`,
		`{"Action":"run","Package":"overgo/cmd/recipe","Test":"TestFractale/sub"}`,
		`{"Action":"output","Package":"overgo/cmd/recipe","Test":"TestFractale","Output":"hello\n"}`,
		`{"Action":"pass","Package":"overgo/cmd/recipe","Test":"TestFractale/sub","Elapsed":0.5}`,
		`{"Action":"pass","Package":"overgo/cmd/recipe","Test":"TestFractale","Elapsed":3.42}`,
		`{"Action":"fail","Package":"overgo/cmd/recipe","Test":"TestBroken","Elapsed":1.2}`,
		"",
	}, "\n")
	if _, err := logger.Write([]byte(lines)); err != nil {
		t.Fatal(err)
	}
	want := strings.Join([]string{
		"land: models: run overgo/cmd/recipe TestFractale",
		"land: models: pass overgo/cmd/recipe TestFractale (3.4s)",
		"land: models: fail overgo/cmd/recipe TestBroken (1.2s)",
		"",
	}, "\n")
	if out.String() != want {
		t.Fatalf("streamed log =\n%s\nwant:\n%s", out.String(), want)
	}
}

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
	testcheck.Must(RecordRefusal(root, Classify("row/do", "gate: land: lanes: lane models: failed tests/packages: overgo/internal/inference: TestSlow, overgo/internal/inference")))(t)
	refused := lastRefusedPackages(root, "row/do")
	gotRetry := orderFailFastPackages(pkgs, pkgTests, []string{"internal/inference/runner_generation.go", "internal/server/generation_store_workspace_model_test.go"}, refused)
	wantRetry := []string{"./internal/inference", "./internal/server", "./internal/modelcli", "./cmd/recipe", "./cmd/evaluate"}
	if !slices.Equal(gotRetry, wantRetry) {
		t.Fatalf("orderFailFastPackages retry = %v, want %v (refused=%v)", gotRetry, wantRetry, refused)
	}
}
