package landing

import (
	"context"
	"errors"
	"strings"
	"testing"

	"overgo/internal/envsetting"
	"overgo/internal/testcheck"
)

// TestVerifyHoldsOneTurnForCUDAOnly checks the turn inherited by each test
// process, including the host invocation after the CUDA check and a refusal.
func TestVerifyHoldsOneTurnForCUDAOnly(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	name := testcheck.MachineName("verify-cuda")
	ctx := atLaneTurn(t.Context(), name)
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "turn_test.go", `package fixture
import ("os"; "strings"; "testing")
func check(t *testing.T, want bool) {
	held := os.Getenv("`+envsetting.TurnEnvironment+`")
	if strings.Contains(held, "`+name+`") != want { t.Fatalf("held %q, want turn %t", held, want) }
}
func TestHost(t *testing.T) { check(t, false) }
func TestFirst(t *testing.T) { check(t, true) }
func TestSecond(t *testing.T) { check(t, true) }
func TestFailure(t *testing.T) { check(t, true); t.Fatal("device failed") }
`)
	const host = "go test -count=1 . -run '^TestHost$'"
	const device = "go test -tags=cudatest -count=1 . -run '^(TestFirst|TestSecond)$'"
	const model = "go test -tags=modeltest -count=1 . -run '^TestFirst$'"
	const alternate = "go test --tags=cudatest -count=1 . -run '^TestSecond$'"
	const failed = "go test -tags cudatest -count=1 . -run '^TestFailure$'"
	outer := atLaneTurn(t.Context(), testcheck.MachineName("verify-outer"))
	err := HoldLaneTurn(outer, "parent", func() error {
		_, err := ExecuteCheck(ctx, root, strings.Join([]string{host, device, model, alternate, host}, " && "), nil, nil, nil)
		return err
	})
	testcheck.NoError(t, err)
	if _, err := ExecuteCheck(ctx, root, failed, nil, nil, nil); err == nil || !strings.Contains(err.Error(), "device failed") {
		t.Fatalf("failed CUDA verification returned %v", err)
	}
	if strings.Contains(uncachedHeldTurns(), name) {
		t.Fatal("failed verification kept its turn")
	}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := ExecuteCheck(canceled, root, device, nil, nil, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled verification returned %v", err)
	}
}
