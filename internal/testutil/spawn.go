package testutil

import (
	"testing"

	"overgo/internal/envsetting"
)

// SpawnsTheTree says t builds or runs the tree's own code in a child process (go run, go build or go test of another
// package): it reads the identity of the tree's commands the gate gives its tests (envsetting.CommandsIdentity), so go
// test's cache keys t's pass on the code the child builds, which it does not otherwise see.
func SpawnsTheTree(t testing.TB) {
	t.Helper()
	_ = envsetting.Neutral(envsetting.CommandsIdentity, "keys a test that builds the tree's commands on their code, which go test's cache does not see")
}
