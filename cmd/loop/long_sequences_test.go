package main

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/testcheck"
)

// TestChecksRunTheLongSequences holds the cycle's models lane discovery to
// picking up internal/overgodb's integration-tagged long store lifecycles
// automatically under CycleTags without a hand-kept sequences lane (SQA-631).
func TestChecksRunTheLongSequences(t *testing.T) {
	t.Parallel()
	source := testcheck.Must(os.ReadFile(filepath.Join("..", "..", "internal", "overgodb", "long_sequences_test.go")))(t)
	if !strings.Contains(string(source), "//go:build integration") || !strings.Contains(string(source), "func TestLongStoreLifecycles(") {
		t.Fatal("the store's long lifecycles are not a test the cycle's tags alone compile")
	}
	fixture := t.TempDir()
	dst := filepath.Join(fixture, "internal", "overgodb", "long_sequences_test.go")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(dst), 0o755))
	testcheck.NoError(t, os.WriteFile(dst, source, 0o600))
	lanes := landing.RetestLanes(fixture, fixture)
	at := slices.IndexFunc(lanes, func(lane landing.CycleLane) bool {
		return (lane.Name == "models" || lane.Name == "models-host") && slices.Contains(lane.Arguments, "./internal/overgodb")
	})
	if at < 0 {
		t.Fatal("no lane of the cycle discovers internal/overgodb's long lifecycles")
	}
	arguments := lanes[at].Arguments
	if tags := slices.Index(arguments, "-tags"); tags < 0 || tags+1 >= len(arguments) || arguments[tags+1] != landing.CycleTags {
		t.Fatalf("the lane runs %v, want it under the cycle's tags %s", arguments, landing.CycleTags)
	}
}
