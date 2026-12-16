package main

import (
	"testing"

	"overgo/internal/plan"
)

// TestBrowserVerifyOutsideLane pins the rule a verify must satisfy: a page acceptance and a model journey are named only
// with the switch their lanes run them under, by go test, as the lanes run them (SQA-689: the page acceptances had a
// runner of their own, cmd/webui-lane, whose runs kept no pass).
func TestBrowserVerifyOutsideLane(t *testing.T) {
	t.Parallel()
	for command, outside := range map[string]bool{
		"go test ./internal/server -run '^TestWebUIBrowserFirstRun$' -count=1":                        true,
		"OVERGO_WEBUI_LANE=1 go test ./internal/server -run '^TestWebUIBrowserFirstRun$' -count=1":    false,
		"go test ./internal/server -run '^TestIdleShellAnswersWhileNothingServes$' -count=1":          false,
		"go run ./cmd/webui-lane -run '^TestWebUIBrowserAcceptance$'":                                 true,
		"go test ./internal/server -run '^TestModelJourneyFirstRun$' -count=1":                        true,
		"OVERGO_MODEL_JOURNEY=1 go test ./internal/server -run '^TestModelJourneyFirstRun$' -count=1": false,
	} {
		if err := plan.ValidateVerify(command); (err != nil) != outside {
			t.Fatalf("%q outside the lane = %v, want %v", command, !outside, outside)
		}
	}
}
