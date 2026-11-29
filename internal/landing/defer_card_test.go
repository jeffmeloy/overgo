package landing

import (
	"slices"
	"testing"
)

// TestACheckoutThatPutsTheCardOffRunsNoCardLane holds a checkout that puts the card off (DeferCardEnvironment, the
// owner's direction of 2026-11-25): of the lanes a change reached, those that use the card are left out and each is
// named among the skipped with why, and those that need none stay; of the repository's own lanes none that opts into
// the card stays; and the setting reads as set only at 1.
func TestACheckoutThatPutsTheCardOffRunsNoCardLane(t *testing.T) {
	reached := []lane{{name: "device"}, {name: "webui", hostOnly: true}, {name: "cuda", environment: []string{cudaTestEnvironment}}}
	kept, skipped := withoutCard(reached, []string{"other"})
	if len(kept) != 1 || kept[0].name != "webui" {
		t.Fatalf("the lanes kept are %+v; want the web UI lane alone", kept)
	}
	if want := []string{"other", "device (put off with the card)", "cuda (put off with the card)"}; !slices.Equal(skipped, want) {
		t.Fatalf("the lanes skipped read %q; want %q", skipped, want)
	}
	own, _ := withoutCard(lanes, nil)
	for _, candidate := range own {
		if !candidate.hostOnly || OnCard(candidate.environment) {
			t.Errorf("the lane %s stays in a checkout that puts the card off, and it is not a host lane", candidate.name)
		}
	}
	if len(own) == 0 {
		t.Fatal("no lane stays in a checkout that puts the card off; want the lanes that need no card")
	}
	// The setting is set here and never assumed: a commit's tools run with what the checkout's configuration sets, and
	// in a checkout that puts the card off this test's own process has it at 1.
	t.Setenv(DeferCardEnvironment, "")
	if CardDeferred() {
		t.Fatal("a process with the setting empty reads as putting the card off")
	}
	t.Setenv(DeferCardEnvironment, "1")
	if !CardDeferred() {
		t.Fatal("a process with the setting at 1 does not read as putting the card off")
	}
}

// TestARuleOverTheTestFilesFailsBeforeTheQueue holds the stage that runs ahead of the machine's test turn to running
// the rule internal/testutil's test holds over other suites' test files: a browser test that ran serially without
// saying why was refused by that rule only in the test stage, after its commit had run eight stages and waited for the
// turn (2026-11-25, page-baseline/load).
func TestARuleOverTheTestFilesFailsBeforeTheQueue(t *testing.T) {
	t.Parallel()
	for _, held := range []string{"./internal/testutil", "./internal/webuilane"} {
		if !slices.Contains(invariantPackages, held) {
			t.Fatalf("the invariant packages are %q; want %s among them", invariantPackages, held)
		}
	}
}
