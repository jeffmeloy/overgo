//go:build wholetree

package main

import (
	"path/filepath"
	"testing"

	"overgo/internal/inference"
	"overgo/internal/testcheck"
)

// TestGemmaProtocolTokensComeFromItsFixtures builds the frozen Gemma protocol's prompts and forced continuation as
// benchmark -measure-paired builds them on the card, from gemma-4-12B-it's fixtures and the case
// mmlu-pro/default/test/481, and holds them to the digests the protocol freezes, and its control's projections to a
// path the load's switch knows, so the card's measurement starts from the tokens the protocol names.
func TestGemmaProtocolTokensComeFromItsFixtures(t *testing.T) {
	root := testcheck.RepoRoot(t)
	protocol := testcheck.Must(readPairedProtocol(filepath.Join(root, "docs", "verification", "gemma-native-precision.json")))(t)
	prompts, forced, err := pairedFixtureTokens(root, protocol, "gemma-4-12B-it", "mmlu-pro/default/test/481")
	testcheck.NoError(t, err)
	for index, want := range protocol.Prompts {
		if got := pairedTokensDigest(prompts[index]); got != want {
			t.Errorf("prompt %d from the fixtures = %+v, want the protocol's %+v", index, got, want)
		}
	}
	if got := pairedTokensDigest(forced); got != protocol.Forced {
		t.Errorf("the forced continuation from the fixtures = %+v, want the protocol's %+v", got, protocol.Forced)
	}
	if _, err := inference.ParseProjectionPath(protocol.Control.Projections); err != nil {
		t.Fatalf("the protocol's control projections: %v", err)
	}
}
