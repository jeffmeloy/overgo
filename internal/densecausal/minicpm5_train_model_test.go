//go:build modeltest

package densecausal

import (
	"testing"
)

func TestRealMiniCPM5ArtifactTrainingStepDecreasesLoss(t *testing.T) {
	// First untied artifact on the ladder (tie_word_embeddings=false,
	// head_dim 128 != hidden/heads 96, sharded-index checkpoint).
	runRealArtifactStep(t, "MiniCPM5-1B")
}
