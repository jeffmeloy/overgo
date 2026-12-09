//go:build modeltest

package densecausal

import (
	"testing"
)

func TestRealQwen2ArtifactTrainingStepDecreasesLoss(t *testing.T) {
	runRealArtifactStep(t, "Qwen2.5-0.5B")
}
