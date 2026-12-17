//go:build !modeltest

package main

import (
	"os"
	"testing"

	"overgo/internal/overgodbtest"
	"overgo/internal/suitetest"
)

// TestMain holds the suite to reading its own package (suitetest.OwnReads) and the committed records its tests
// judge: the compatibility manifest, the README's served models, the verification and image-video records (every pinned media document, TestMediaDocumentsKeepTheirPins), the
// fixtures the validations read, the E4B protocol input and its media, and the absent compatibility and parity
// commands checked by TestCompatibilityCommandIsGone and TestParitySubcommandsReplaceTheirCommands. The model tests (modeltest)
// end as go test ends them: each runs in a lane with -count=1, which keeps no pass, and TestMain would join what each
// is recorded executing.
func TestMain(m *testing.M) {
	os.Exit(suitetest.OwnReads(overgodbtest.MainDataRoot(m), "compatibility.json", "README.md", "docs/verification/", "docs/image_video_assertions.json",
		"docs/image_video_baseline.json", "docs/image_video_capacity.json", "docs/image_video_composition.json",
		"docs/image_video_conditioned_videos.json", "docs/image_video_costs.json", "docs/image_video_inventory.json",
		"docs/image_video_latent_images.json", "docs/image_video_lifecycle.json", "docs/image_video_memory.json",
		"docs/image_video_merged.json", "docs/image_video_processing.json", "docs/image_video_protocol.json",
		"docs/image_video_resources.json", "docs/image_video_routed_images.json", "docs/image_video_shared_components.json",
		"docs/image_video_transfers.json", "docs/image_video_validation.json", "fixtures/validate/", "fixtures/moss/training-pictures/", "fixtures/e4b_multimodal_golden.json", "fixtures/e4b_protocol/",
		"fixtures/sensenova/generation_oracle_256.json", "fixtures/sensenova/edit_oracle_v3_256.json",
		"fixtures/qwen35_4b_serving_golden.json", "cmd/compatibility", "cmd/sensenovaparity", "cmd/vqaparity"))
}
