package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// Each media document is frozen by the digest of its canonical JSON: whitespace does not alter identity; changing a
// judge, case, reference or criterion does, and a correction of a document's text re-pins its digest in the same
// change. Every pin lives here and TestMediaDocumentsKeepTheirPins holds each one where the gate runs: a pin checked
// only by a modeltest-tagged test went stale when runtime-types-apart (d5cd4ea8b) corrected the resource protocol's
// type names, and stood stale until a whole lanes run met it.
const (
	// The criteria and retained requests, frozen before implementation changes.
	imageVideoProtocolSHA256 = "cc9d4851180760a931b9fa79418dac7f7f74dff99d8feb6595cf84f7e243008e"
	// The resource criteria, fixed while later steps collect measurements.
	imageVideoResourceProtocolSHA256 = "033506ac842b5eb764da1558f27f23ed442a928ffb1c838a71dc0dfbcf4c10dc"
	// The completed acquisition, frozen before the decoder migration.
	imageVideoBaselineSHA256 = "d652708aa03884476c4cdc8a7e37d56780394bc001db90eeb5150397a5a0e124"
	// The historical declaration, kept without activating retired task kinds.
	imageVideoInventorySHA256 = "6e9a3eed18b36574393ef1264d64adbff9b94fae5b34c0f9117a17d37e88e205"
	// Filled from the retained comparison only after all declared acquisitions.
	imageVideoTransferSHA256         = "331e33f5a9c6c72afe576eae8ac138deeb3c297ce423a0273404cf92a083f3b0"
	imageVideoCapacitySHA256         = "517a6f7db31f78634eae6a71ca61ff00daa48f1c62b1cac285cc47509b42f27f"
	imageVideoCompositionSHA256      = "6974a8c383d7a64cc0a02d79b41d2303ccea7760e0fa097572e013209e26461a"
	imageVideoConditionedSHA256      = "35dfb03e6fc433e4c3b04ddbedcc85cfe46e4513d21f4e0e1dc74e81c3086589"
	imageVideoCostProfileSHA256      = "b3a88897bf8afe8aa1dbb9225c2fba4c87335f975aefa1f837e8e3d51433b2ef"
	imageVideoLatentImagesSHA256     = "8d600c3ab06f7531bef85d5d45a077e079efb8e31f550b7081f6db3268a4a77f"
	imageVideoLifecycleSHA256        = "3c61e885b7c979140ffdcb8956e26836d9223cfd4dc3779ef8d137cc1e718159"
	imageVideoMemorySHA256           = "5c62c46d0f730731a5f1bf199491da557fe3b5295891188a429381fb060006f6"
	imageVideoMergedSHA256           = "f6073ad6651b6c1cb705cf249ac9b0b69e8e8f110a60fd1922ba27eab85cb373"
	imageVideoProcessingSHA256       = "d0bd66db0cf42b56093f12d55c2423bcdf57bfb0c5e84025d623a5a927a52b02"
	imageVideoRoutedImagesSHA256     = "3703f6ab9ad58b847dab9d0adf0e348e5aeb37f9aea1940b29e5e71ca3d498f9"
	imageVideoSharedComponentsSHA256 = "dfbcd24816c86297a5cd2afb7a8a112e669b24365a176d2284c3d643a0b2472c"
)

// mediaDocumentPins names the document each pin freezes.
var mediaDocumentPins = map[string]string{
	"docs/image_video_protocol.json":           imageVideoProtocolSHA256,
	"docs/image_video_resources.json":          imageVideoResourceProtocolSHA256,
	"docs/image_video_baseline.json":           imageVideoBaselineSHA256,
	"docs/image_video_inventory.json":          imageVideoInventorySHA256,
	"docs/image_video_transfers.json":          imageVideoTransferSHA256,
	"docs/image_video_capacity.json":           imageVideoCapacitySHA256,
	"docs/image_video_composition.json":        imageVideoCompositionSHA256,
	"docs/image_video_conditioned_videos.json": imageVideoConditionedSHA256,
	"docs/image_video_costs.json":              imageVideoCostProfileSHA256,
	"docs/image_video_latent_images.json":      imageVideoLatentImagesSHA256,
	"docs/image_video_lifecycle.json":          imageVideoLifecycleSHA256,
	"docs/image_video_memory.json":             imageVideoMemorySHA256,
	"docs/image_video_merged.json":             imageVideoMergedSHA256,
	"docs/image_video_processing.json":         imageVideoProcessingSHA256,
	"docs/image_video_routed_images.json":      imageVideoRoutedImagesSHA256,
	"docs/image_video_shared_components.json":  imageVideoSharedComponentsSHA256,
}

func TestMediaDocumentsKeepTheirPins(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	for path, digest := range mediaDocumentPins {
		data := testcheck.Must(os.ReadFile(filepath.Join(root, path)))(t)
		if err := checkMediaProtocolIdentity(data, digest); err != nil {
			t.Errorf("%s: %v", path, err)
		}
	}
}

func checkMediaProtocolIdentity(data []byte, digest string) error {
	var value any
	if err := json.Unmarshal(data, &value); err != nil {
		return err
	}
	canonical, err := json.Marshal(value)
	if err != nil {
		return err
	}
	if fmt.Sprintf("%x", sha256.Sum256(canonical)) != digest {
		return fmt.Errorf("media protocol: frozen inputs, references, or criteria changed: measured %x", sha256.Sum256(canonical))
	}
	return nil
}
