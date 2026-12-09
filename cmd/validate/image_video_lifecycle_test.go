package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

const imageVideoLifecycleSHA256 = "3c61e885b7c979140ffdcb8956e26836d9223cfd4dc3779ef8d137cc1e718159"

type mediaLifecycleCheck struct {
	Name     string      `json:"name"`
	Evidence artifact.ID `json:"evidence"`
	Protocol artifact.ID `json:"protocol"`
	Command  string      `json:"command"`
	Required []string    `json:"required_tests"`
	Scope    string      `json:"scope"`
}

// mediaSourceChange is one source file of the lifecycle bundle's patch, by the
// hashes of its bytes before and after and the reason it changed.
type mediaSourceChange struct {
	Before string `json:"before_sha256"`
	After  string `json:"after_sha256"`
	Reason string `json:"reason"`
}

type mediaLifecycleBundle struct {
	SurfaceReview artifact.ID                  `json:"source_size_review"`
	Version       uint16                       `json:"version"`
	Source        string                       `json:"source_base"`
	Protocol      artifact.ID                  `json:"protocol"`
	Patch         artifact.ID                  `json:"source_patch"`
	Changes       map[string]mediaSourceChange `json:"source_changes"`
	Checks        []mediaLifecycleCheck        `json:"checks"`
	Failed        []artifact.ID                `json:"failed_attempts"`
	Harnesses     map[string]artifact.ID       `json:"test_sources"`
	Scope         string                       `json:"scope"`
}

func readMediaLifecycleBundle(root string) (mediaLifecycleBundle, error) {
	var bundle mediaLifecycleBundle
	raw, err := os.ReadFile(filepath.Join(root, "docs/image_video_lifecycle.json"))
	if err != nil {
		return bundle, err
	}
	if err := checkMediaProtocolIdentity(raw, imageVideoLifecycleSHA256); err != nil {
		return bundle, err
	}
	err = json.Unmarshal(raw, &bundle)
	return bundle, err
}

func TestImageVideoLifecycleRejectsChangedEvidence(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	raw := testcheck.Must(os.ReadFile(filepath.Join(root, "docs/image_video_lifecycle.json")))(t)
	for _, field := range []string{"source_base", "source_changes", "source_patch", "protocol", "checks", "failed_attempts", "test_sources", "source_size_review"} {
		t.Run(field, func(t *testing.T) {
			var changed map[string]any
			testcheck.NoError(t, json.Unmarshal(raw, &changed))
			delete(changed, field)
			data := testcheck.Must(json.Marshal(changed))(t)
			if err := checkMediaProtocolIdentity(data, imageVideoLifecycleSHA256); err == nil {
				t.Fatal("accepted missing lifecycle evidence", field)
			}
		})
	}
}
