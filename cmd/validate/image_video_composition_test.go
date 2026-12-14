package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

func TestImageVideoCompositionRejectsChangedEvidence(t *testing.T) {
	t.Parallel()
	path := filepath.Join(testcheck.RepoRoot(t), "docs/image_video_composition.json")
	raw := testcheck.Must(os.ReadFile(path))(t)
	for _, field := range []string{"cells", "components", "retained_run", "native_acquisition"} {
		t.Run(field, func(t *testing.T) {
			var changed map[string]any
			testcheck.NoError(t, json.Unmarshal(raw, &changed))
			delete(changed, field)
			data := testcheck.Must(json.Marshal(changed))(t)
			if err := checkMediaProtocolIdentity(data, imageVideoCompositionSHA256); err == nil {
				t.Fatal("composition evidence omission accepted")
			}
		})
	}
}
