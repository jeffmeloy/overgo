package parity

import (
	"encoding/json"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// The timing inputs stay separate from the output oracle. The spec-bench
// defaults are those of 93e73f6. The report does not include its command
// line. A timing comparison must identify any unmatched settings.
func TestGlimmerForgeWorkloads(t *testing.T) {
	t.Parallel()
	data := testcheck.Must(fixtureBytes(filepath.Join("testdata", "glimmer_forge.json"),
		"0900c4ed0821764564bb216445ee9c0b510eaf59359599c8fc88b760b8b8b540"))(t)
	var workloads struct {
		Model   string `json:"model_sha256"`
		Drafter string `json:"drafter_sha256"`
		Spec    struct {
			Tokenizer string
			Prompts   []struct {
				Asset, SHA256 string
				IDs           []uint32 `json:"token_ids"`
			}
		} `json:"spec_bench"`
	}
	testcheck.NoError(t, json.Unmarshal(data, &workloads))
	var pins []struct {
		Releases []struct {
			Name               string
			Shards             []struct{ SHA256 string }
			Drafter, Projector struct{ SHA256 string }
		}
	}
	testcheck.NoError(t, jsonfile.Decode("../model/pinned_recipes.json", &pins))
	host := readGlimmerHost(t)
	matched := false
	for _, family := range pins {
		for _, release := range family.Releases {
			if release.Name == "muse-glimmer" {
				matched = len(release.Shards) == 1 && release.Shards[0].SHA256 == workloads.Model && release.Drafter.SHA256 == workloads.Drafter &&
					release.Projector.SHA256 == host.Projector && host.Model == workloads.Model && host.Drafter == workloads.Drafter &&
					host.Revision == workloads.Spec.Tokenizer
			}
		}
	}
	if !matched || len(workloads.Spec.Prompts) != 2 {
		t.Fatal("spec-bench needs both prompts and the pinned main and draft vocabularies")
	}
	for _, p := range workloads.Spec.Prompts {
		if !filepath.IsLocal(p.Asset) || !artifact.ValidHexDigest(p.SHA256) || len(p.IDs) < 2 || p.IDs[0] != 200000 || slices.Contains(p.IDs[1:], p.IDs[0]) {
			t.Errorf("invalid prompt or BOS in %s", p.Asset)
		}
	}
}
