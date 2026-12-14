//go:build modeltest

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modeltest"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// imageVideoAcquiredResourceProtocolSHA256 is the identity of the resource protocol the cost profile was acquired under.
//   - a record of an acquisition names the protocol it was acquired under, and a later correction of the protocol's text never moves it
const imageVideoAcquiredResourceProtocolSHA256 = "2e7b7bfb8e8d308a498ea5b54572b0dedf3dccfa9ec12731f31758775cc7cc02"

type mediaCostPipeline struct {
	Model         artifact.ID   `json:"model"`
	Task          recipe.Task   `json:"task"`
	Recipe        artifact.ID   `json:"recipe"`
	Nodes         []recipe.Node `json:"nodes"`
	RuntimeOwner  string        `json:"runtime_owner"`
	Preparation   string        `json:"preparation"`
	Integration   string        `json:"integration"`
	Decode        string        `json:"decode"`
	Publication   string        `json:"publication"`
	ResourceScope string        `json:"resource_scope"`
}
type mediaCostProfile struct {
	Version   uint16              `json:"version"`
	Census    artifact.ID         `json:"inventory_census"`
	Source    string              `json:"baseline_source"`
	Quality   string              `json:"quality_protocol_sha256"`
	Resources string              `json:"resource_protocol_sha256"`
	Sources   map[string]string   `json:"source_sha256"`
	Pipelines []mediaCostPipeline `json:"pipelines"`
	Wan       struct {
		Scope string `json:"scope"`
	} `json:"derived_wan_boundaries"`
	Candidates []struct {
		ID          string   `json:"id"`
		Owners      []string `json:"owners"`
		Change      string   `json:"change"`
		Effect      string   `json:"effect"`
		Cohort      string   `json:"cohort"`
		Limitations string   `json:"limitations"`
	} `json:"candidates"`
}

func checkMediaCostCoverage(cost mediaCostProfile, inventory imageVideoInventory) error {
	if cost.Version != 1 || cost.Census != inventory.Census || cost.Quality != imageVideoProtocolSHA256 || cost.Resources != imageVideoAcquiredResourceProtocolSHA256 || len(cost.Source) != 40 || len(cost.Pipelines) != len(inventory.Cells) {
		return errors.New("cost profile identity or denominator differs")
	}
	seen := map[artifact.ID]bool{}
	for _, p := range cost.Pipelines {
		if seen[p.Recipe] || !slices.ContainsFunc(inventory.Cells, func(c imageVideoInventoryCell) bool {
			return c.Model == p.Model && c.Task == p.Task && c.Recipe == p.Recipe
		}) {
			return errors.New("cost profile recipe coverage differs")
		}
		seen[p.Recipe] = true
		if p.RuntimeOwner == "" || cost.Sources[p.RuntimeOwner] == "" || p.Preparation == "" || p.Integration == "" || p.Decode == "" || p.Publication == "" || p.ResourceScope == "" || len(p.Nodes) == 0 {
			return errors.New("cost profile omits a stage or source owner")
		}
	}
	seenCandidates := map[string]bool{}
	for _, c := range cost.Candidates {
		if c.ID == "" || seenCandidates[c.ID] || len(c.Owners) == 0 || c.Change == "" || c.Effect == "" || c.Cohort == "" || c.Limitations == "" {
			return errors.New("cost candidate lacks attribution or limitations")
		}
		seenCandidates[c.ID] = true
		for _, owner := range c.Owners {
			if cost.Sources[owner] == "" {
				return errors.New("cost candidate source is unbound")
			}
		}
	}
	if len(seenCandidates) == 0 {
		return errors.New("cost profile has no candidate attribution")
	}
	return nil
}

type wanTransferAccounting struct {
	Profile      artifact.ID
	Geometry     latentvideo.LatentGeometry
	Latent       uint64
	Conditioning uint64
	Shared       uint64
	TwoBranch    uint64
	Avoided      uint64
	Readback     uint64
}

// deriveWanTransferAccounting computes Wan transfer bounds directly from the served profile and
// denoiser config so expectations and served settings share one source of truth and cannot drift.
func deriveWanTransferAccounting(cost mediaCostProfile, profile latentvideo.Profile, config latentvideo.DenoiserConfig) (wanTransferAccounting, error) {
	if cost.Wan.Scope == "" {
		return wanTransferAccounting{}, errors.New("cost profile omits derived_wan_boundaries.scope")
	}
	if !profile.ID.Valid() || profile.Generation.Steps <= 0 {
		return wanTransferAccounting{}, errors.New("served Wan profile lacks valid identity or positive steps")
	}
	request := profile.Generation
	geometry, err := config.CompileLatentGeometry(request.Frames, request.Width, request.Height)
	if err != nil {
		return wanTransferAccounting{}, err
	}
	latent, err := tensor.MustShape(uint64(geometry.Elements())).Bytes(dtype.F32)
	if err != nil {
		return wanTransferAccounting{}, err
	}
	conditioning, err := tensor.MustShape(uint64(media.PairedShiftScaleGateWidth(config.Dim) + config.Dim)).Bytes(dtype.F32)
	if err != nil {
		return wanTransferAccounting{}, err
	}
	shared := latent + conditioning
	return wanTransferAccounting{
		Profile:      profile.ID,
		Geometry:     geometry,
		Latent:       latent,
		Conditioning: conditioning,
		Shared:       shared,
		TwoBranch:    shared * tensor.PairedExtent,
		Avoided:      shared * uint64(request.Steps),
		Readback:     latent * tensor.PairedExtent * uint64(request.Steps),
	}, nil
}

// TestImageVideoCostAttributionAcceptance holds the image/video cost profile (docs/image_video_costs.json) to its
// identity and to the inventory's denominator, each pipeline attributed and each candidate bound to a source it names,
// the profile refusing a missing stage, a duplicated or omitted cell or a changed quality protocol, and each source it
// names to the bytes Git holds for it at the baseline it names. It derives the Wan transfers the profile's boundaries
// scope from the served Wan profile and denoiser config, which it reads from the model's directory, found where the
// store registered it (modeltest.Directory), so it runs under modeltest.
func TestImageVideoCostAttributionAcceptance(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	var cost mediaCostProfile
	data := testcheck.Must(os.ReadFile(filepath.Join(root, "docs/image_video_costs.json")))(t)
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(root, "docs/image_video_costs.json"), &cost))
	var inventory imageVideoInventory
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(root, "docs/image_video_inventory.json"), &inventory))
	testcheck.NoError(t, checkMediaCostCoverage(cost, inventory))
	for path, digest := range cost.Sources {
		var output bytes.Buffer
		receipt, err := processcontrol.Run(t.Context(), processcontrol.Command{Path: "git", Args: []string{"show", cost.Source + ":" + path}, Dir: root, Env: gitauthority.ReaderEnvironment(), Stdout: &output})
		if err != nil || receipt.ExitCode != 0 || fmt.Sprintf("%x", sha256.Sum256(output.Bytes())) != digest {
			t.Fatalf("source identity differs: %s: %v", path, err)
		}
	}
	directory := modeltest.Directory(t, "Wan2.1-T2V-1.3B")
	profile := testcheck.Must(latentvideo.ResolveProfile(directory))(t)
	config := testcheck.Must(latentvideo.LoadDenoiserConfig(directory, profile.Policy))(t)
	wan := testcheck.Must(deriveWanTransferAccounting(cost, profile, config))(t)
	for _, defect := range []string{"missing stage", "duplicate cell", "omitted cell", "changed quality"} {
		bad := cost
		bad.Pipelines = slices.Clone(cost.Pipelines)
		switch defect {
		case "missing stage":
			bad.Pipelines[0].Decode = ""
		case "duplicate cell":
			bad.Pipelines[1] = bad.Pipelines[0]
		case "omitted cell":
			bad.Pipelines = bad.Pipelines[1:]
		case "changed quality":
			bad.Quality = "changed"
		}
		if checkMediaCostCoverage(bad, inventory) == nil {
			t.Fatalf("accepted %s", defect)
		}
	}
	var changed map[string]any
	testcheck.NoError(t, json.Unmarshal(data, &changed))
	changed["boundaries"] = nil
	changedData := testcheck.Must(json.Marshal(changed))(t)
	if checkMediaProtocolIdentity(changedData, imageVideoCostProfileSHA256) == nil {
		t.Fatal("accepted omitted lifetime and copy attribution")
	}
	t.Logf("%d actual pipelines; %d source identities; derived from %s: duplicate step upload=%d bytes, remaining head readback=%d bytes; metadata only, no model execution", len(cost.Pipelines), len(cost.Sources), wan.Profile, wan.Avoided, wan.Readback)
}
