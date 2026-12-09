//go:build modeltest

package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

func TestAcceptedModalityCoverage(t *testing.T) {
	t.Parallel()
	if os.Getenv(dataroot.Env) == "" {
		t.Fatal("integration: set OVERGO_DATA_ROOT for retained modality coverage")
	}
	t.Run("case-denominators", TestProtocolCaseProjection)
	t.Run("resource-denominators", TestResourceCaseProjection)
	// The report is rendered on demand, never committed: its projection is
	// held to the declared protocols here, not to a stored copy.
	output := acceptedProtocolCoverageProjection(t)
	root := testcheck.RepoRoot(t)
	var projection mediaProjection
	testcheck.NoError(t, json.Unmarshal(output.JSON, &projection))
	var generation imageVideoProtocol
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(root, imageVideoProtocolPath), &generation))
	for _, declared := range generation.Cases {
		matches := 0
		for _, model := range projection.Coverage.Models {
			for _, p := range model.Protocols {
				if p.Name == declared.ID && model.Model == declared.Model && p.Recipe == declared.Recipe && p.Unit == "generation case" && p.Required != nil && *p.Required == 1 && p.Recorded != nil && *p.Recorded == 1 {
					matches++
				}
			}
		}
		if matches != 1 {
			t.Fatalf("generation case %s: projected %d times", declared.ID, matches)
		}
	}
	var source modelValidationSpecification
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(root, "docs/verification/e4b-validation.json"), &source))
	index := slices.IndexFunc(projection.Coverage.Models, func(row modalityModelProjection) bool { return row.Model == source.Model })
	if index < 0 {
		t.Fatal("multimodal inference model omitted")
	}
	protocols := projection.Coverage.Models[index].Protocols
	required := e4bValidationCells()
	checkNames := func(values []modalityProtocolProjection) bool {
		if len(values) != len(required) {
			return false
		}
		seen := map[string]bool{}
		for _, value := range values {
			if seen[value.Name] || !slices.Contains(required, value.Name) {
				return false
			}
			seen[value.Name] = true
		}
		return true
	}
	if !checkNames(protocols) || checkNames(protocols[1:]) {
		t.Fatal("modality protocol denominator differs")
	}
	for _, value := range protocols {
		if value.Required == nil || value.Recorded == nil || *value.Required != *value.Recorded {
			t.Fatalf("case denominator unbound: %s", value.Name)
		}
		if strings.HasPrefix(value.Name, "resources/") && value.RepairOwner != "device-memory-retention/do" {
			t.Fatal("current resource gap lost its owner")
		}
	}
	for name, mutate := range map[string]func(*modalityProtocolProjection){
		"missing-mode":        func(p *modalityProtocolProjection) { p.InputMode = "" },
		"missing-source":      func(p *modalityProtocolProjection) { p.Source = "foreign" },
		"missing-denominator": func(p *modalityProtocolProjection) { p.Required = nil },
		"missing-repair":      func(p *modalityProtocolProjection) { p.RepairOwner = "" },
		"contradictory-count": func(p *modalityProtocolProjection) { n := *p.Recorded + 1; p.Recorded = &n },
	} {
		t.Run(name, func(t *testing.T) {
			changed := protocols[0]
			mutate(&changed)
			if checkModalityProtocols([]modalityProtocolProjection{changed}) == nil {
				t.Fatal("invalid protocol received case credit")
			}
		})
	}
	t.Log("Current catalog and original protocol scopes reconciled; required examples, recorded examples, generation cases and recovery actions remain separate. No model acquisitions.")
}
