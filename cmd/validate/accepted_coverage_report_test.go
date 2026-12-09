package main

import (
	"encoding/json"
	"slices"
	"testing"

	"overgo/internal/discovery"
	"overgo/internal/testcheck"
)

// TestAcceptedProtocolCoverageProjection holds the accepted protocol coverage check to a sample of the coverage the
// media report projected from the store's catalog and the checkout's coverage documents, with the catalog entries it
// was projected over (fixtures/validate/modality_coverage.json). The sample reconciles with its entries. A projection
// that omits or duplicates a model or a cell, binds an accepted cell to another recipe, drops its scope, a proof or a
// phase, credits a cell activated without acceptance, claims a hosted or missing model, contradicts its totals or
// leaves a gap without an owner is refused; so is a protocol row without its input mode, source, case denominator or
// repair owner, or one recording another count of cases than it requires.
func TestAcceptedProtocolCoverageProjection(t *testing.T) {
	t.Parallel()
	var fixture struct {
		validateFixture
		Projection modalityCoverageProjection `json:"projection"`
		Entries    []discovery.CatalogEntry   `json:"entries"`
	}
	readValidateFixture(t, "fixtures/validate/modality_coverage.json", "overgo/modality-coverage/v1", &fixture)
	value, entries := fixture.Projection, fixture.Entries
	testcheck.NoError(t, checkModalityCoverageProjection(&value, entries))
	first := slices.IndexFunc(value.Models, func(row modalityModelProjection) bool { return len(row.Cells) > 0 && row.Cells[0].Accepted })
	gap := slices.IndexFunc(value.Models, func(row modalityModelProjection) bool { return len(row.Cells) > 0 && !row.Cells[0].Accepted })
	if first < 0 || gap < 0 {
		t.Fatal("the sample holds no accepted activation, or none activated without acceptance")
	}
	for name, mutate := range map[string]func(*modalityCoverageProjection){
		"omitted model":    func(p *modalityCoverageProjection) { p.Models = p.Models[1:] },
		"duplicated model": func(p *modalityCoverageProjection) { p.Models[1] = p.Models[0] },
		"omitted cell":     func(p *modalityCoverageProjection) { p.Models[first].Cells = nil },
		"duplicated cell": func(p *modalityCoverageProjection) {
			p.Models[first].Cells = append(p.Models[first].Cells, p.Models[first].Cells[0])
		},
		"unbound recipe":           func(p *modalityCoverageProjection) { p.Models[first].Cells[0].Recipe = p.Models[gap].Cells[0].Recipe },
		"omitted scope":            func(p *modalityCoverageProjection) { p.Models[first].Cells[0].Scope = "" },
		"missing proof":            func(p *modalityCoverageProjection) { p.Proofs = nil },
		"missing phase":            func(p *modalityCoverageProjection) { p.Models[first].Cells[0].AcceptedPhases-- },
		"activation-only accepted": func(p *modalityCoverageProjection) { p.Models[gap].Cells[0].Accepted = true },
		"hosted claim":             func(p *modalityCoverageProjection) { p.Models[first].Execution = "hosted" },
		"missing artifact":         func(p *modalityCoverageProjection) { p.Models[first].Present = false },
		"contradictory total":      func(p *modalityCoverageProjection) { p.AcceptedActivations++ },
		"gap without owner":        func(p *modalityCoverageProjection) { p.Models[gap].Cells[0].RepairOwner = "" },
	} {
		t.Run(name, func(t *testing.T) {
			data := testcheck.Must(json.Marshal(value))(t)
			var changed modalityCoverageProjection
			testcheck.NoError(t, json.Unmarshal(data, &changed))
			mutate(&changed)
			if checkModalityCoverageProjection(&changed, entries) == nil {
				t.Fatal("invalid coverage received credit")
			}
		})
	}
	counted := slices.IndexFunc(value.Models, func(row modalityModelProjection) bool {
		return slices.ContainsFunc(row.Protocols, func(p modalityProtocolProjection) bool { return p.Recorded != nil })
	})
	if counted < 0 {
		t.Fatal("the sample holds no protocol that counts its cases")
	}
	protocol := value.Models[counted].Protocols[slices.IndexFunc(value.Models[counted].Protocols, func(p modalityProtocolProjection) bool { return p.Recorded != nil })]
	for name, mutate := range map[string]func(*modalityProtocolProjection){
		"missing-mode":        func(p *modalityProtocolProjection) { p.InputMode = "" },
		"missing-source":      func(p *modalityProtocolProjection) { p.Source = "foreign" },
		"missing-denominator": func(p *modalityProtocolProjection) { p.Required = nil },
		"missing-repair":      func(p *modalityProtocolProjection) { p.RepairOwner = "" },
		"contradictory-count": func(p *modalityProtocolProjection) { n := *p.Recorded + 1; p.Recorded = &n },
	} {
		t.Run(name, func(t *testing.T) {
			changed := protocol
			mutate(&changed)
			if checkModalityProtocols([]modalityProtocolProjection{changed}) == nil {
				t.Fatal("invalid protocol received case credit")
			}
		})
	}
}
