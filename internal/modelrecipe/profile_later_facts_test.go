package modelrecipe

import (
	"slices"
	"testing"

	"overgo/internal/model"
	"overgo/internal/testcheck"
)

// Reproduce the Qwen profile that the repair worker and XMemTransfer
// published before the catalog gained Glimmer's optional fields.
func TestProfileDocumentsBeforeALaterFact(t *testing.T) {
	t.Parallel()
	profile, found := model.LookupArchitecture("qwen35")
	if !found {
		t.Fatal("qwen35 profile absent")
	}
	current := testcheck.Must(NewProfileDocument(profile))(t)
	// Catalog at b7fe0437abbd, including Runtime.PromptTensorCores.
	if current.ID.DigestHex() != "3ffc7b99231b936e126c88241d382eff79d6388c579cb21daaf6e156362c4cda" {
		t.Errorf("unchanged Qwen profile moved to %s", current.ID)
	}
	glimmer, found := model.LookupArchitecture("muse-glimmer")
	if !found {
		t.Fatal("Glimmer profile absent")
	}
	active := testcheck.Must(CatalogProfileProvenance(glimmer))(t)
	i := slices.IndexFunc(active, func(item ProfileFactProvenance) bool { return item.Fact == "Runtime.EmbeddingRMS" })
	if i < 0 {
		t.Fatal("missing embedding normalization provenance")
	}
	if _, err := NewProfileDocumentWithProvenance(glimmer, slices.Delete(active, i, i+1)); err == nil {
		t.Fatal("accepted active embedding normalization without provenance")
	}
	// Both the earliest v3 documents and the intervening catalog which
	// recorded every zero must still publish their own derivation.
	for _, all := range []bool{false, true} {
		facts := slices.DeleteFunc(slices.Clone(architectureProfileFactSpecs()), func(spec ProfileFactSpec) bool {
			return !all && slices.Contains(laterProfileFacts, spec.Fact)
		})
		derivation := testcheck.Must(catalogProfileDerivation(profile, facts))(t)
		var written []ProfileFactProvenance
		for _, spec := range facts {
			written = append(written, ProfileFactProvenance{
				Fact: spec.Fact, Origin: ProfileFactConfig, SourceField: "architecture_catalog." + string(spec.Fact), DerivationID: derivation.ID,
			})
		}
		document := testcheck.Must(NewProfileDocumentWithProvenance(profile, written))(t)
		_, _, err := ProfilePublicationFacts(document)
		testcheck.NoError(t, err)
		if !all {
			claimed := profile
			claimed.Runtime.PromptTensorCores = true
			if _, err := NewProfileDocumentWithProvenance(claimed, written); err == nil {
				t.Fatal("a document holding a later fact without its provenance is accepted")
			}
		}
	}
}
