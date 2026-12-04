package modelrecipe

import (
	"testing"

	"overgo/internal/model"
	"overgo/internal/testcheck"
)

func TestArchitectureProfileCatalogRegistryParity(t *testing.T) {
	documents := testcheck.Must(compileArchitectureProfileCatalog())(t)
	names := model.SupportedArchitectures()
	if len(documents) != len(names) {
		t.Fatalf("profiles = %d, registered = %d", len(documents), len(names))
	}
	for index, document := range documents {
		if document.Architecture != names[index] || document.Policy.Name != names[index] {
			t.Fatalf("profile[%d] = %q, registered = %q", index, document.Architecture, names[index])
		}
	}
}
