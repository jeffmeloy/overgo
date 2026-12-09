//go:build wholetree

// The serving-names check reads the sources of the repository's own inference surface, which it lists with go: go test
// would key this package's suite on the whole tree, so it is built apart and runs in the landing's invariants stage
// (SQA-721).

package inferencesurface

import (
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/model"
	"overgo/internal/testcheck"
)

// TestServingCodeNamesNoArchitecture holds the serving code to declarations:
// no string literal in the inference surface's source names a declared
// architecture, so a model is served by what its profile declares and never
// by code its architecture's name selects. A family that needs a behaviour
// declares it in internal/model/architecture_profiles.json.
func TestServingCodeNamesNoArchitecture(t *testing.T) {
	t.Parallel()
	packages := testcheck.Must(Packages(t.Context(), filepath.Join("..", "..")))(t)
	named := testcheck.Must(ServingNames(packages))(t)
	for _, architecture := range model.SupportedArchitectures() {
		if files := named[architecture]; len(files) != 0 {
			t.Errorf("architecture %s selects serving code in %s; declare what it selects in its profile", architecture, strings.Join(files, ", "))
		}
	}
}
