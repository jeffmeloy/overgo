//go:build wholetree

// This holds the repository's own inference surface, which it lists with go: go test would key this package's suite on
// the whole tree, so it is built apart and runs in the landing's invariants stage (SQA-721). Its name builds it on amd64
// alone, where internal/hostexpert compiles its assembly kernels.

package inferencesurface

import (
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestHostExpertKernelsAreSurfaceSources holds the repository's inference surface, and every identity counted from it,
// to both of internal/hostexpert's assembly kernels on amd64 (SQA-787): the AVX2 and AVX-512 expert rows the text runner
// links are among the sources it digests, where Go files alone had been.
func TestHostExpertKernelsAreSurfaceSources(t *testing.T) {
	packages := testcheck.Must(Packages(t.Context(), "../.."))(t)
	at := slices.IndexFunc(packages, func(pkg Package) bool { return pkg.ImportPath == "overgo/internal/hostexpert" })
	if at < 0 {
		t.Fatal("internal/hostexpert is not in the inference surface's closure")
	}
	files := packageFiles(packages[at])
	for _, kernel := range []string{"rows_amd64.s", "rows_avx512_amd64.s"} {
		if !slices.Contains(files, filepath.Join(packages[at].Dir, kernel)) {
			t.Errorf("the inference surface digests %v of internal/hostexpert, without its kernel %s", files, kernel)
		}
	}
}
