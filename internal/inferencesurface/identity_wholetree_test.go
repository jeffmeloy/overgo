//go:build wholetree

// The capability count reads the repository's own tree, which it lists with go: go test would key this package's suite
// on the whole tree, so it is built apart and runs in the landing's invariants stage (SQA-721).

package inferencesurface

import (
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestRepositoryCountsEveryCapabilityPackage holds the repository's own tree
// to an identity for every package of the module its capability catalog
// imports: none is refused for a read of the environment nothing declares,
// which would leave its capabilities keeping no answer and saying nothing.
// The linker flag names each, and the count is the same when taken again.
func TestRepositoryCountsEveryCapabilityPackage(t *testing.T) {
	ctx := t.Context()
	counted, refused, err := identities(ctx, "../..")
	testcheck.NoError(t, err)
	for entry, reads := range refused {
		t.Errorf("%s has no identity: declare each read as a result setting or a neutral read (identity.go): %s", entry, strings.Join(reads, "; "))
	}
	flag := testcheck.Must(LinkFlag(ctx, "../.."))(t)
	for _, entry := range []string{"overgo/internal/rae", "overgo/internal/mediacapability", "overgo/internal/latentvideo", "overgo/internal/speechsynth", "overgo/internal/vqaserve", "overgo/internal/inference", evaluationCount} {
		if identity := counted[entry]; identity == "" || !strings.Contains(flag, entry+"="+identity) {
			t.Errorf("%s is counted %q, and the linker flag does not name it so", entry, identity)
		}
	}
	if !strings.HasPrefix(flag, "-X=overgo/internal/inferencesurface.stamp=") || strings.ContainsAny(flag, " \t\"'") {
		t.Errorf("the linker flag is %q: want one word that sets this package's stamp", flag)
	}
	t.Logf("%d packages counted, a flag of %d bytes", len(counted), len(flag))
}
