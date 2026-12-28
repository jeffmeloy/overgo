package storepolicy

import (
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
)

// The production codec retired with the old gate. Its stored evidence
// remains outside the set of recomputable caches.
const legacyAttemptSchema = "overgo/gate-attempt/v1"

// TestDerivedCacheCoversModernGoComputation holds the old gate's modern-Go memo
// in the releasable classes, where the record census found it missing with
// 552 MB held, and holds every class clear of the gate's own evidence kinds:
// a cache is recomputable, and nothing under the gate's prefix is.
func TestDerivedCacheCoversModernGoComputation(t *testing.T) {
	t.Parallel()
	if !DerivedCache(artifact.Descriptor{Schema: "overgo/modern-go-computation/v1"}) {
		t.Fatalf("%s is not a releasable derived cache", "overgo/modern-go-computation/v1")
	}
	for _, schema := range DerivedCacheSchemas {
		if strings.HasPrefix(schema, "overgo/gate-") {
			t.Fatalf("%s is gate evidence and is classed as a derived cache", schema)
		}
	}
}

// TestDerivedCacheNamesOnlyRecomputableSchemas holds the class list to the
// three owner-ruled schemas and the modern-Go memo with its parts, and refuses the evidence
// schemas a release must never touch.
func TestDerivedCacheNamesOnlyRecomputableSchemas(t *testing.T) {
	t.Parallel()
	if len(DerivedCacheSchemas) != len([]string{"manifest", "profile", "analysis", "modern-go memo", "modern-go memo part"}) {
		t.Fatalf("derived cache schemas = %v", DerivedCacheSchemas)
	}
	for _, schema := range DerivedCacheSchemas {
		if !DerivedCache(artifact.Descriptor{Schema: schema}) {
			t.Fatalf("%s is not classed as a derived cache", schema)
		}
	}
	for _, schema := range []string{"", legacyAttemptSchema, runrecord.GateSchema, runrecord.GateLifecycleSchema} {
		if DerivedCache(artifact.Descriptor{Schema: schema}) {
			t.Fatalf("%q is classed as a derived cache", schema)
		}
	}
}

// TestFollowChildrenNamesTheGateLifecycleChain follows children from gate
// lifecycles and gate results only; an attempt's or a cache's children are
// not part of any downward discovery.
func TestFollowChildrenNamesTheGateLifecycleChain(t *testing.T) {
	t.Parallel()
	for _, schema := range []string{runrecord.GateLifecycleSchema, runrecord.GateSchema} {
		if !FollowChildren(artifact.Descriptor{Schema: schema}) {
			t.Fatalf("children of %s are not followed", schema)
		}
	}
	for _, schema := range []string{"", legacyAttemptSchema, "overgo/code-profile/v4"} {
		if FollowChildren(artifact.Descriptor{Schema: schema}) {
			t.Fatalf("children of %q are followed", schema)
		}
	}
}
