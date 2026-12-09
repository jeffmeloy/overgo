package overgodbtest

import (
	"cmp"
	"os"
)

// LiveStore is the store a test reads the live data root's evidence from: the read-only reference store the smoke
// lane names (OVERGO_SMOKE_REFERENCE_STORE), else local, the live root's own. Every test that reads the live store names
// it through here, one helper where cmd/validate and internal/evaluation each kept a copy and three CUDA tests wrote it
// out, so the repository's rule finds each reader (TestNoTestReadsTheLiveStoresMeasurements, SQA-701).
func LiveStore(local string) string {
	return cmp.Or(os.Getenv("OVERGO_SMOKE_REFERENCE_STORE"), local)
}
