//go:build modeltest

package main

import (
	"testing"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// TestRSIStage1WorkerPresence verifies the exported immutable reading without
// calling the worker or requiring a test binary to open the live store.
func TestRSIStage1WorkerPresence(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	var held presenceExport
	testcheck.NoError(t, jsonfile.DecodeStrict(presencePath(roots), &held))
	digest := testcheck.Must(artifact.JSONID(artifact.KindEvidence, held.Reading))(t)
	if digest != held.Receipt || digest.String() != "evidence:sha256:dd0f62d5a2ae52854801721ddaa2af21f385f91590be5c8f44f4280ad7498612" {
		t.Fatal("worker presence receipt changed")
	}
	manuals := testcheck.Must(agenttool.RepairManuals())(t)
	testcheck.NoError(t, held.Reading.verify(testcheck.Must(freezePresence(manuals, held.Reading.Protocol.Wall))(t)))
	t.Logf("%s %d/%d, %s", digest, held.Reading.Solved, len(held.Reading.Attempts), held.Reading.Verdict)
}
