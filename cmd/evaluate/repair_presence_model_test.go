//go:build modeltest

package main

import (
	"testing"
	"time"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// TestRSIStage1WorkerPresence verifies the exported immutable reading without
// calling the worker or requiring a test binary to open the live store.
func TestRSIStage1WorkerPresence(t *testing.T) {
	manuals := testcheck.Must(agenttool.RepairManuals())(t)
	checkPresence(t, testcheck.Must(freezePresence(manuals, 3*time.Minute))(t), "", "dd0f62d5a2ae52854801721ddaa2af21f385f91590be5c8f44f4280ad7498612")
}

func TestRSIStage1SearchPresence(t *testing.T) {
	manuals := testcheck.Must(agenttool.RepairManuals())(t)
	protocol, _, err := freezeSearchPresence(manuals, 3*time.Minute)
	testcheck.NoError(t, err)
	checkPresence(t, protocol, "-search", "03f1ac105c44f06ac4d00a022c207b2763a944d3e10f3cb04c3c317c32c79862")
}

func TestRSIStage1SourcePresence(t *testing.T) {
	manuals := testcheck.Must(agenttool.RepairManuals())(t)
	// The trial predates propagation of a decode error on an already admitted tool call.
	protocol, _, err := freezeSearchPresence(manuals, 3*time.Minute)
	testcheck.NoError(t, err)
	protocol.Prompt = sourcePrompt
	protocol.Search = testcheck.Must(artifact.ParseID("profile:sha256:3da8d90b2f03fc5c12234980e8fe46bb999f36c71c4fc0d26afbf063c6e3d22d"))(t)
	checkPresence(t, protocol, "-source", "e94233315f6fe409d33a36be901f49cc0e5c716e9672518846cdc32530aec78c")
}

func TestRSIStage1CurrentPresence(t *testing.T) {
	manuals := testcheck.Must(agenttool.RepairManuals())(t)
	protocol, _, err := freezeSearchPresence(manuals, 3*time.Minute)
	testcheck.NoError(t, err)
	protocol.Prompt = sourcePrompt
	protocol.Search = testcheck.Must(artifact.ParseID("profile:sha256:914372c7f33519ea0b35615d75ed8bc6825c9634e3b86cf43f5506365df1211f"))(t)
	checkPresence(t, protocol, "-current", "c337303dc1e760ebd9cdf517401ee6def7dd18b74257b513aed688db8fd784be")
}

func checkPresence(t *testing.T, protocol presenceProtocol, suffix, pin string) {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	var held presenceExport
	testcheck.NoError(t, jsonfile.DecodeStrict(presencePath(roots, suffix), &held))
	digest := testcheck.Must(artifact.JSONID(artifact.KindEvidence, held.Reading))(t)
	if digest != held.Receipt || digest.DigestHex() != pin {
		t.Fatal("worker presence receipt changed")
	}
	p := held.Reading
	testcheck.NoError(t, p.verify(protocol))
	submitted, judged := 0, 0
	for _, a := range p.Attempts {
		for _, turn := range a.Turns {
			if calls := turn.Reply.ToolCalls; len(calls) == 1 && calls[0].Function.Name == "repair.patch" {
				submitted++
				if len(turn.Streams) > 0 {
					judged++
				}
			}
		}
	}
	t.Logf("%s %d submissions, %d tested, %d/%d solved, %s", digest, submitted, judged, p.Solved, len(p.Attempts), p.Verdict)
}

func TestRSIStage1StatefulPresence(t *testing.T) {
	manuals := testcheck.Must(agenttool.RepairManuals())(t)
	protocol, _, err := freezeSearchPresence(manuals, 3*time.Minute)
	testcheck.NoError(t, err)
	protocol.Prompt = sourcePrompt
	protocol.PositiveControls = true
	protocol.Search = testcheck.Must(artifact.ParseID("profile:sha256:c46f9a5300c596c3c5c7ac4312cf0c356b81940f943359f36d1303149d188f27"))(t)
	checkPresence(t, protocol, "-stateful", "d114473bbfbd2bcf0824a626fe3b926bea67c61b8a2c3875dc72489af4e8a7b5")
}
