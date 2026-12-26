//go:build modeltest

package main

import (
	"os"
	"path/filepath"
	"slices"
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

func checkPresence(t *testing.T, protocol presenceProtocol, suffix, pin string) presenceExport {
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
	t.Logf("%s %d/%d solved, %s", digest, p.Solved, len(p.Attempts), p.Verdict)
	return held
}

func TestRSIStage1StatefulPresence(t *testing.T) {
	manuals := testcheck.Must(agenttool.RepairManuals())(t)
	protocol, _, err := freezeSearchPresence(manuals, 3*time.Minute)
	testcheck.NoError(t, err)
	protocol.Prompt = sourcePrompt
	protocol.PositiveControls = true
	protocol.Search = testcheck.Must(artifact.ParseID("profile:sha256:c46f9a5300c596c3c5c7ac4312cf0c356b81940f943359f36d1303149d188f27"))(t)
	held := checkPresence(t, protocol, "-stateful", "d114473bbfbd2bcf0824a626fe3b926bea67c61b8a2c3875dc72489af4e8a7b5")
	reportPath := replayPresenceReport(t, held)
	var report struct {
		Calibration []struct {
			Base                                                                            string
			Reproduced, ReadFile, ReadLine, EditedFile, EditedLine                          bool
			FailureMatched, SolveMatched                                                    bool
			WallDelta                                                                       time.Duration
			Submitted, Tested, BuildOrIncomplete, AssertionFailed, OriginalPassed, Verified int
		}
	}
	testcheck.NoError(t, jsonfile.Decode(reportPath, &report))
	if len(report.Calibration) != 12 {
		t.Fatalf("scored %d of 12 attempts", len(report.Calibration))
	}
	var hits, submitted, tested, incomplete, assertions int
	var readLines, editedFiles, editedLines []int
	for i, score := range report.Calibration {
		a := held.Reading.Attempts[i]
		if score.ReadLine {
			readLines = append(readLines, i)
		}
		if score.EditedFile {
			editedFiles = append(editedFiles, i)
		}
		if score.EditedLine {
			editedLines = append(editedLines, i)
		}
		if !score.Reproduced || !score.ReadFile {
			t.Errorf("wrong reproduction or localization at %s", a.Base)
		}
		if score.Base != a.Base || !score.SolveMatched || score.WallDelta != a.Wall-a.PredictedWall || score.OriginalPassed != 0 || score.Verified != 0 {
			t.Fatalf("wrong attempt score %+v", score)
		}
		if score.FailureMatched {
			hits++
		}
		submitted += score.Submitted
		tested += score.Tested
		incomplete += score.BuildOrIncomplete
		assertions += score.AssertionFailed
	}
	if !slices.Equal(readLines, []int{0, 1, 4, 5, 6, 9, 10}) || !slices.Equal(editedFiles, []int{0, 1, 3, 5, 6, 7, 8, 9, 10, 11}) || !slices.Equal(editedLines, []int{1, 5, 6, 9}) {
		t.Fatalf("changed tuning locations: read lines %v, edited files %v, edited lines %v", readLines, editedFiles, editedLines)
	}
	if hits != 10 || submitted != 25 || tested != 19 || incomplete != 7 || assertions != 12 {
		t.Fatalf("hits %d submitted %d tested %d incomplete %d assertion failures %d", hits, submitted, tested, incomplete, assertions)
	}
}

func replayPresenceReport(t *testing.T, held presenceExport) string {
	t.Helper()
	// Match each tuning case back to the independent first-parent ledger.
	data := testcheck.Must(dataroot.Resolve())(t)
	var archive repairArchive
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(data.RoleRoot(dataroot.RoleExperiments), "repair-panel", "b5b1d60943dd", "feasibility", "panel.json"), &archive))
	if testcheck.Must(artifact.JSONID(artifact.KindEvidence, archive))(t).String() != presencePanel {
		t.Fatal("wrong repair archive")
	}
	index := 0
	for _, row := range archive.Ledger {
		if row.Excluded != "" {
			continue
		}
		for i, c := range held.Reading.Cases {
			if c.Base == archive.Tasks[index].Base {
				held.Reading.Cases[i].solution = row.Commit
			}
		}
		index++
	}
	t.Chdir("../..")
	roots := dataroot.ForBase(t.TempDir())
	testcheck.NoError(t, os.MkdirAll(roots.RoleRoot(dataroot.RoleExperiments), 0700))
	testcheck.NoError(t, held.Reading.export(roots, held.Receipt, held.Reading.Protocol, held.Audit, held.AuditReceipt, searchPlan{}))
	return presencePath(roots, "-fresh")
}

// This historical zero measured the repeat guard. All twelve stopped there.
func TestRSIStage1SearchBaseline(t *testing.T) {
	var stored presenceExport
	testcheck.NoError(t, jsonfile.Decode(presencePath(testcheck.Must(dataroot.Resolve())(t), "-fresh"), &stored))
	protocol := stored.Reading.Protocol
	if testcheck.Must(artifact.JSONID(artifact.KindProfile, protocol))(t).DigestHex() != "c47104094f1c2d69f987c9c6c9f3dd41a66b112cc9c59ee9415b91f196041125" {
		t.Fatal("changed historical source policy")
	}
	held := checkPresence(t, protocol, "-fresh", "35ce14facbf1e752c136a6f8e5507279923cd076ee17f3cd2cd56f4ef3cc20b5")
	for _, a := range held.Reading.Attempts {
		if a.Outcome != "no progress" {
			t.Fatalf("%s ended with %s, expected a repeated inspection", a.Base, a.Outcome)
		}
	}
	var report struct {
		Interpretation                             string
		CasesTested                                int
		EstimatedFeasible, SolvedEstimatedFeasible int
		Stages                                     struct {
			Reproduced, ReadFile, ReadLine, EditedFile, EditedLine                int
			UndoAssertions, Submitted, Tested, BuildOrIncomplete, AssertionFailed int
			OriginalPassed, NeighborFailed, Verified                              int
			WallLimitRanks                                                        []int
		}
	}
	testcheck.NoError(t, jsonfile.Decode(replayPresenceReport(t, held), &report))
	s := report.Stages
	if report.CasesTested != 1 || report.Interpretation != "harness limited: all attempts ended at the repeat guard" || held.Reading.Solved != 0 || report.EstimatedFeasible != 12 || report.SolvedEstimatedFeasible != 0 || len(s.WallLimitRanks) != 0 ||
		s.Reproduced != 12 || s.UndoAssertions != 14 || s.ReadFile != 12 || s.ReadLine != 10 || s.EditedFile != 1 || s.EditedLine != 1 ||
		s.Submitted != 2 || s.Tested != 1 || s.BuildOrIncomplete != 0 || s.AssertionFailed != 1 || s.OriginalPassed != 0 || s.NeighborFailed != 0 || s.Verified != 0 {
		t.Fatalf("changed fresh search report %+v", report)
	}
}

// Replay the decision about the sealed panel from the actual spent repairs.
// Only an audited gain on this panel could justify opening the next one.
func TestRSIStage1Retrieval(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	var e presenceExport
	testcheck.NoError(t, jsonfile.DecodeStrict(lessonPath(roots, "cited"), &e))
	id := testcheck.Must(artifact.JSONID(artifact.KindEvidence, e.Reading))(t)
	if id != e.Receipt || id.DigestHex() != "1b4798d8ac89485dd14826a28da863f515c3b75b4b6470fb15b2ad66ef8a25b3" || e.AuditReceipt.DigestHex() != "cc5ef4eeaed979f78b3647319ac6f780c7b46dea7394fb175820eb820d78a2b1" {
		t.Fatal("changed cited reading or independent audit")
	}
	table := testcheck.Must(scopeTable(scopeHeld, scopeRule))(t)
	price := testcheck.Must(e.price(table.Run))(t)
	if e.Price == nil || *e.Price != *price || price.Gained != 1 || price.Lost != 4 || price.Tied != 36 || price.Qualifies {
		t.Fatalf("changed eligibility for the sealed repairs: %+v", price)
	}
	t.Logf("search retained %d, cited retained %d, net %+d. Keep the next panel sealed.", price.SearchRetained, price.Retained, price.Net)
}
