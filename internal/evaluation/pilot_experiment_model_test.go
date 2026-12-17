//go:build modeltest

package evaluation

import (
	"bytes"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// studyReading opens only the exported experiment files. A separate command
// reconstructs the published receipt from the store without loading either model.
func studyReading[T any](t *testing.T, name string, replays ...string) T {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	read := func(name string) []byte {
		return testcheck.Must(os.ReadFile(filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "control-study", "a6d3f3b506edc67c", name+".json")))(t)
	}
	data := read(name)
	for _, replay := range replays {
		if !bytes.Equal(data, read(replay)) {
			t.Fatalf("%s differs from %s", name, replay)
		}
	}
	var out T
	testcheck.NoError(t, strictjson.DecodeBytes(data, &out))
	return out
}

// TestMOSSFollowUpSearchReplaysAgainstFixedOrderOnFreshFamilies replays the six-arm pass and the six fresh families.
func TestMOSSFollowUpSearchReplaysAgainstFixedOrderOnFreshFamilies(t *testing.T) {
	judged := studyReading[PilotJudgments](t, "judgments", "judgments-replay")
	comparison := studyReading[ComparisonResult](t, "comparison-result", "comparison-replay", "comparison-host")
	type recordedJudge interface {
		replayPlan(MediaRuntime) (artifact.ID, error)
	}
	source, ok := any(judged).(recordedJudge)
	if !ok {
		t.Fatal("comparison replay lacks the independent development judge plan")
	}
	plan := testcheck.Must(source.replayPlan(comparison.Judged.Judge))(t)
	if plan.String() != "profile:sha256:6912630fcc122c009f475da5ce80e28b0f7560e81150e936c57c57c696460ade" {
		t.Fatal("replay replaced the recorded judge plan", plan)
	}
	wrong := comparison.Judged.Judge
	wrong.Recipe = wrong.Projection
	if _, err := source.replayPlan(wrong); err == nil {
		t.Fatal("accepted the projector as the answerer")
	}

	t.Chdir(testcheck.RepoRoot(t))
	dev := testcheck.Must(nativeDevelopment(testcheck.Must(dataroot.Resolve())(t)))(t)
	// The prior native assessment retained only the joint objective.
	in := dev.inputs
	in.Protocol.Progression = in.Protocol.Progression[2:]
	slice := testcheck.Must(FreezeControlSlice(in))(t)
	if len(slice.Cases(composition.FitView)) != 20 || len(dev.Draws) != 10 || len(dev.comparison) != 12 || slice.Declaration.AuditReader != AuditReaderRefused {
		t.Fatal("changed study split or audit access")
	}
	pool := studyReading[PilotSolve](t, "full-pool")
	proj := studyReading[PilotConditioning](t, "conditioning")
	drawn := studyReading[PilotDraws](t, "draws-pilot")
	if pool.FitRows != 256 || len(pool.Captures) != 2 || proj.Pool != pool.Input || drawn.Projection != proj.Input || len(drawn.Draws) != 60 || len(judged.Arms) != 6 {
		t.Fatal("changed fit population, captures or development panel")
	}
	setup := pilotCost{Wall: pool.Wall + proj.Wall, CPU: pool.CPU + proj.CPU}
	for _, cap := range pool.Captures {
		if cap.Attempts != 1 || cap.FitPositions != pool.FitRows {
			t.Fatal("changed capture history")
		}
		testcheck.NoError(t, setup.add(pilotExpense{Wall: cap.Wall, CPU: cap.CPU, Device: cap.Device, Peak: cap.Peak}))
	}
	passID := testcheck.Must(artifact.JSONID(artifact.KindEvidence, pilotPass{drawn, judged, setup}))(t)
	search := testcheck.Must(slice.choosePilots(passID, setup, pool.Pool, drawn, judged))(t)
	frozen := studyReading[PilotSearch](t, "search", "search-replay")
	search.Build = frozen.Build
	search.Receipt = testcheck.Must(artifact.JSONID(artifact.KindEvidence, search))(t)
	if search.Receipt.DigestHex() != "e122eab1b4d710d7780cc69a282f2f982e1610dc191631a707b24f00cb0ef13f" || !reflect.DeepEqual(search, frozen) ||
		search.Fixed != search.Combined || search.Fixed.Arm != "native" || search.Fixed.Through != 6 || search.Fixed.Failures != 2 || search.Fixed.Device != search.Cap || search.Cap != 3_376_123_682_844 {
		t.Fatal("changed development pass, charges or stopping decision", search)
	}
	for i, want := range []int{7, 6, 5, 6, 3, 5} {
		r := judged.Arms[i]
		if len(r.Cases) != 10 || r.Photo != 0 || r.Spatial != want || r.Joint != 0 || r.Failed != 0 && i != 5 || i == 5 && r.Failed != 1 {
			t.Fatal("changed development results", r)
		}
	}
	input := studyReading[ComparisonInputs](t, "comparison-inputs")
	if input.Search != search.Receipt || input.Cases != 12 || input.Families != 6 || !slices.Equal(input.Arms, []string{"native"}) || comparison.Draws.Witness != drawn.Witness {
		t.Fatal("fresh panel did not share the identical choices and parity check", input)
	}
	c := PilotComparison{ComparisonInputs: input, release: QualifiedRelease{slice: slice}, search: search, input: pilotComparison{Draws: dev.comparison, Arms: input.Arms}}
	// Only native was selected. Its single fresh capture (e8d9ecef) and
	// matrix preparation (55b90760) were charged outside the search cap.
	cost := pilotCost{Wall: 8_710_744_329 + 51_003_411, CPU: 15_833_980_000 + 29_547_000, Device: 7_426_413_405, Peak: 467_215_360}
	out := testcheck.Must(c.result(studyReading[PilotDraws](t, "comparison-draws"), comparison.Judged, cost))(t)
	out.Receipt = testcheck.Must(artifact.JSONID(artifact.KindEvidence, out))(t)
	if out.Receipt.DigestHex() != "5b3860612c34bba26f927e1fc3b100fffc522589288bbe30bfefd2cc0031086d" || !reflect.DeepEqual(out, comparison) ||
		out.Decision != "keep fixed" || out.Saved != 0 || out.Comparison.Failures != 0 || out.Fixed.Photo != 2 || out.Fixed.Spatial != 9 || out.Fixed.Joint != 1 || out.Joint.Media != 6 || out.Joint.Ties != 12 {
		t.Fatal("changed comparison result or credit for duplicate attempts", out.Receipt, out.Comparison, out.Decision)
	}
}

// TestQualifiedMOSSFallbackKeepsTheAuditSealed binds the terminal decline to
// the complete search and the original native recipe with no family release.
func TestQualifiedMOSSFallbackKeepsTheAuditSealed(t *testing.T) {
	t.Parallel()
	decision := studyReading[PilotCalibration](t, "calibration", "calibration-replay")
	search := studyReading[PilotSearch](t, "search", "search-replay")
	panel := studyReading[MOSSDevelopment](t, "panel")
	projection := studyReading[PilotConditioning](t, "conditioning")
	receipt := decision.Receipt
	decision.Receipt = artifact.ID{}
	if receipt.DigestHex() != "d14c32677af2b2cdfc7a0b02f06e43451db6b53c16cc4dabf9e85ce7e75b711d" ||
		testcheck.Must(artifact.JSONID(artifact.KindEvidence, decision))(t) != receipt ||
		decision.Fallback != panel.Native.Recipe || decision.Search != search.Receipt || decision.Requests != projection.Requests ||
		decision.Projection != projection.Input || decision.Rows != projection.Positions || len(decision.Matched) != len(projection.Arms) ||
		search.Combined != search.Fixed || search.Fixed.Arm != "native" || len(search.Fitness) != 3 {
		t.Fatal("changed development disposition", decision)
	}
	for i, arm := range projection.Arms {
		if arm.Name != decision.Matched[i] || arm.Failure != "" {
			t.Fatal("unverified calibration inputs", arm)
		}
	}
	for _, v := range search.Fitness {
		if v.Fit || !slices.Contains(v.Regressed, "spatial") {
			t.Fatal("changed basis for keeping native", v)
		}
	}
}

// TestTwoSiteMOSSProbesLinkLocalChangesToServedImages verifies the two complete
// development directions, including exact recovery, after an independent judgment.
func TestTwoSiteMOSSProbesLinkLocalChangesToServedImages(t *testing.T) {
	t.Parallel()
	drawn := studyReading[PilotDraws](t, "probe-draws", "probe-draws-replay")
	report := studyReading[ProbeResult](t, "probe-result", "probe-replay")
	if !reflect.DeepEqual(report.Draws, drawn) || len(drawn.Draws) != 10 || len(report.Judged.Arms) != 4 {
		t.Fatal("incomplete paired edits, recovery images or judgment")
	}

	pass := studyReading[PilotDraws](t, "draws-pilot")
	answers := studyReading[PilotJudgments](t, "judgments", "judgments-replay")
	search := studyReading[PilotSearch](t, "search", "search-replay")
	panel := studyReading[MOSSDevelopment](t, "panel")
	if report.Items != [2]string{"paintskill_267", "paintskill_409"} || report.Panel != panel.ID || report.Search != search.Receipt || drawn.Projection != report.Search ||
		report.Judged.Projection != report.Search || report.Judged.Judge != answers.Judge || pass.Witness != drawn.Witness ||
		!slices.Equal(pass.Draws[4:6], report.Native) || !slices.Equal(answers.Arms[0].Cases[4:6], report.Controls) ||
		!report.Controls[0].Spatial || report.Controls[1].Spatial || report.Controls[0].Photo || report.Controls[1].Photo {
		t.Fatal("changed spatial miss, reverse, seeds or original judge")
	}
	// Both shuffles trade the correct reverse for a corrected miss.
	// Only ridge at the initial projection preserves the reverse and fixes the miss.
	spatial := [...]bool{true, true, false, true, true, false, false, true}
	photo := [...]bool{false, false, false, false, false, false, true, true}
	changes := [...]int{40448, 40443, 42959, 42960, 42949, 42942, 42956, 42955}
	seen := map[artifact.ID]bool{}
	var total pilotCost
	for i, draw := range drawn.Draws {
		n := report.Native[i%2]
		if draw.Case != n.Case || draw.Request != n.Request || draw.Seed != n.Seed || n.Seed != 2127146614 || draw.Run == n.Run || seen[draw.Run] ||
			draw.Run.Kind() != artifact.KindRun || draw.Image.Kind() != artifact.KindOutput || draw.Failure != "" || draw.Device <= 0 || draw.Peak == 0 {
			t.Fatal("changed case, request or attempt", draw)
		}
		seen[draw.Run] = true
		testcheck.NoError(t, total.add(draw.pilotExpense))
		if i >= 8 {
			if draw.Arm != "recovery" || draw.Image != n.Image || draw.Reading.Valid() || draw.Selected != 0 || draw.Changed != 0 {
				t.Fatal("native output did not recover", draw)
			}
			continue
		}
		site := []string{"text_embedder.proj", "text_embedder.blocks.0.proj"}[i/4]
		source := []string{"ridge", "shuffled-match"}[i/2%2]
		arm := report.Judged.Arms[i/2]
		if draw.Arm != site+"/"+source || arm.Arm != draw.Arm || len(arm.Cases) != 2 || arm.Failure != "" || arm.Failed != 0 ||
			draw.Reading.Kind() != artifact.KindEvidence || seen[draw.Reading] || draw.Selected != 14 || draw.Changed != changes[i] || draw.Image == n.Image {
			t.Fatal("missing or repeated probe reading", draw)
		}
		seen[draw.Reading] = true
		v := arm.Cases[i%2]
		if v.Run != draw.Run || v.Case != draw.Case || v.Family != report.Controls[i%2].Family || v.Failure != "" {
			t.Fatal("judge answered about a different image", v)
		}
		if v.Spatial != spatial[i] || v.Photo != photo[i] {
			t.Fatal("changed correction or protected result", draw.Arm, v)
		}
		if i%2 == 0 {
			counted := PilotReading{Cases: arm.Cases}
			counted.countAnswers()
			if counted.Photo != arm.Photo || counted.Spatial != arm.Spatial || counted.Joint != arm.Joint || arm.Report.Kind() != artifact.KindEvaluation {
				t.Fatal("unsubstantiated arm totals", arm)
			}
			testcheck.NoError(t, total.add(pilotExpense{Wall: arm.Wall, CPU: arm.CPU, Device: arm.Device, Peak: arm.Peak}))
		}
	}
	id := report.Receipt
	report.Receipt = artifact.ID{}
	if total != (pilotCost{Device: 573_919_003_548, Wall: 1_840_162_798_387, CPU: 595_323_333_000, Peak: 24_531_150_464}) ||
		id.DigestHex() != "955a125b3f27470d2b807c7f6bdb9cd91bf3ec55d13cad69609465af3b7dc279" ||
		id != testcheck.Must(artifact.JSONID(artifact.KindEvidence, report))(t) {
		t.Fatal("altered probe receipt", id)
	}
	t.Logf("eight edits and two recoveries plus four independent judgments cost %+v", total)
}
