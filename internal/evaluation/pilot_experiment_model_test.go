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
