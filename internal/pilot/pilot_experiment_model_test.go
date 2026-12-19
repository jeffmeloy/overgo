//go:build modeltest

package pilot

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/hfbpe"
	"overgo/internal/hfconvert"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/roundoff"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/tensorstats"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// studyBytes opens only the exported experiment files. A separate command
// reconstructs the published receipt from the store without loading either model.
func studyBytes(t *testing.T, name string, replays ...string) []byte {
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
	return data
}

func studyReading[T any](t *testing.T, name string, replays ...string) T {
	t.Helper()
	data := studyBytes(t, name, replays...)
	var out T
	testcheck.NoError(t, strictjson.DecodeBytes(data, &out))
	return out
}

// TestMOSSFollowUpSearchReplaysAgainstFixedOrderOnFreshFamilies replays the six-arm pass and the six fresh families.
func TestMOSSFollowUpSearchReplaysAgainstFixedOrderOnFreshFamilies(t *testing.T) {
	// Serial: recordedDevelopment changes directory to read the kernel manifest.
	judged := studyReading[PilotJudgments](t, "judgments", "judgments-replay")
	comparison := studyReading[ComparisonResult](t, "comparison-result", "comparison-replay", "comparison-host")
	type recordedJudge interface {
		replayPlan(evaluation.MediaRuntime) (artifact.ID, error)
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

	dev, slice := recordedDevelopment(t)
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

// recordedDevelopment reconstructs the original open cases and their paired families.
func recordedDevelopment(t *testing.T) (MOSSDevelopment, ControlSlice) {
	t.Helper()
	t.Chdir(testcheck.RepoRoot(t))
	dev := testcheck.Must(nativeDevelopment(testcheck.Must(dataroot.Resolve())(t)))(t)
	// The prior native assessment retained only the joint objective.
	in := dev.inputs
	in.Protocol.Progression = in.Protocol.Progression[2:]
	slice := testcheck.Must(FreezeControlSlice(in))(t)
	if len(slice.Cases(composition.FitView)) != 20 || len(dev.Draws) != 10 || len(dev.comparison) != 12 || slice.Declaration.AuditReader != AuditReaderRefused {
		t.Fatal("changed study split or audit access")
	}
	return dev, slice
}

// TestMOSSCalibrationKeepsControlsAndRenderedRowsPaired recomputes the
// comparisons and charges from the frozen search and every development
// answer, including failures. The audit stays sealed.
func TestMOSSCalibrationKeepsControlsAndRenderedRowsPaired(t *testing.T) {
	// Serial: recordedDevelopment changes directory to read the kernel manifest.
	_, slice := recordedDevelopment(t)
	search := studyReading[PilotSearch](t, "search", "search-replay")
	const prefix = "platokeys-0749065b/"
	prep := studyReading[TemplateCalibration](t, prefix+"prepared", prefix+"prepared-replay")
	id := prep.Receipt
	prep.Receipt = artifact.ID{}
	if id.DigestHex() != "f8ef0ece8aef6e38b3adff06ef1731e9cea87973ef26d17e55bce29a517d3e35" ||
		id != testcheck.Must(artifact.JSONID(artifact.KindEvidence, prep))(t) || prep.Build != "93687a43937fe794bdce1db39bce10ecc90d95c9" ||
		prep.Search != search.Receipt || search.Slice != slice.Declaration.ID || prep.Cap != search.Cap || prep.PublishedKey != publishedRidgeDigest ||
		prep.Requests.DigestHex() != "f0d6abfac7777852fdc2002f54f1e500b1469586158cbb242f498d02d1b5f7e1" {
		t.Fatal("changed preparation or search", id)
	}
	prep.Receipt = id
	fit := prep.Fit
	if fit.Content != 256 || fit.All != 456 || fit.Prefix != 6 || len(fit.Trials) != 12 || fit.Best < 0 || fit.Best >= 12 || fit.Trials[fit.Best].Alpha != 0.3 {
		t.Fatal("changed fit", fit)
	}
	rows := testcheck.Must(prep.rows())(t)
	names := []string{"content", "all", "published-format", "published-2b", "cached-native"}
	var p drawPanel
	seen := map[artifact.ID]bool{}
	for i, r := range rows {
		if seen[r] || i >= len(names) {
			t.Fatal("unexpected projection", i, r)
		}
		seen[r] = true
		p.report.Arms = append(p.report.Arms, projectionArm{Name: names[i], Rows: r})
	}
	if len(rows) != len(names) || len(prep.Captures) != 2 {
		t.Fatal("missing projection or capture", rows)
	}
	base, cache := prep.Arms[4].Errors, prep.Arms[6].Errors
	if prep.CacheBytes != 212992 || base.Negative.Rows != 10 || base.Prefix.Rows != 30 || base.Content.Rows != 122 || base.Suffix.Rows != 70 || base.All.Rows != 232 ||
		cache.Content != base.Content || cache.Suffix != base.Suffix || cache.Negative.Relative != 0 || cache.Prefix.Relative != 0 || cache.All.Relative >= base.All.Relative {
		t.Fatal("changed cache or denominators", base, cache)
	}
	setup := pilotCost{Wall: prep.Wall, CPU: prep.CPU}
	for i, c := range prep.Captures {
		if c.Width != []int{2048, 2560}[i] || c.Positions != []int{232, 688}[i] || c.FitPositions != []int{0, 256}[i] ||
			c.Stage.Kind() != artifact.KindEvidence || c.Attempts != 1 || c.Reused || c.Device <= 0 || c.Peak == 0 {
			t.Fatal("missing capture or unaccounted attempt", c)
		}
		testcheck.NoError(t, setup.add(pilotExpense{Wall: c.Wall, CPU: c.CPU, Device: c.Device, Peak: c.Peak}))
	}
	historical := studyReading[PilotDraws](t, "draws-pilot")
	controls := studyReading[PilotJudgments](t, "judgments", "judgments-replay")
	drawn := studyReading[PilotDraws](t, prefix+"draws", prefix+"draws-replay")
	if drawn.Witness != historical.Witness || len(drawn.Draws) != 50 || len(historical.Draws) != 60 || len(controls.Arms) != 6 {
		t.Fatal("changed render population or controls")
	}
	exports := map[artifact.ID]artifact.ID{}
	for i, d := range drawn.Draws {
		n := historical.Draws[i%10]
		if n.Arm != "native" || d.Arm != names[i/10] || d.Seed != n.Seed || d.Case != n.Case || d.Request != n.Request ||
			d.Run.Kind() != artifact.KindRun || d.Run == n.Run || seen[d.Run] || (d.Failure == "") != (d.Image.Kind() == artifact.KindOutput) {
			t.Fatal("unpaired draw or failure", i)
		}
		switch d.Arm {
		case "published-format":
			exports[d.Case] = d.Image
		case "cached-native":
			if exported, ok := exports[d.Case]; !ok || exported == d.Image {
				t.Fatal("missing matched export or unchanged cache output", i)
			}
		}
		seen[d.Run] = true
	}
	report := studyReading[TemplateResult](t, prefix+"result", prefix+"result-replay")
	q := QualifiedRelease{slice: slice}
	replayed := testcheck.Must(q.templateResult(p, pilotPass{Draws: historical, Judged: controls}, prep, drawn, report.Judged, setup))(t)
	replayed.Receipt = testcheck.Must(artifact.JSONID(artifact.KindEvidence, replayed))(t)
	if !reflect.DeepEqual(replayed, report) {
		t.Fatal("changed paired verdict, charge or receipt", replayed.Receipt, report.Receipt)
	}
	if report.Receipt.DigestHex() != "0f26a417f1a4255189d16215c3565a07c44d02aa35f0487d60cc6e3a0df75db8" {
		t.Fatal("changed calibration result", report.Receipt)
	}
	// Spatial, photo, joint and failed counts on the same ten requests.
	for i, want := range [][4]int{
		{6, 0, 0, 0}, // content
		{7, 0, 0, 0}, // all
		{7, 0, 0, 0}, // published-format
		{4, 5, 1, 0}, // published-2b
		{8, 0, 0, 0}, // cached-native
	} {
		a := report.Judged.Arms[i]
		if [4]int{a.Spatial, a.Photo, a.Joint, a.Failed} != want {
			t.Fatal("changed development counts", a.Arm, a.Spatial, a.Photo, a.Joint, a.Failed)
		}
		t.Logf("%s of 10 spatial %d photo %d joint %d failed %d", a.Arm, a.Spatial, a.Photo, a.Joint, a.Failed)
	}
}

// checkMemoryPrompts compares visible-word addresses before chat formatting.
// The Hugging Face tokenizers disagree on the period followed by a newline.
// The emitted keys and spans must match across both token streams.
func checkMemoryPrompts(t *testing.T, suite evaluation.GeneratedAnswerSuite) {
	t.Helper()
	type trace struct {
		pieces [][]int
		keys   [][]tokenizer.MemoryKey
	}
	var prior trace
	for _, model := range []struct{ name, tokenizer, input string }{
		{"Qwen2.5-0.5B", "47ec9be242d3ef39b9c97ac0a3f06c1752f061b234e295bc0a2842067a3fe4f9", "6d1069299dd3db8bf1d21dc689232b090231e6479be33e211e2d5d56a7e20d06"},
		{"Qwen3.5-4B", "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42", "52e77e9588d506ebebe854644b2ab6c5f3382e167896aeaba4aa63e5613ea29c"},
	} {
		dir := filepath.Join(testcheck.Must(dataroot.Resolve())(t).Models, model.name)
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(dir, "tokenizer.json")))(t).DigestHex() != model.tokenizer {
			t.Fatal("changed tokenizer", model.name)
		}
		tok := testcheck.Must(hfbpe.Load(dir))(t)
		var current trace
		var terms, split int
		for i, c := range suite.Cases {
			ids := testcheck.Must(tok.Encode(c.Prompt))(t)
			current.pieces = append(current.pieces, ids)
			var prefix tokenizer.MemoryPrefix
			var keys []tokenizer.MemoryKey
			var end int
			for j, piece := range testcheck.Must(tok.TokenBytes(ids))(t) {
				if !strings.HasPrefix(c.Prompt[end:], string(piece)) {
					t.Fatal("changed prompt bytes", model.name, c.Name, j)
				}
				end += len(piece)
				testcheck.NoError(t, prefix.Scan(c.Prompt[:end], j+1 == len(ids), func(k tokenizer.MemoryKey) { keys = append(keys, k) }))
			}
			if end != len(c.Prompt) || len(keys) == 0 {
				t.Fatal("incomplete prompt", c.Name)
			}
			current.keys = append(current.keys, keys)
			terms += len(keys)
			if prior.keys != nil {
				if !slices.Equal(keys, prior.keys[i]) {
					t.Fatal("tokenization changed visible memory", c.Name)
				}
				if len(ids) != len(prior.pieces[i]) {
					split++
				}
			}
		}
		// Reference IDs come from tokenizers.Tokenizer.encode on the same 25 strings.
		if testcheck.Must(artifact.JSONID(artifact.KindFile, current.pieces))(t).DigestHex() != model.input || terms != 1425 || prior.keys != nil && split != 20 {
			t.Fatal("changed tokenizer controls", model.name, terms, split)
		}
		prior = current
	}
}

// checkMemoryTargetReference compares the exact chat IDs and completions
// with Transformers 5.14.1 in FP16 on Qwen2.5-0.5B (weights 88c14255).
// This base model missed even the five supplied originals in both engines.
func checkMemoryTargetReference(t *testing.T, suite evaluation.GeneratedAnswerSuite, report evaluation.GeneratedAnswerReport) [][]tokenizer.TokenID {
	t.Helper()
	root := testcheck.Must(dataroot.Resolve())(t)
	raw := testcheck.Must(os.ReadFile(root.References("memory-qwen25-88c14255.json")))(t)
	if artifact.SHA256Hex(raw) != "4098b5927d48ebdf53078d931164deed1828503d078a2714df112da2558239c7" {
		t.Fatal("changed upstream memory answers")
	}
	var reference struct {
		Transformers, Torch, Dtype, Weights, Tokenizer, Suite string
		Cases                                                 []struct {
			Tokens []tokenizer.TokenID
			Raw    string
		}
	}
	testcheck.NoError(t, strictjson.DecodeBytes(raw, &reference))
	if len(reference.Cases) != len(suite.Cases) || reference.Suite != artifact.SHA256Hex(studyBytes(t, "text/memory-pair-43cac0dba175")) {
		t.Fatal("reference used a different question set")
	}
	reader := testcheck.Must(inference.OpenPromptReader(root.ResolveModelPath("Qwen2.5-0.5B"), hfconvert.OpenDirectory))(t)
	defer func() { testcheck.NoError(t, reader.Close()) }()
	var tokens [][]tokenizer.TokenID
	for i, c := range suite.Cases {
		prompt := testcheck.Must(modelapi.FormatUserTurn(reader, c.Prompt, false))(t)
		ids := testcheck.Must(reader.GenerationTokens(prompt, true))(t)
		answer, want := report.Observations[i], reference.Cases[i]
		if len(ids) != answer.Prompt || !slices.Equal(ids, want.Tokens) || answer.Raw != want.Raw {
			t.Fatal("reference chat IDs or greedy answer differ", c.Name)
		}
		tokens = append(tokens, want.Tokens)
	}
	return tokens
}

// TestReleasedMemoryControlsBindBothModelsAndEveryAnswer replays the
// development panel from immutable records without generating new answers.
func TestReleasedMemoryControlsBindBothModelsAndEveryAnswer(t *testing.T) {
	t.Parallel()
	const pair = "text/memory-pair-43cac0dba175"
	suite := studyReading[evaluation.GeneratedAnswerSuite](t, pair, pair+"-replay")
	profile := studyReading[memoryProfile](t, pair+"-profile")
	pinned := testcheck.Must(artifact.JSONID(artifact.KindProfile, profile))(t)
	if pinned.DigestHex() != "8cc9da3bb2876ba9b4e5f0f4354cbba6928ac4dff62dd6c548c9af8f6b677bab" ||
		suite.Source != pinned.String() || len(suite.Cases) != 25 || len(profile.Cases) != 30 || !slices.Equal(profile.Selected, []int{0, 1, 2, 3, 4}) {
		t.Fatal("changed requests, families or retrieval selections", pinned)
	}
	checkMemoryPrompts(t, suite)
	type baseline struct {
		Inputs   MemoryEvaluations `json:"inputs"`
		Build    string            `json:"build"`
		Families int               `json:"families"`
		Requests int               `json:"requests_per_model"`
		Gallery  RetrievalCost     `json:"gallery"`
		Target   memoryReading     `json:"target"`
		Donor    memoryReading     `json:"donor"`
	}
	result := studyReading[struct {
		Receipt artifact.ID `json:"receipt"`
		Study   baseline    `json:"study"`
	}](t, "text/memory-baseline", "text/memory-baseline-replay")
	b := result.Study
	if result.Receipt.DigestHex() != "d429f5b9657c1b7efafb8868881ecee80c1f28dc8f8cd57095ebae1b57068a44" ||
		result.Receipt != testcheck.Must(artifact.JSONID(artifact.KindEvidence, b))(t) || b.Inputs.Profile != pinned ||
		b.Build != "3fe91a11663cf020b58ba077b6fcf87eeb0628b7" || b.Requests != len(suite.Cases) || b.Families != len(profile.Selected) || b.Gallery != profile.Gallery ||
		b.Inputs.Target == b.Inputs.Donor || b.Target.Evidence == b.Donor.Evidence {
		t.Fatal("changed memory baseline, models or shared charges", result.Receipt)
	}
	env := testcheck.Must(runrecord.ParseEnvironment(studyBytes(t, "text/memory-environment")))(t)
	if env.ID != profile.Environment {
		t.Fatal("changed execution environment", env.ID)
	}
	compiled := testcheck.Must(evaluation.CompileGeneratedAnswer(suite))(t)
	for _, arm := range []struct {
		name                         string
		record, recipeID, definition artifact.ID
		reading                      memoryReading
	}{
		{"target", b.Inputs.Target, profile.TargetRecipe, profile.TargetDefinition, b.Target},
		{"donor", b.Inputs.Donor, profile.DonorRecipe, profile.DonorDefinition, b.Donor},
	} {
		prefix := "text/memory-" + arm.name + "-"
		ev := testcheck.Must(evaluation.ParseEvaluationEvidence(studyBytes(t, prefix+"evidence")))(t)
		rec := testcheck.Must(runrecord.ParseEvaluation(studyBytes(t, prefix+"record")))(t)
		run := testcheck.Must(runrecord.ParseRun(studyBytes(t, prefix+"run")))(t)
		report := studyReading[evaluation.GeneratedAnswerReport](t, prefix+"report")
		reportID := testcheck.Must(artifact.JSONID(artifact.KindEvaluation, report))(t)
		plan := testcheck.Must(evaluation.BindGeneratedAnswer(compiled, evaluation.ExactAuthorities{
			ModelDefinition: arm.definition, RuntimeRecipe: arm.recipeID, CodeCommit: profile.Build, Environment: env, Execution: profile.Execution,
		}))(t)
		if ev.ID != arm.reading.Evidence || ev.ModelDefinition != arm.definition || ev.Recipe != arm.recipeID || arm.reading.Recipe != arm.recipeID ||
			ev.Environment != env.ID || ev.CodeCommit != profile.Build || ev.Plan != plan.Identity() || ev.Dataset != plan.Dataset() ||
			ev.Report != reportID || report.Plan != ev.Plan || report.Dataset != ev.Dataset ||
			ev.Evaluation != arm.record || rec.ID != arm.record || rec.Recipe != ev.Recipe || rec.Dataset != ev.Dataset || rec.Verification != "verified" ||
			len(rec.Metrics) != 1 || rec.Metrics[0].Name != "accuracy" || rec.Metrics[0].Value != report.Accuracy {
			t.Fatal("changed model, cases, scorer or verification", arm.name)
		}
		if run.ID != ev.Run || rec.Run != run.ID || run.Recipe != ev.Recipe || run.Environment != env.ID || run.CodeCommit != profile.Build ||
			run.Outcome != runrecord.OutcomeSucceeded || !slices.Contains(run.Inputs, ev.Plan) || !slices.Contains(run.Outputs, ev.Report) ||
			run.MeasuredNS == 0 || run.MeasuredNS != arm.reading.Measured {
			t.Fatal("changed execution or cost", arm.name)
		}
		scores, prompt, generated, err := memoryScores(suite, report, profile.Cases)
		testcheck.NoError(t, err)
		if arm.name == "target" {
			checkMemoryTargetReference(t, suite, report)
		}
		// Retrieval selected the original document for each family. The
		// donor followed every supplied number, including the distractors.
		want := map[string]int{"native": 0, "shuffled": 0, "original": 0, "retrieved": 0, "relevant": 0, "irrelevant": 0}
		if arm.name == "donor" {
			for _, role := range []string{"original", "retrieved", "relevant", "irrelevant"} {
				want[role] = b.Families
			}
		}
		if !reflect.DeepEqual(scores, want) || ev.Resources == nil || ev.Resources.Scope.Attempt != run.ID {
			t.Fatal("changed development counts or isolated measurement", arm.name, scores)
		}
		if wall, ok := ev.Resources.Measure(runrecord.ResourceWallNS); !ok || wall != run.MeasuredNS {
			t.Fatal("wrong measured duration", arm.name, wall)
		}
		if !reflect.DeepEqual(scores, arm.reading.Correct) || prompt != arm.reading.Prompt || generated != arm.reading.Generated {
			t.Fatal("wrong answers or charges", arm.name, scores, prompt, generated)
		}
	}
}

type memoryReport struct {
	Version       uint16
	Plan, Dataset artifact.ID
	Observations  []struct {
		Name   string
		Values []float64
		Mass   float64
	}
	Mean float64
}

// memoryReadout verifies the complete binding of an exported continuation
// report, including model, inputs, metric, measured run and report bytes.
func memoryReadout(t *testing.T, raw []byte, profile memoryProfile, count int, commit, base, digest string, recipe, definition artifact.ID) (memoryReport, uint64) {
	t.Helper()
	env := testcheck.Must(runrecord.ParseEnvironment(studyBytes(t, "text/memory-environment")))(t)
	if env.ID != profile.Environment {
		t.Fatal("changed memory environment")
	}
	plan := testcheck.Must(evaluation.CompileSuite(raw, evaluation.ExactAuthorities{
		ModelDefinition: definition, RuntimeRecipe: recipe, Environment: env, CodeCommit: commit, Execution: profile.Execution,
	}))(t).Plan()
	rec := testcheck.Must(runrecord.ParseEvaluation(studyBytes(t, base+"-record")))(t)
	run := testcheck.Must(runrecord.ParseRun(studyBytes(t, base+"-run")))(t)
	data := studyBytes(t, base+"-report")
	var report memoryReport
	testcheck.NoError(t, strictjson.DecodeBytes(data, &report))
	if rec.ID.DigestHex() != digest || rec.Run != run.ID || rec.Verification != "verified" || rec.Recipe != recipe ||
		rec.Dataset != plan.Dataset() || report.Plan != plan.Identity() || report.Dataset != plan.Dataset() ||
		report.Version != artifact.InitialDocumentVersion || len(report.Observations) != count ||
		len(rec.Metrics) != 1 || rec.Metrics[0].Name != "positive-probability-mass" || rec.Metrics[0].Value != report.Mean {
		t.Fatal("changed readout evidence", base, plan.Identity(), rec.ID)
	}
	if run.Recipe != recipe || run.CodeCommit != commit || run.Environment != env.ID ||
		run.Outcome != runrecord.OutcomeSucceeded || run.MeasuredNS == 0 || !slices.Equal(run.Inputs, []artifact.ID{plan.Identity()}) ||
		len(run.Outputs) != 1 || run.Outputs[0].Kind() != artifact.KindEvaluation || run.Outputs[0].DigestHex() != artifact.SHA256Hex(data) {
		t.Fatal("changed readout run or charge", base, run.ID)
	}
	return report, run.MeasuredNS
}

// TestMemoryReadoutPairsCorrectionWithIrrelevantEdits checks whether a
// model can rank two supplied case numbers without generating a reply.
// The choices differ only in the final digit. The greedy panel used the
// same fifteen prompts, with five free and five shuffled requests extra.
func TestMemoryReadoutPairsCorrectionWithIrrelevantEdits(t *testing.T) {
	t.Parallel()
	const commit = "b9b35f577fe4311f6a1717b511fce08c61622ea4"
	raw := studyBytes(t, "text/continuation")
	if artifact.SHA256Hex(raw) != "440f6821f6ac35eeb8f8e9fd848d9338b0a909a98fd89a198d834b1016269676" {
		t.Fatal("changed continuation panel")
	}
	var suite evaluation.ProbabilityMassSuite
	testcheck.NoError(t, strictjson.DecodeBytes(raw, &suite))
	const pair = "text/memory-pair-43cac0dba175"
	greedy := studyReading[evaluation.GeneratedAnswerSuite](t, pair)
	profile := studyReading[memoryProfile](t, pair+"-profile")
	pinned := testcheck.Must(artifact.JSONID(artifact.KindProfile, profile))(t)
	if len(suite.Cases) != 15 || len(greedy.Cases) != 25 ||
		greedy.Source != pinned.String() || pinned.DigestHex() != "8cc9da3bb2876ba9b4e5f0f4354cbba6928ac4dff62dd6c548c9af8f6b677bab" {
		t.Fatal("changed environment or controls")
	}
	root := testcheck.Must(dataroot.Resolve())(t)
	prefixes := checkMemoryTargetReference(t, greedy, studyReading[evaluation.GeneratedAnswerReport](t, "text/memory-target-report"))
	ref := testcheck.Must(os.ReadFile(root.References("memory-qwen25-mass-88c14255.json")))(t)
	if artifact.SHA256Hex(ref) != "9b82aed4184522a83c92787c86357403c9794b3e193c0536270073dbf817388c" {
		t.Fatal("changed Transformers reference")
	}
	var reference struct {
		Transformers, Torch, Dtype, Suite string
		Rows                              []struct {
			Name    string
			Answers [][]tokenizer.TokenID
			Values  []float64
			Mass    float64
		}
	}
	testcheck.NoError(t, strictjson.DecodeBytes(ref, &reference))
	if reference.Suite != artifact.SHA256Hex(raw) || len(reference.Rows) != len(suite.Cases) {
		t.Fatal("unpaired reference")
	}
	reader := testcheck.Must(inference.OpenPromptReader(root.ResolveModelPath("Qwen2.5-0.5B"), hfconvert.OpenDirectory))(t)
	defer func() { testcheck.NoError(t, reader.Close()) }()
	for i, c := range suite.Cases {
		g, want := greedy.Cases[i], reference.Rows[i]
		prompt := testcheck.Must(modelapi.FormatUserTurn(reader, c.Prompt, false))(t)
		prefix, ids, err := reader.ContinuationTokens(prompt, c.Candidates, true)
		testcheck.NoError(t, err)
		if want.Name != c.Name || !slices.Equal(prefix, prefixes[i]) || !reflect.DeepEqual(ids, want.Answers) || len(want.Values) != 2 {
			t.Fatal("changed prompt or candidate tokens", c.Name)
		}
		original := suite.Cases[i-i%3]
		family, _, _ := strings.Cut(original.Name, "/")
		role := []string{"original", "relevant", "irrelevant"}[i%3]
		if c.Name != family+"/"+role || g.Name != c.Name || g.Prompt != c.Prompt ||
			len(c.Candidates) != 2 || !slices.Equal(c.Candidates, original.Candidates) ||
			!slices.Equal(c.Positive, []bool{i%3 != 1, i%3 == 1}) ||
			!slices.Equal(g.Answers, []string{c.Candidates[slices.Index(c.Positive, true)]}) {
			t.Fatal("changed pair or answer", c.Name)
		}
	}
	for _, arm := range []struct {
		base, digest       string
		recipe, definition artifact.ID
	}{
		{"text/continuation", "00edee75c861c44cec630a6d3e67107f3ee61d58ab4b526d459bbfc81fa8f4df", profile.DonorRecipe, profile.DonorDefinition},
		{"text/memory-readout", "e5fcb1d6aa4a566871fefc9fcbbe9636918f051602ffb3b58fc6eaece79610f9", profile.TargetRecipe, profile.TargetDefinition},
	} {

		report, measured := memoryReadout(t, raw, profile, len(suite.Cases), commit, arm.base, arm.digest, arm.recipe, arm.definition)

		var mass, totalError, marginError, probError float64
		var counts [3]int
		for i, o := range report.Observations {
			c := suite.Cases[i]
			if o.Name != c.Name || len(o.Values) != 2 {
				t.Fatal("changed continuation scores", i)
			}
			diff := o.Values[0] - o.Values[1]
			sign := 1.0
			if c.Positive[1] {
				sign = -1
			}
			if sign*diff > 0 {
				counts[i%3]++
			}
			if !(o.Mass >= 0 && o.Mass <= 1) || math.Abs(o.Mass-1/(1+math.Exp(-sign*diff))) > roundoff.F64Epsilon {
				t.Fatal("changed conditional mass", o.Name)
			}
			mass += o.Mass
			if arm.recipe == profile.TargetRecipe {
				want := reference.Rows[i]
				refMargin := want.Values[0] - want.Values[1]
				if diff*refMargin <= 0 {
					t.Errorf("changed preference at %s", o.Name)
				}
				for k, v := range o.Values {
					totalError = max(totalError, math.Abs(v-want.Values[k]))
				}
				marginError = max(marginError, math.Abs(diff-refMargin))
				probError = max(probError, math.Abs(o.Mass-want.Mass))
			}
		}
		if mass/float64(len(report.Observations)) != report.Mean || counts != [3]int{5, 5, 5} {
			t.Fatal("changed supplied facts, corrections or controls", arm.base, counts, report.Mean)
		}
		t.Logf("%s correct by condition %v, mean %.9f, ns %d", arm.base, counts, report.Mean, measured)
		if arm.recipe == profile.TargetRecipe {
			t.Logf("FP16 reference max absolute differences in score %.9g, margin %.9g and probability %.9g", totalError, marginError, probError)
		}
	}
}

// TestFrozenWeightAuditReplaysWithoutCardOrNewDraws reconstructs the
// sealed pairs, charges and verdict from the independent host replay.
func TestFrozenWeightAuditReplaysWithoutCardOrNewDraws(t *testing.T) {
	// Serial: HeldoutTIFA checks the manifest relative to the repository.
	t.Chdir(testcheck.RepoRoot(t))
	roots := testcheck.Must(dataroot.Resolve())(t)
	const dir = "weight-1c4c6dda/"
	a := studyReading[WeightAudit](t, dir+"result", dir+"result-replay")
	drawn := studyReading[PilotDraws](t, dir+"draws")
	fit := studyReading[PilotWeight](t, "weight-span-9b22f29a3eb2", "weight-span-9b22f29a3eb2-replay")
	panel := studyReading[artifact.ID](t, "weight-panel-a32236c87dc5", "weight-panel-a32236c87dc5-replay")
	if !reflect.DeepEqual(a.Draws, drawn) || drawn.Projection != panel || fit.Package == nil || a.Package != fit.Package.Receipt ||
		a.Ranks != [2]int{64, 48} || a.Ranks != [2]int{fit.TeacherRank, fit.Rank} || a.Cap != 3_376_123_682_844 ||
		a.Renderer != "62d4239504069c14d063d64fa49d89c59690428d" || a.Build != "b5b1d60943dd78579caa2a9a12c79e54fb095a4f" ||
		a.Estimator.DigestHex() != "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378" {
		t.Fatal("changed inputs, rank, cap, renderer or judge")
	}
	selected := studyReading[TIFASample](t, "weight-panel-a32236c87dc5-selection")
	sample := testcheck.Must(HeldoutTIFA(roots.Dataset("tifa_v1.0", "tifa_v1.0_question_answers.json"), roots, selected.Cases, selected.Seed))(t)
	var p weightPanel
	var err error
	p.Depth, p.Retention, p.SourceSeeds, err = sample.weightDraws(sample.remaining)
	testcheck.NoError(t, err)
	pairs, total, err := p.weightPairs(drawn)
	testcheck.NoError(t, err)
	if sample.Selection != selected.Selection || len(pairs) != 10 || len(drawn.Draws) != 25 || len(a.Previews) != 15 || len(a.Depth) != 5 || len(a.Retention) != 5 {
		t.Fatal("changed or incomplete weight sample")
	}
	var serving [2]pilotCost
	for _, pair := range pairs {
		for k, d := range pair {
			testcheck.NoError(t, serving[k].add(d.pilotExpense))
		}
	}
	for i, d := range a.Depth {
		if d.Family != p.Depth[i].Family || d.Pixels != 1048576 || d.Missing != "" {
			t.Fatal("changed depth population", i, d)
		}
		for j, original := range [3]PilotDraw{drawn.Draws[i], pairs[i][0], pairs[i][1]} {
			v := a.Previews[i*3+j]
			if v.Arm != original.Arm || v.Case != original.Case || v.Seed != original.Seed || !v.Image.Valid() {
				t.Fatal("unpaired preview", i, j)
			}
			testcheck.NoError(t, total.add(v.pilotExpense))
		}
	}
	for _, j := range a.Judged {
		if !j.Plan.Valid() || !j.Report.Valid() || j.Device <= 0 {
			t.Fatal("missing judgment")
		}
		testcheck.NoError(t, total.add(j.pilotExpense))
	}
	for i, r := range a.Retention {
		if d := p.Retention[i]; r.Family != d.Family || r.Count != len(d.Item.Questions) || len(r.Accepted[0]) != r.Count || len(r.Accepted[1]) != r.Count {
			t.Fatal("retention family lost questions", i)
		}
	}
	probe := studyReading[ProbeResult](t, "probe-result", "probe-replay")
	var capture pilotCost
	for _, d := range probe.Draws.Draws {
		if d.Arm == fit.Site+"/ridge" || d.Arm == fit.Site+"/shuffled-match" {
			testcheck.NoError(t, capture.add(d.pilotExpense))
		}
	}
	if probe.Receipt != fit.Probe || capture.Device <= 0 || a.Capture != capture || a.Fit != (pilotCost{Wall: fit.Wall, CPU: fit.CPU}) ||
		a.Serving != serving || a.Cost != total || total.Device != 1856975582037 || total.Peak != 24746528768 || total.Failures != 0 {
		t.Fatal("changed shared, serving or audit charge", capture, serving, total)
	}
	receipt := a.Receipt
	a.Receipt = artifact.ID{}
	a.verdict()
	if receipt.DigestHex() != "e3e9bbe19bb2d2bd6205e346a0e93f286fe71ab1ec33d6a4397d19476d6fd954" || receipt != testcheck.Must(artifact.JSONID(artifact.KindEvidence, a))(t) ||
		a.Order != (weightTest{Wins: 3, Losses: 2, Ties: 0, Missing: 0, Families: 5, Tail: 0.5}) || a.Answers != (weightTest{Wins: 0, Losses: 0, Ties: 34, Missing: 0, Families: 5, Tail: 1}) || a.Decision != "inconclusive depth change" {
		t.Fatal("changed paired evidence", receipt, a.Order, a.Answers, a.Decision)
	}
	t.Log(a.Summary())
}

// TestMatchedDonorScreenReplaysAllThreeArms reconstructs the development
// verdict from the original requests and three newly judged projections.
func TestMatchedDonorScreenReplaysAllThreeArms(t *testing.T) {
	// Serial: recordedDevelopment changes directory to read the kernel manifest.
	panel, slice := recordedDevelopment(t)
	const prefix = "matched-donors/"
	parent := studyReading[TemplateCalibration](t, "platokeys-0749065b/prepared")
	prep := studyReading[TemplateCalibration](t, prefix+"prepared", prefix+"prepared-replay")
	receipt := prep.Receipt
	prep.Receipt = artifact.ID{}
	if receipt != testcheck.Must(artifact.JSONID(artifact.KindEvidence, prep))(t) || prep.Build != "ae30af4737d1dd2a740150658d206e6bd7aff02d" ||
		prep.Parent != parent.Receipt || prep.Search != parent.Search || prep.Cap != parent.Cap || prep.Requests != parent.Requests ||
		prep.PublishedKey != publishedRidgeDigest || prep.CacheBytes != 0 {
		t.Fatal("changed matched donor preparation", receipt)
	}
	prep.Receipt = receipt
	rows := testcheck.Must(prep.rows())(t)
	p := drawPanel{}
	for i, name := range []string{"published-2b", "matched-2b", "matched-4b"} {
		if prep.Arms[i].Name != name || prep.Arms[i].Errors.All.Rows != 232 {
			t.Fatal("changed conditioning panel", i)
		}
		for _, old := range parent.Arms {
			if old.Rows == rows[i] {
				t.Fatal("reused historical projection", name)
			}
		}
		p.report.Arms = append(p.report.Arms, projectionArm{Name: name, Rows: rows[i]})
	}
	got := replayTemplateDraws(t, prefix, slice, p, parent, prep)
	wantCost := pilotCost{Wall: 1660949292379, CPU: 1606612285000, Device: 1576696063556, Peak: 24746578816}
	if got.Donors == nil || got.Donors.Questions != 20 || len(got.Donors.Effects) != 2 ||
		got.Receipt.DigestHex() != "549516c4a36778224c53151d8eaf83529cad78b4ae5455c423d9437c5adb6e26" ||
		got.Cost != wantCost || got.Cap != 3376123682844 || got.Overrun != 0 {
		t.Fatal("changed costs or verdict", got.Receipt)
	}
	check := func(v evaluation.PresetVerdict, wins, losses, ties uint64, tail float64) {
		t.Helper()
		if v.Media != 5 || v.Wins != wins || v.Losses != losses || v.Ties != ties || v.Tail != tail {
			t.Fatal("changed paired family result", v)
		}
	}
	key, donor := got.Donors.Effects[0], got.Donors.Effects[1]
	check(key.Spatial, 5, 0, 5, .03125)
	check(key.Photo, 0, 5, 5, 1)
	check(key.Joint, 0, 1, 9, 1)
	check(donor.Spatial, 1, 3, 6, .9375)
	check(donor.Photo, 0, 0, 10, 1)
	check(donor.Joint, 0, 0, 10, 1)
	check(got.Paired[1].Swaps, 3, 1, 6, .375)
	want := [][4]int{{4, 5, 1, 0}, {9, 0, 0, 0}, {7, 0, 0, 0}}

	recountDrawAnswers(t, panel, prefix, got, got.Donors.Correct, got.Donors.Questions, want)
}

func replayTemplateDraws(t *testing.T, prefix string, slice ControlSlice, p drawPanel, parent, prep TemplateCalibration) TemplateResult {
	t.Helper()
	setup := pilotCost{Wall: prep.Wall, CPU: prep.CPU}
	for i, c := range prep.Captures {
		if c.Attempts != 1 || c.Stage == parent.Captures[i].Stage {
			t.Fatal("missing capture attempt", c)
		}
		testcheck.NoError(t, setup.add(pilotExpense{Wall: c.Wall, CPU: c.CPU, Device: c.Device, Peak: c.Peak}))
	}
	prior := pilotPass{Draws: studyReading[PilotDraws](t, "draws-pilot"), Judged: studyReading[PilotJudgments](t, "judgments", "judgments-replay")}
	var replay []string
	if prep.Bridge == nil && prep.Cross == nil {
		replay = []string{prefix + "draws-replay"}
	}
	draws := studyReading[PilotDraws](t, prefix+"draws", replay...)
	if draws.Witness != prior.Draws.Witness || len(draws.Draws) != 10*len(p.report.Arms) {
		t.Fatal("incomplete matched image pass")
	}
	report := studyReading[TemplateResult](t, prefix+"result", prefix+"result-replay")
	q := QualifiedRelease{slice: slice}
	got := testcheck.Must(q.templateResult(p, prior, prep, draws, report.Judged, setup))(t)
	got.Receipt = testcheck.Must(artifact.JSONID(artifact.KindEvidence, got))(t)

	if !reflect.DeepEqual(got, report) || got.Judged.Judge != prior.Judged.Judge {
		t.Fatal("changed independent judgments, charges or verdict", got.Receipt, report.Receipt)
	}
	return got
}

func recountDrawAnswers(t *testing.T, panel MOSSDevelopment, prefix string, got TemplateResult, correct map[string]int, total int, want [][4]int) {
	t.Helper()
	draws := got.Draws
	if len(want) != len(got.Judged.Arms) || total != 2*len(panel.Draws) || len(correct) != len(want) {
		t.Fatal("missing answers or questions")
	}
	for i, arm := range got.Judged.Arms {
		n := len(panel.Draws)
		reading, suite, err := panel.questions(draws.Draws[i*n:(i+1)*n], got.Judged.Judge)
		testcheck.NoError(t, err)
		answers := studyReading[evaluation.GeneratedAnswerReport](t, prefix+arm.Arm+"-answers")
		if answers.Plan != arm.Plan || testcheck.Must(artifact.JSONID(artifact.KindEvaluation, answers))(t) != arm.Report ||
			len(answers.Observations) != len(suite.Cases) || len(suite.Cases) != 2*(n-reading.Failed) {
			t.Fatal("changed independent answers", arm.Arm)
		}
		// Recount each raw letter with the source choices in their frozen
		// order. The correct photo answer changes letters across families.
		letters := map[string]bool{}
		for j, c := range suite.Cases {
			o := answers.Observations[j]
			if o.Name != c.Name || len(c.Answers) != 1 || o.Generated != 1 || o.Probability == nil ||
				o.Accepted != strings.EqualFold(strings.TrimSpace(o.Raw), c.Answers[0]) {
				t.Fatal("changed question, response or score", arm.Arm, c.Name)
			}
			if j%2 == 0 {
				letters[c.Answers[0]] = true
			}
		}
		testcheck.NoError(t, reading.score(suite.Cases, answers.Observations))
		if [4]int{reading.Spatial, reading.Photo, reading.Joint, reading.Failed} != want[i] ||
			!letters["A"] || !letters["B"] || !slices.Equal(reading.Cases, arm.Cases) ||
			correct[arm.Arm] != reading.Spatial+reading.Photo || reading.Spatial != arm.Spatial || reading.Photo != arm.Photo || reading.Joint != arm.Joint || reading.Failed != arm.Failed {
			t.Fatal("changed question order, paired answers or denominators", arm.Arm)
		}
		t.Logf("%s spatial %d photo %d joint %d failed %d of %d, full TIFA %d/%d, soft %.6f", arm.Arm, reading.Spatial, reading.Photo, reading.Joint, reading.Failed, n, correct[arm.Arm], total, answers.Soft)
	}
}

// TestMemorySourceRequiresUnaidedAdvantage compares whole numbers on
// the original development prompts, including native and wrong documents.
func TestMemorySourceRequiresUnaidedAdvantage(t *testing.T) {
	t.Parallel()
	const pair = "text/memory-pair-43cac0dba175"
	profile := studyReading[memoryProfile](t, pair+"-profile")
	greedy := studyReading[evaluation.GeneratedAnswerSuite](t, pair)
	raw := studyBytes(t, "text/recall/controls")
	var suite evaluation.ProbabilityMassSuite
	testcheck.NoError(t, strictjson.DecodeBytes(raw, &suite))
	empty := suite
	empty.Cases = nil
	if artifact.SHA256Hex(raw) != "aef6859916a78249a47bae87b93da56791053df68a7d8bb579fe8ecaf641d0b8" ||
		suite.Normalization != "sum" || suite.Source != profile.Controls.String() || len(suite.Cases) != 25 ||
		!reflect.DeepEqual(suite, testcheck.Must(recallSuite(empty, greedy))(t)) {
		t.Fatal("changed open memory controls or answers")
	}

	type reference struct {
		Model, Torch, Transformers, Dtype, Suite, Recorder string
		Rows                                               []struct {
			Name       string
			Prefix     []tokenizer.TokenID
			Candidates []string
			Answers    [][]tokenizer.TokenID
			Scores     [][]float64
		}
	}
	rank := func(values []float64, k int) int {
		n := 1
		for j, v := range values {
			if j != k && v >= values[k] {
				n++
			}
		}
		return n
	}
	roots := testcheck.Must(dataroot.Resolve())(t)
	const commit = "eb8dc6ad54bbc262cdcd836e1d793adbd4981597"
	var net [5]int64
	for m, arm := range []struct {
		model, digest, refDigest string
		recipe, definition       artifact.ID
		native, shuffled         [5]int
	}{
		{
			model: "Qwen2.5-0.5B", recipe: profile.TargetRecipe, definition: profile.TargetDefinition,
			digest:    "b9544328ef38c4d26cd9acf2c04706f98ca99ce048a715fba55e70b490f805f6",
			refDigest: "95873d9860d775e15842f8e48ad8f60092b49e2b71d0cd8dc840ecb7ecc1db01",
			native:    [5]int{6, 4, 2, 3, 2}, shuffled: [5]int{4, 4, 4, 5, 2},
		},
		{
			model: "Qwen3.5-4B", recipe: profile.DonorRecipe, definition: profile.DonorDefinition,
			digest:    "2154705f43095356bfd0b0d63fddf05519d2e6a721b2fa27da257964b73541a8",
			refDigest: "6be0f357ddf6fbae90da2433ca38dac68c5634d52cb78c301952d723e3b34e07",
			native:    [5]int{5, 3, 1, 3, 1}, shuffled: [5]int{5, 2, 4, 3, 3},
		},
	} {
		base := "text/recall/" + arm.model
		report, measured := memoryReadout(t, raw, profile, len(suite.Cases), commit, base, arm.digest, arm.recipe, arm.definition)
		data := testcheck.Must(os.ReadFile(roots.References("memory-recall-" + arm.model + "-bd343b11.json")))(t)
		var ref reference
		testcheck.NoError(t, strictjson.DecodeBytes(data, &ref))
		if artifact.SHA256Hex(data) != arm.refDigest || ref.Model != arm.model || ref.Suite != artifact.SHA256Hex(studyBytes(t, pair)) ||
			ref.Recorder != "bd343b11d6267b3918ea4819b0caf6b06ed9695abe8397a626eee2d526f9ccf3" || ref.Torch != "2.12.0+cu126" || ref.Transformers != "5.14.1" || ref.Dtype != "float32" ||
			len(ref.Rows) != len(suite.Cases) || len(report.Observations) != len(suite.Cases) {
			t.Fatal("unbound or incomplete reference", arm.model)
		}
		reader := testcheck.Must(inference.OpenPromptReader(roots.ResolveModelPath(arm.model), hfconvert.OpenDirectory))(t)
		var count int
		var total, worst float64

		for i, c := range suite.Cases {
			r, o := ref.Rows[i], report.Observations[i]
			prompt := testcheck.Must(modelapi.FormatUserTurn(reader, c.Prompt, false))(t)
			prefix, ids, err := reader.ContinuationTokens(prompt, c.Candidates, true)
			testcheck.NoError(t, err)
			if o.Name != c.Name || r.Name != c.Name || !slices.Equal(c.Candidates, r.Candidates) || !slices.Equal(prefix, r.Prefix) || !reflect.DeepEqual(ids, r.Answers) ||
				len(ids) != len(r.Scores) || len(ids) != len(o.Values) || len(ids) != len(c.Candidates) {
				t.Fatal("changed prompts, tokens or scores", arm.model, c.Name)
			}
			k := slices.Index(c.Positive, true)
			summed := make([]float64, len(ids))
			var denominator float64
			for j, row := range r.Scores {
				if len(row) != len(ids[j]) || len(row) == 0 {
					t.Fatal("incomplete reference likelihood", c.Name, j)
				}
				for _, v := range row {
					summed[j] += v
				}
				worst = max(worst, math.Abs(summed[j]-o.Values[j]))
				denominator += math.Exp(o.Values[j] - o.Values[k])
				count++
			}
			if math.Abs(o.Mass-1/denominator) > float64(len(ids))*roundoff.F64Epsilon {
				t.Fatal("wrong whole-answer mass", c.Name)
			}
			total += o.Mass

			place := rank(o.Values, k)
			want := 1
			if i >= 15 {
				family := (i - 15) / 2
				if strings.HasSuffix(c.Name, "/native") {
					want = arm.native[family]
					if place == 1 {
						net[family] += int64(2*m - 1)
						// Ranking conditions on the shortlist. Report the absolute
						// likelihood separately, without a recall threshold.
						t.Logf("%s %s full answer probability %.8g, reference %.8g", arm.model, c.Name, math.Exp(o.Values[k]), math.Exp(summed[k]))
					}
				} else {
					want = arm.shuffled[family]
					if !strings.HasSuffix(c.Name, "/shuffled") {
						t.Fatal("changed wrong document", c.Name)
					}
				}
			}
			if other := rank(summed, k); place != want || other != place {
				t.Fatal("changed full answer rank", arm.model, c.Name, place, other, want)
			}
		}
		testcheck.NoError(t, reader.Close())
		if count != 130 || total/float64(len(suite.Cases)) != report.Mean {
			t.Fatal("changed memory results", arm.model, count)
		}
		t.Logf("%s supplied 15/15, unaided ranks %v, shuffled ranks %v, max absolute log probability difference %.6g, ns %d", arm.model, arm.native, arm.shuffled, worst, measured)
	}
	// Case numbers were assigned by the dataset. Only two families
	// separate the models and neither model generated any unaided answer.
	if net != [5]int64{0, 0, 1, 0, 1} {
		t.Fatal("changed unaided evidence", net)
	}
	t.Logf("unaided donor advantage by family %v, paired tail %g", net, tensorstats.GroupedSignTail(net[:]))
}

// TestDevelopmentJudgeDistinguishesReversedRelations uses the ten
// published development questions twice. Opposite captions in each family
// share a question and choice order. Swapping the images therefore tests
// a wrong relation without new draws or asking the judge again.
func TestDevelopmentJudgeDistinguishesReversedRelations(t *testing.T) {
	// Serial: recordedDevelopment changes directory to read the kernel manifest.
	panel, _ := recordedDevelopment(t)
	const prefix = "matched-donors/"
	prior := studyReading[TemplateResult](t, prefix+"result", prefix+"result-replay")
	id := prior.Receipt
	prior.Receipt = artifact.ID{}
	if id.String() != MatchedDonorResult || testcheck.Must(artifact.JSONID(artifact.KindEvidence, prior))(t) != id {
		t.Fatal("changed development judge or inputs")
	}
	for i, arm := range prior.Judged.Arms {
		n := len(panel.Draws)
		_, suite, err := panel.questions(prior.Draws.Draws[i*n:(i+1)*n], prior.Judged.Judge)
		testcheck.NoError(t, err)
		answers := studyReading[evaluation.GeneratedAnswerReport](t, prefix+arm.Arm+"-answers")
		if len(answers.Observations) != 2*n || len(suite.Cases) != 2*n || testcheck.Must(artifact.JSONID(artifact.KindEvaluation, answers))(t) != arm.Report || answers.Plan != arm.Plan {
			t.Fatal("changed development answers", arm.Arm)
		}
		var positive, negative [2]int
		for j, d := range panel.Draws {
			peer := panel.Draws[j^1]
			if peer.Family != d.Family || peer.Seed != d.Seed {
				t.Fatal("unpaired source", d.Item.ID)
			}
			for k, q := range d.Item.Questions {
				other := peer.Item.Questions[k]
				if q.Question != other.Question || !slices.Equal(q.Choices, other.Choices) || (q.Answer == other.Answer) != (k == 0) {
					t.Fatal("changed reversal", d.Item.ID, k)
				}
				c := suite.Cases[2*j+k]
				same, swap := answers.Observations[2*j+k], answers.Observations[2*(j^1)+k]
				if c.Name != same.Name || len(c.Answers) != 1 || same.Generated != 1 || same.Accepted != strings.EqualFold(strings.TrimSpace(same.Raw), c.Answers[0]) {
					t.Fatal("changed letter or ordering", d.Item.ID, k)
				}
				if same.Accepted {
					positive[k]++
				}
				if strings.EqualFold(strings.TrimSpace(swap.Raw), c.Answers[0]) {
					negative[k]++
				}
			}
		}
		if positive != [2]int{arm.Photo, arm.Spatial} || positive[0] != negative[0] || arm.Arm == "matched-2b" && (positive[1] != 9 || negative[1] > 1) {
			t.Fatal("lost the spatial control or discriminated on photo", arm.Arm, positive, negative)
		}
		t.Logf("%s over %d prompts, photo and spatial correct %v, reversed %v", arm.Arm, n, positive, negative)
	}
}

// TestQwen4BridgeReplaysDrawsAndDecision rebuilds the screen from the
// requests, independent judge letters and charges, including the fresh
// native draws. Earlier judgments are controls only.
func TestQwen4BridgeReplaysDrawsAndDecision(t *testing.T) {
	// Serial: recordedDevelopment changes directory to read the kernel manifest.
	panel, slice := recordedDevelopment(t)
	const prefix = "qwen4/"
	prep := studyReading[TemplateCalibration](t, prefix+"prepared", prefix+"prepared-replay")
	parent := studyReading[TemplateCalibration](t, "matched-donors/prepared")
	if prep.Bridge == nil || prep.Parent.String() != MatchedDonorResult || prep.Build != "29f3bf14865eec062441c63261e94c92ff99eeb0" || prep.Search != parent.Search || prep.Requests != parent.Requests || prep.Cap != parent.Cap || prep.Environment != parent.Environment {
		t.Fatal("changed matched setup", prep.Receipt)
	}
	rows := testcheck.Must(prep.rows())(t)
	p := drawPanel{}
	for i, name := range []string{"native", "matched-2b", "matched-4b", "published-format", "cached-native"} {
		if (i == 1 || i == 2) && rows[i] != parent.Arms[i].Rows {
			t.Fatal("different small control", name)
		}
		p.report.Arms = append(p.report.Arms, projectionArm{Name: name, Rows: rows[i]})
	}
	got := replayTemplateDraws(t, prefix, slice, p, parent, prep)
	prior := studyReading[TemplateResult](t, "matched-donors/result", "matched-donors/result-replay")
	if prior.Receipt != prep.Parent || got.Bridge == nil || got.Donors != nil || got.Receipt.DigestHex() != "bb71cec7c7d9579d5ad9eb00053c768d02e409a56440d9e3d871378d28ae19aa" {
		t.Fatal("wrong bridge result", got.Receipt)
	}
	seen := map[artifact.ID]bool{}
	for i, d := range got.Draws.Draws {
		j := i % len(panel.Draws)
		old := prior.Draws.Draws[j]
		if seen[d.Run] || d.Request != old.Request || d.Seed != old.Seed || d.Case != old.Case || d.Arm != p.report.Arms[i/len(panel.Draws)].Name {
			t.Fatal("unpaired request", i, d.Run)
		}
		seen[d.Run] = true
		if (d.Arm == "matched-2b" || d.Arm == "matched-4b") && (prior.Draws.Draws[i].Image != d.Image || prior.Draws.Draws[i].Run == d.Run) {
			t.Fatal("changed matched pixels or reused draw", i)
		}
	}
	want := [][4]int{{7, 0, 0, 0}, {9, 0, 0, 0}, {7, 0, 0, 0}, {6, 1, 0, 0}, {7, 1, 0, 0}}
	recountDrawAnswers(t, panel, prefix, got, got.Bridge.TIFA, got.Bridge.Questions, want)
	arms := got.Judged.Arms
	spatial := got.Bridge.Spatial
	if got.Bridge.Candidate != "cached-native" || got.Bridge.MayAudit || int(spatial.Wins)-int(spatial.Losses) != arms[4].Spatial-arms[0].Spatial ||
		got.Cost.Device != 2679030238188 || got.Cost.Peak != 37443092056 || got.Cost.Failures != 0 || got.Overrun != max(got.Cost.Device-got.Cap, 0) {
		t.Fatal("changed audit decision or total", got.Bridge, got.Cost)
	}
	t.Logf("current spatial %+v protected %+v cache effect %+v may audit %v cost %+v", spatial, got.Bridge.Protected, got.CacheEffect.Swaps, got.Bridge.MayAudit, got.Cost)
}

// TestMatchedKeyCrossoverPreservesInputsAndRemainingBudget checks every
// positive and empty matrix against the actual matched endpoints.
func TestMatchedKeyCrossoverPreservesInputsAndRemainingBudget(t *testing.T) {
	// Serial: recordedDevelopment changes the working directory.
	panel, slice := recordedDevelopment(t)
	if len(panel.Draws) != 10 || len(slice.Cases(composition.DevelopmentView)) != len(panel.Draws) {
		t.Fatal("changed development panel")
	}
	const prefix = "crossover/"
	prep := studyReading[TemplateCalibration](t, prefix+"prepared", prefix+"prepared-replay")
	original := studyReading[TemplateResult](t, "matched-donors/result", "matched-donors/result-replay")
	repeat := studyReading[TemplateResult](t, "qwen4/result", "qwen4/result-replay")
	parent := studyReading[TemplateCalibration](t, "matched-donors/prepared", "matched-donors/prepared-replay")
	for _, prior := range []TemplateResult{original, repeat} {
		id := prior.Receipt
		prior.Receipt = artifact.ID{}
		if !id.Valid() || id != testcheck.Must(artifact.JSONID(artifact.KindEvidence, prior))(t) {
			t.Fatal("changed prior evidence", id)
		}
	}
	left := testcheck.Must(crossingBudget(original, repeat))(t)
	c := prep.Cross
	if c == nil || original.Donors == nil || prep.Build != "f31a7a48ca2a337258284d01b53fe27e72647085" || c.Paid != original.Cost.Device || c.Source != original.Receipt || c.Source.String() != MatchedDonorResult ||
		prep.Parent != repeat.Receipt || repeat.Draws.Projection.String() != repeatedPanel || prep.Search != parent.Search || prep.Requests != parent.Requests ||
		left != 1799427619288 || prep.Cap != left || !reflect.DeepEqual(c.Controls[:], original.Judged.Arms[:2]) {
		t.Fatal("changed control pair or prior expense", prep.Receipt)
	}
	ids := testcheck.Must(prep.rows())(t)
	receipt := prep.Receipt
	prep.Receipt = artifact.ID{}
	if receipt != testcheck.Must(artifact.JSONID(artifact.KindEvidence, prep))(t) || receipt.DigestHex() != "ad222dc51898eab43a490f24cbcbe79514acff185d0026905a86bac6a3521728" {
		t.Fatal("changed frozen crossing", receipt)
	}
	prep.Receipt = receipt
	sources := [2][][]byte{studyReading[[][]byte](t, prefix+"source-0"), studyReading[[][]byte](t, prefix+"source-1")}
	p := drawPanel{}
	for i, name := range []string{"published-positive-local-empty", "local-positive-published-empty"} {
		if c.Rows[i] != parent.Arms[i].Rows || c.Rows[i] != testcheck.Must(artifact.JSONID(artifact.KindOutput, sources[i]))(t) || len(sources[i]) != 1+len(panel.Draws) {
			t.Fatal("different original matrices", i)
		}
		values := studyReading[[][]byte](t, prefix+[]string{"mixed-0", "mixed-1"}[i])
		if len(values) != len(sources[i]) || ids[i] != testcheck.Must(artifact.JSONID(artifact.KindOutput, values))(t) {
			t.Fatal("different mixed matrices", name)
		}
		for j, matrix := range values {
			from := i
			if j == 0 {
				from = 1 - i
			}
			if !bytes.Equal(matrix, sources[from][j]) {
				t.Fatal("changed conditioning", name, j)
			}
		}
		p.report.Arms = append(p.report.Arms, projectionArm{Name: name, Rows: ids[i]})
	}
	got := replayTemplateDraws(t, prefix, slice, p, parent, prep)
	wantCost := pilotCost{Wall: 1176226746257, CPU: 1079992198000, Device: 1068658417733, Peak: 24746578816}
	if got.Receipt.DigestHex() != "398bfc24700b7633a64ae2f09f5355e5814f8812dae9fd9cc22bbb0cc5cd7173" || got.Cost != wantCost || got.Cap != left || got.Overrun != 0 ||
		c.Paid+got.Cost.Device > original.Cap || got.Donors == nil || len(got.Donors.Effects) != 4 || len(got.Donors.Correct) != 4 ||
		got.Judged.Judge != original.Judged.Judge || got.Bridge != nil {
		t.Fatal("changed crossing result or budget", got.Receipt, got.Cost)
	}
	seen := map[artifact.ID]bool{}
	for _, prior := range []TemplateResult{original, repeat} {
		for _, d := range prior.Draws.Draws {
			seen[d.Run] = true
		}
	}
	for i, d := range got.Draws.Draws {
		old := original.Draws.Draws[i]
		arm := p.report.Arms[i/len(panel.Draws)]
		if seen[d.Run] || d.Run.Kind() != artifact.KindRun || d.Case != old.Case || d.Seed != old.Seed || d.Request != old.Request ||
			d.Arm != arm.Name || d.Image.Kind() != artifact.KindOutput || d.Device <= 0 || d.Failure != "" {
			t.Fatal("unpaired or repeated draw", i, d.Run)
		}
		seen[d.Run] = true
	}
	for _, a := range c.Controls {
		if got.Donors.Correct[a.Arm] != original.Donors.Correct[a.Arm] {
			t.Fatal("changed control answers", a.Arm)
		}
	}
	correct := map[string]int{}
	for _, a := range got.Judged.Arms {
		correct[a.Arm] = got.Donors.Correct[a.Arm]
	}
	want := [][4]int{{4, 5, 1, 0}, {7, 0, 0, 0}}
	recountDrawAnswers(t, panel, prefix, got, correct, got.Donors.Questions, want)

	// Count each change from its case answers independently of the
	// aggregate, including ties and both directions within each family.
	a, b := c.Controls[0], c.Controls[1]
	x, y := got.Judged.Arms[0], got.Judged.Arms[1]
	for i, pair := range [][2]PilotReading{{a, x}, {y, b}, {a, y}, {x, b}} {
		e := got.Donors.Effects[i]
		if e.From != pair[0].Arm || e.To != pair[1].Arm {
			t.Fatal("reversed comparison", i)
		}
		var counts [3][3]uint64
		families := map[string]int{}
		for j, u := range pair[0].Cases {
			v := pair[1].Cases[j]
			if u.Case != v.Case || u.Family != v.Family || u.Family == "" {
				t.Fatal("unpaired answers", i, j)
			}
			families[u.Family]++
			for k, answers := range [][2]bool{{u.Spatial, v.Spatial}, {u.Photo, v.Photo}, {u.Spatial && u.Photo, v.Spatial && v.Photo}} {
				switch {
				case answers[0] == answers[1]:
					counts[k][2]++
				case answers[1]:
					counts[k][0]++
				default:
					counts[k][1]++
				}
			}
		}
		for family, n := range families {
			if n != 2 {
				t.Fatal("incomplete swap", family, n)
			}
		}
		for k, v := range []evaluation.PresetVerdict{e.Spatial, e.Photo, e.Joint} {
			if len(families) != 5 || v.Media != 5 || [3]uint64{v.Wins, v.Losses, v.Ties} != counts[k] {
				t.Fatal("changed conditional effect", e, counts)
			}
		}
		t.Logf("%s to %s, spatial, photo and joint wins/losses/ties %v", e.From, e.To, counts)
	}
}
