package landing

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
	"overgo/internal/testskip"
)

// TestEveryLaneRunsThroughOneRunner holds the one run of a lane test that the gate's lanes and the re-test share
// (RunLaneTest) to one judgment (testevidence.RequiredPass): a test that passes passes, covered where its module is
// given so its reach names what it executed, and uncovered where none is; one that declares itself inapplicable here
// is neither a pass nor a failure; a skip that declares no reason fails, as a failure does; a lane command without
// -json, as the re-test's, is read by its events all the same; and a package run whole is judged by the tests the
// lane's prefix names alone. The re-test had parsed each step's arguments back to judge it, and the gate had read go
// test's exit alone, so a skip the re-test failed had passed the gate.
func TestEveryLaneRunsThroughOneRunner(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "work/work.go", "package work\n\n// Double doubles.\nfunc Double(x int) int { return 2 * x }\n")
	testcheck.WriteTextFile(t, root, "work/work_test.go", "package work\n\nimport \"testing\"\n\n"+
		"func TestDoubles(t *testing.T) {\n\tif Double(2) != 4 {\n\t\tt.Fatal(\"no\")\n\t}\n}\n\n"+
		"func TestSkips(t *testing.T) { t.Skip(\"elsewhere\") }\n\n"+
		fmt.Sprintf("func TestDeclared(t *testing.T) {\n\tt.Attr(%q, %q)\n\tt.Skip(%q)\n}\n\n", testskip.Key, testskip.KindInapplicable, testskip.Inapplicable+": a card this host lacks")+
		"func TestFails(t *testing.T) { t.Fatal(\"broken\") }\n")
	lane := CycleLane{Name: "models", Command: []string{"test", "-count=1"}}
	run := func(module, test string, lane CycleLane) (LaneTestRun, error) {
		return RunLaneTest(t.Context(), LaneTest{Root: root, Module: module, Scratch: t.TempDir(), Lane: lane, Package: "./work", Test: test, Environment: os.Environ()})
	}
	passed, err := run("fixture", "TestDoubles", lane)
	if err != nil || passed.ReachErr != nil || !slices.Contains(passed.Reach.Functions, "work/work.go Double") {
		t.Fatalf("a passing test ran %+v, %v; want it passed, its reach naming Double", passed.Reach, err)
	}
	if uncovered, err := run("", "TestDoubles", lane); err != nil || uncovered.ReachErr == nil {
		t.Fatalf("a test whose module is not given ran %v with reach error %v; want it passed and uncovered", err, uncovered.ReachErr)
	}
	if _, err := run("fixture", "TestDeclared", lane); !errors.Is(err, testevidence.ErrInapplicable) {
		t.Fatalf("a test declaring itself inapplicable ended %v; want it inapplicable", err)
	}
	for _, test := range []string{"TestSkips", "TestFails"} {
		if _, err := run("fixture", test, lane); err == nil || errors.Is(err, testevidence.ErrInapplicable) || !strings.Contains(err.Error(), test) {
			t.Errorf("%s ended %v; want it failed by name", test, err)
		}
	}
	lane.TestPrefix = "TestDoubles"
	if _, err := run("fixture", "", lane); err != nil {
		t.Fatalf("a package run whole by the lane's prefix ended %v; want its prefixed test passed and the others not run", err)
	}
}

// TestRegistryAndTestEditsRetainEveryAffectedCase distinguishes registering a
// constructor from calling it, with an eager catalog as a positive control.
func TestRegistryAndTestEditsRetainEveryAffectedCase(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	writeModule(t, root, map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n",
		"media/catalog.go": `package media

import "sync"

func picture() int { return 1 }
func diffusion() int { return 2 }
func selectOne(i int) int {
	return []func() int{sync.OnceValue(picture), sync.OnceValue(diffusion)}[i]()
}
func eager() int { return []int{picture(), diffusion()}[0] }
`,
		"media/catalog_test.go": `package media

import "testing"

func TestPicture(t *testing.T) { if selectOne(0) != 1 { t.Fatal("picture") } }
func TestDiffusion(t *testing.T) { if selectOne(1) != 2 { t.Fatal("diffusion") } }
func TestEager(t *testing.T) { if eager() != 1 { t.Fatal("eager") } }
`,
	})
	for _, c := range []struct {
		test               string
		picture, diffusion bool
	}{{"TestPicture", true, false}, {"TestDiffusion", false, true}, {"TestEager", true, true}} {
		ran := testcheck.Must(RunLaneTest(t.Context(), LaneTest{
			Root: root, Module: "fixture", Scratch: t.TempDir(), Environment: os.Environ(),
			Lane:    CycleLane{Name: "catalog", Command: []string{"test", "-count=1"}},
			Package: "./media", Test: c.test,
		}))(t)
		testcheck.NoError(t, ran.ReachErr)
		if slices.Contains(ran.Reach.Functions, "media/catalog.go picture") != c.picture ||
			slices.Contains(ran.Reach.Functions, "media/catalog.go diffusion") != c.diffusion {
			t.Errorf("%s reached %q, want picture=%t and diffusion=%t", c.test, ran.Reach.Functions, c.picture, c.diffusion)
		}
	}
	const file = "media/catalog_test.go"
	before := newTreeAt(t.Context(), root, "")
	source := testcheck.Must(before.read(file))(t)
	changed := newTreeAt(t.Context(), t.TempDir(), "")
	proposal := replaceOnce(t, string(source), "selectOne(1) != 2", "selectOne(1) != 3")
	testcheck.WriteTextFile(t, changed.root, file, proposal)
	affected, whole, err := changedTests(before, changed, file, source, []byte(proposal), true)
	if err != nil || whole || !slices.Equal(affected, []string{"TestDiffusion"}) {
		t.Fatalf("test change reached %v, whole package %t: %v", affected, whole, err)
	}
}

// TestALandingLaneRecordsWhatEachTestExecuted verifies that the landing records, under the commit it lands as, what
// each lane test that passed executed, as the re-test runner does (one-rule-decides-what-runs/lane-tests-recorded):
// the test that calls the package's function has it among its functions; the one that calls nothing keeps the machine
// it ran on alone, a profile naming no function being none of what ran (SQA-678), so its package reach judges it on that
// machine and a driver, toolkit or cuDNN change owes it (SQA-769); and a failing test refuses the lane with no record of
// its own.
func TestALandingLaneRecordsWhatEachTestExecuted(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "work/work.go", "package work\n\n// Double doubles.\nfunc Double(x int) int { return 2 * x }\n")
	tool := filepath.Join(t.TempDir(), "browser")
	testcheck.NoError(t, os.WriteFile(tool, []byte("#!/bin/sh\n"), 0o700))
	testcheck.WriteTextFile(t, root, "work/work_test.go", fmt.Sprintf(`package work

import ("os"; "testing")

func TestDoubles(t *testing.T) {
	if Double(2) != 4 { t.Fatal("no") }
	if path := os.Getenv(%q); path != "" {
		file, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0)
		if err != nil { t.Fatal(err) }
		if _, err := file.WriteString(%q); err != nil { t.Fatal(err) }
		if err := file.Close(); err != nil { t.Fatal(err) }
	}
}
func TestNothing(t *testing.T) { _ = t.Name() }
func TestFails(t *testing.T) { t.Fatal("broken") }
`, dataroot.ReadsEnvironment, "runtime:"+tool+"\n"))
	l := &landing{Options: Options{Repo: root, Log: io.Discard}, scratch: t.TempDir()}
	lane := CycleLane{Name: "webui", Command: []string{"test", "-json", "-count=1"}}
	testcheck.Must(l.laneTestRuns(t.Context(), lane, os.Environ(), "./work", []string{"TestDoubles", "TestNothing"}, nil))(t)
	if _, err := l.laneTestRuns(t.Context(), lane, os.Environ(), "./work", []string{"TestFails"}, nil); err == nil || !strings.Contains(err.Error(), "TestFails") {
		t.Fatalf("a failing test passed its lane (%v); want it refused by name", err)
	}
	kept := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(kept, processlock.StateDirectory), 0o700))
	l.home = trunkAt(t, kept)
	testcheck.NoError(t, l.recordPasses(t.Context(), "landed"))
	passes := testcheck.Must(plan.ReadTestResults(l.home))(t)
	used, other := passes["fixture/work TestDoubles"], passes["fixture/work TestNothing"]
	if used.Lane != lane.Name || used.Reads[tool] != testcheck.Must(plan.RuntimeDigest(tool))(t) || other.Lane != lane.Name || len(other.Reads) != 0 {
		t.Fatalf("lane results did not keep each test's own runtime reads: %+v", passes)
	}
	testcheck.NoError(t, os.WriteFile(tool, []byte("#!/bin/sh\nexit 0\n"), 0o700))
	current := matchingData(nil).holds
	if current(used) || !current(other) {
		t.Error("a replaced runtime must invalidate only its consumer")
	}
	testcheck.NoError(t, l.recordReaches("landed"))
	reaches := testcheck.Must(plan.ReadTestReach(l.home))(t)
	if doubles := reaches[plan.PassedTest("fixture/work", "TestDoubles")]; doubles.Commit != "landed" || !slices.Contains(slices.Collect(doubles.Functions()), "work/work.go Double") {
		t.Fatalf("the reaches kept read %+v; want TestDoubles to have executed Double, at the landed commit", reaches)
	}
	if nothing := reaches[plan.PassedTest("fixture/work", "TestNothing")]; nothing.Commit != "landed" || nothing.Machine != plan.MachineIdentity() || nothing.Spawns || len(nothing.Executed) > 0 {
		t.Errorf("TestNothing, which executed nothing, left the record %+v; want the machine it ran on alone, at the landed commit", nothing)
	}
	if reach, recorded := reaches[plan.PassedTest("fixture/work", "TestFails")]; recorded {
		t.Errorf("TestFails, which did not pass, left a record %+v", reach)
	}
}

// TestBrowserProcessWallSeparatesTestTime checks a saved browser pass
// against independent package, subtest and process clocks.
func TestBrowserProcessWallSeparatesTestTime(t *testing.T) {
	t.Parallel()
	l := &landing{Options: Options{Repo: t.TempDir(), Log: io.Discard}, home: trunkAt(t, t.TempDir())}
	// A short test can round to zero. Replay a measured pass to distinguish
	// it from the package, a child and an unrelated same-named test.
	const events = `{"Time":"2026-01-01T00:00:00Z","Action":"run","Package":"fixture/other","Test":"TestMeasured"}
{"Time":"2026-01-01T00:00:10Z","Action":"pass","Package":"fixture/other","Test":"TestMeasured","Elapsed":10}
{"Time":"2026-01-01T00:00:10Z","Action":"run","Package":"fixture/work","Test":"TestMeasured"}
{"Time":"2026-01-01T00:00:10Z","Action":"run","Package":"fixture/work","Test":"TestMeasured/child"}
{"Time":"2026-01-01T00:00:11Z","Action":"pass","Package":"fixture/work","Test":"TestMeasured/child","Elapsed":1}
{"Time":"2026-01-01T00:00:12Z","Action":"pass","Package":"fixture/work","Test":"TestMeasured","Elapsed":1.25}
{"Time":"2026-01-01T00:00:13Z","Action":"pass","Package":"fixture/work","Elapsed":3}
`
	timing := plan.BrowserTiming{Startup: time.Second, Setup: 2 * time.Second, Process: 4 * time.Second, Coverage: time.Millisecond}
	measured := LaneTestRun{Browser: timing, Report: testcheck.Must(testevidence.GoTestJSONReport(events))(t)}
	const key = "fixture/work TestMeasured"
	l.keepLanePass(key, "webui", measured)
	testcheck.NoError(t, l.recordPasses(t.Context(), "landed"))
	passes := testcheck.Must(plan.ReadTestResults(l.home))(t)
	if got := passes[key].Wall; got != 1250*time.Millisecond {
		t.Fatalf("recorded %s for the measured test, want 1.25s", got)
	}
	if got := passes[key].Browser; got != timing {
		t.Fatalf("browser clocks after reading the result = %+v, want %+v", got, timing)
	}
}

// TestInapplicabilityCannotHideUnreadableCoverage holds what a declared inapplicability keeps to what its run read, as
// both runners keep it (RunLaneTest, SQA-817). A test whose guard declares it inapplicable keeps its guard and the
// machine it ran on: that reach holds across a change to code it never ran, so the card's turn is not spent to skip
// again, and is owed by a change to its guard, by one to its test's package and on another machine. A test whose
// coverage names nothing keeps the machine alone, unread as any result's whose coverage is, and its lane's package
// reach judges it (fallbackNamesNothing): no inapplicability stands in for coverage that was not read.
func TestInapplicabilityCannotHideUnreadableCoverage(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	declare := fmt.Sprintf("\tt.Attr(%q, %q)\n\tt.Skip(%q)\n", testskip.Key, testskip.KindInapplicable, testskip.Inapplicable+": a card this host lacks")
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "work/work.go", "package work\n\n// Double doubles.\nfunc Double(x int) int { return 2 * x }\n")
	testcheck.WriteTextFile(t, root, "work/guard.go", "package work\n\nimport \"testing\"\n\n// Require declares the test inapplicable here.\nfunc Require(t testing.TB) {\n"+declare+"}\n")
	testcheck.WriteTextFile(t, root, "work/work_test.go", "package work\n\nimport \"testing\"\n\n"+
		"func TestGuarded(t *testing.T) {\n\tRequire(t)\n\t_ = Double(2)\n}\n\nfunc TestBare(t *testing.T) {\n"+declare+"}\n")
	lane := CycleLane{Name: "models", Command: []string{"test", "-count=1"}}
	run := func(test string) LaneTestRun {
		t.Helper()
		ran, err := RunLaneTest(t.Context(), LaneTest{Root: root, Module: "fixture", Scratch: t.TempDir(), Lane: lane, Package: "./work", Test: test, Environment: os.Environ()})
		if !errors.Is(err, testevidence.ErrInapplicable) {
			t.Fatalf("%s ended %v; want it declared inapplicable", test, err)
		}
		return ran
	}
	guarded, bare, machine := run("TestGuarded"), run("TestBare"), plan.MachineIdentity()
	if guarded.ReachErr != nil || guarded.Reach.Machine != machine || !slices.Contains(guarded.Reach.Functions, "work/guard.go Require") ||
		slices.Contains(guarded.Reach.Functions, "work/work.go Double") {
		t.Fatalf("the guarded inapplicability keeps %+v (%v); want its guard alone and the machine it ran on", guarded.Reach, guarded.ReachErr)
	}
	if bare.ReachErr == nil || bare.Reach.Machine != machine || len(bare.Reach.Functions) != 0 || bare.Reach.Spawns {
		t.Fatalf("the inapplicability whose coverage names nothing keeps %+v (%v); want it unread, the machine it ran on alone", bare.Reach, bare.ReachErr)
	}
	kept := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(kept, processlock.StateDirectory), 0o700))
	trunk := trunkAt(t, kept)
	result := plan.TestResult{Commit: "skipped", Lane: lane.Name, Inapplicable: true}
	elsewhere := guarded.Reach
	elsewhere.Machine = "another machine"
	reaches := map[string]plan.ExecutedReach{"TestGuarded": guarded.Reach, "TestBare": bare.Reach, "TestElsewhere": elsewhere}
	for test, reach := range reaches {
		reach.Commit = result.Commit
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{plan.PassedTest("fixture/work", test): reach}))
	}
	judged := func(test string, change func(codeChanges)) (ReachFallback, string) {
		t.Helper()
		changed := codeChanges{functions: map[string]bool{}, packages: map[string]bool{}, testPackages: map[string]bool{}, testEntries: map[string]bool{}}
		change(changed)
		judge := testcheck.Must(executedReach(func(string) (codeChanges, error) { return changed, nil }, trunk))(t)
		key := plan.PassedTest("fixture/work", test)
		holds := StillHolds(t.Context(), kept, map[string]plan.TestResult{key: result}, func() (string, error) { return "", nil }, changedPaths(func(string) (codeChanges, error) { return changed, nil }), judge, nil)
		got := holds(lane.Name, "./work", key)
		return got.Fallback, got.Due
	}
	for _, check := range []struct {
		name, test string
		change     func(codeChanges)
		due        string
	}{
		{"a change to a function it never ran", "TestGuarded", func(c codeChanges) { c.functions["work/work.go Double"] = true }, ""},
		{"a change to its guard", "TestGuarded", func(c codeChanges) { c.functions["work/guard.go Require"] = true }, "function changed, work/guard.go Require"},
		{"a change to its test's package", "TestGuarded", func(c codeChanges) { c.testPackages["work"] = true }, "test package changed, ./work"},
		{"no change, on another machine", "TestElsewhere", func(codeChanges) {}, "machine changed"},
	} {
		if fallback, due := judged(check.test, check.change); fallback != "" || due != check.due {
			t.Errorf("after %s, got fallback %q and reason %q, want its reach to decide with reason %q", check.name, fallback, due, check.due)
		}
	}
	if fallback, due := judged("TestBare", func(codeChanges) {}); fallback != fallbackNamesNothing || due != "" {
		t.Errorf("missing coverage gave fallback %q and reason %q, want package reach to decide", fallback, due)
	}
}

// TestAReplayNeedsTheCurrentDraw checks that an archive stays readable
// through a runtime edit while its claim expires with the live path.
func TestAReplayNeedsTheCurrentDraw(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	const pkg, test = "overgo/cmd/evaluate", "TestH3StillNative"
	const file = "internal/latentimage/h3_draw.go"
	const stream = "internal/graphruntime/block_stream.go"
	const validation, archive = "overgo/cmd/validate", "TestCompositeRecipeMemoryBudgets"
	const budget, generate = "internal/devicebudget/devicebudget.go", "internal/inference/runner_generation.go"
	const bound = "package devicebudget\nfunc Bound() int {return 1}\n"
	const runner = "package inference\ntype Runner struct{}\nfunc (*Runner) Generate() int {return 1}\n"
	const block = "package graphruntime\ntype BlockStreamer struct{}\nfunc (*BlockStreamer) ForEachBlock() int {return 1}\n"
	const mux = "internal/latentvideo/fl2va_clip.go"
	const clip = "package latentvideo\ntype FL2VAOutput struct{}\nfunc (FL2VAOutput) mux() int {return 1}\nfunc other() int {return 3}\n"
	writeModule(t, root, map[string]string{
		"go.mod":     "module overgo\n\ngo 1.26\n",
		".gitignore": "/.overgo-runtime/\n",
		stream:       block,
		mux:          clip,
		"internal/mediacapability/packed_video_model_test.go": "package mediacapability\nfunc TestFL2VACompiledGeneration() {}\n",
		budget: bound, generate: runner,
		"cmd/validate/recipe_memory_model_test.go":  "package main\nfunc TestCompositeRecipeMemoryBudgets() {}\n",
		"internal/server/models_from_files_test.go": "package server\nfunc TestModelsRunFromTheirOwnFiles() {}\n",
		file:                                   "package latentimage\nfunc DrawH3() int {return 1}\n",
		"internal/latentimage/z_model_test.go": "package latentimage\nfunc TestCPUOffloadStaysWithinVRAMAndMatchesResident() {}\nfunc TestZImageCappedCaptionChange() {}\n",
		"internal/latentvideo/v_model_test.go": "package latentvideo\nfunc TestFL2VAStreamedVelocity() {}\n",
		"cmd/evaluate/still_model_test.go":     "package main\nfunc TestLiveFlowDraws() {}\nfunc TestH3LiveDraw() {}\nfunc TestAvatarSchedulingTradeoff() {}\nfunc TestAvatarEngineComparison() {}\nfunc TestH3StillNative() {}\nfunc TestPackedHeldoutQuality() {}\nfunc TestFlux2Klein4BReferenceAndQualityVerdict() {}\nfunc TestZImageTurboReferenceParity() {}\nfunc TestEncoderStageShareAgainstBaseline() {}\nfunc TestVideoOffloadStaysWithinVRAMAndMatchesResident() {}\n",
	})
	git("add", ".")
	git("commit", "-qm", "draw")
	trunk := trunkAt(t, root)
	head := git("rev-parse", "HEAD")
	replay, live := plan.PassedTest(pkg, test), plan.PassedTest(pkg, "TestH3LiveDraw")
	pass := plan.TestResult{Commit: head, Lane: "models", Reads: map[string]string{}}
	results := map[string]plan.TestResult{replay: pass, live: pass}
	// A quality replay has no draw of its own and cannot borrow H3's.
	archives := []string{"TestAvatarEngineComparison", "TestPackedHeldoutQuality", "TestFlux2Klein4BReferenceAndQualityVerdict", "TestZImageTurboReferenceParity", "TestEncoderStageShareAgainstBaseline", "TestVideoOffloadStaysWithinVRAMAndMatchesResident"}
	for _, name := range archives {
		key := plan.PassedTest(pkg, name)
		results[key] = pass
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: {Commit: head, Machine: plan.MachineIdentity(), Functions: []string{"cmd/evaluate/still_model_test.go " + name}}}))
	}
	grant := func(want bool, functions ...string) {
		t.Helper()
		run := plan.ExecutedReach{Commit: head, Machine: plan.MachineIdentity(), Functions: functions}
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{live: run}))
		if current := testcheck.Must(CurrentPasses(t.Context(), root, trunk, results))(t); current(pkg, test) != want {
			t.Fatalf("current with %v, want %t", functions, want)
		}
	}
	grant(false, "cmd/evaluate/h3_render.go evaluationTools.checkH3")
	grant(false, file+" DrawH3")
	draw := []string{file + " DrawH3", "internal/latentimage/h3_vae.go h3Encode"}
	grant(true, draw...)
	current := testcheck.Must(CurrentPasses(t.Context(), root, trunk, results))(t)
	for _, name := range archives {
		if current(pkg, name) {
			t.Fatalf("credited %s without the live draws", name)
		}
	}
	const video = "TestVideoOffloadStaysWithinVRAMAndMatchesResident"
	const z = "TestZImageTurboReferenceParity"
	cover := func(key string, functions ...string) {
		results[key] = pass
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{
			key: {Commit: head, Machine: plan.MachineIdentity(), Functions: functions},
		}))
		current = testcheck.Must(CurrentPasses(t.Context(), root, trunk, results))(t)
	}
	const avatar = "overgo/cmd/evaluate TestAvatarSchedulingTradeoff"
	const render = "internal/latentvideo/realita.go realitaConditioning.stream"
	cover(avatar, render)
	if current(pkg, "TestAvatarEngineComparison") {
		t.Fatal("credited the saved avatar comparison without decoding any frames")
	}
	cover(avatar, render, "internal/latentvideo/realita_video.go RealitaVideoDecoder.Push")
	if !current(pkg, "TestAvatarEngineComparison") {
		t.Fatal("the native avatar stream and decoder should cover the comparison")
	}
	cover("overgo/cmd/evaluate TestLiveFlowDraws", "internal/latentimage/klein_draw.go KleinDenoiser.Draw", "internal/latentimage/zimage_draw.go turboSession.Draw")
	if current(pkg, z) || !current(pkg, "TestEncoderStageShareAgainstBaseline") {
		t.Fatal("resident draw should cover only the resident comparison")
	}
	cover("overgo/internal/latentvideo TestFL2VAStreamedVelocity", "internal/latentvideo/fl2va_stream.go fl2vaDiT.prepareStream", "internal/latentvideo/fl2va_stream.go fl2vaDiT.execute", stream+" BlockStreamer.ForEachBlock")
	if current(pkg, video) {
		t.Fatal("streaming alone credited a delivered WebM")
	}
	const delivery = "overgo/internal/mediacapability TestFL2VACompiledGeneration"
	stages := []string{
		"internal/mediacapability/video_cuda.go latentVideoGeneration",
		"internal/latentvideo/fl2va_text.go fl2vaTextStream.encode",
		"internal/latentimage/h3_qwen_vision.go h3QwenStream.vision",
		"internal/latentvideo/fl2va_generate.go FL2VAOutput.sample",
		"internal/latentvideo/fl2va_vae.go FL2VAOutput.decodeVideo",
		"internal/latentvideo/fl2va_audio.go audioDecoder.bigVGAN",
		mux + " FL2VAOutput.mux",
	}
	for i, stage := range stages {
		cover(delivery, slices.Delete(slices.Clone(stages), i, i+1)...)
		if current(pkg, video) {
			t.Fatalf("credited delivery without %s", stage)
		}
	}
	cover(delivery, stages...)
	for _, edit := range []string{"return 3", "return 1"} {
		testcheck.WriteTextFile(t, root, mux, strings.Replace(clip, edit, "return 2", 1))
		current = testcheck.Must(CurrentPasses(t.Context(), root, trunk, results))(t)
		if current(pkg, video) != (edit == "return 3") || !current(pkg, "TestEncoderStageShareAgainstBaseline") {
			t.Fatalf("after replacing %s in %s video=%t stages=%t", edit, mux, current(pkg, video), current(pkg, "TestEncoderStageShareAgainstBaseline"))
		}
	}
	testcheck.WriteTextFile(t, root, mux, clip)
	cover("overgo/internal/latentimage TestCPUOffloadStaysWithinVRAMAndMatchesResident", "internal/latentimage/zimage_draw.go turboSession.Draw", stream+" BlockStreamer.ForEachBlock", stream+" BlockStreamer.Park", stream+" BlockStreamer.Resume")
	if !current(pkg, z) || !current(pkg, video) {
		t.Fatal("missing offload credit")
	}
	cover(plan.PassedTest(validation, archive), "cmd/validate/recipe_memory_model_test.go "+archive)
	if current(validation, archive) {
		t.Fatal("credited the memory table without capped images or text serving")
	}
	cover("overgo/internal/latentimage TestZImageCappedCaptionChange", budget+" Bound", "internal/latentimage/zimage_draw.go turboSession.Draw", "internal/latentimage/zimage_denoiser.go turboSession.newZImageDenoiser")
	cover("overgo/internal/server TestModelsRunFromTheirOwnFiles", budget+" Bound", generate+" Runner.Generate")
	if !current(validation, archive) {
		t.Fatal("missing memory table credit with all four live paths")
	}
	for path, src := range map[string]string{budget: bound, generate: runner} {
		testcheck.WriteTextFile(t, root, path, strings.Replace(src, "return 1", "return 2", 1))
		current = testcheck.Must(CurrentPasses(t.Context(), root, trunk, results))(t)
		if current(validation, archive) {
			t.Fatalf("memory table survived a change to %s", path)
		}
		testcheck.WriteTextFile(t, root, path, src)
	}
	testcheck.WriteTextFile(t, root, stream, strings.Replace(block, "return 1", "return 2", 1))
	current = testcheck.Must(CurrentPasses(t.Context(), root, trunk, results))(t)
	if current(validation, archive) || current(pkg, z) || current(pkg, video) || !current(pkg, "TestEncoderStageShareAgainstBaseline") {
		t.Fatalf("streaming edit Z %t, video %t, stages %t, live %t", current(pkg, z), current(pkg, video), current(pkg, "TestEncoderStageShareAgainstBaseline"), current(pkg, "TestLiveFlowDraws"))
	}
	testcheck.WriteTextFile(t, root, stream, block)
	delete(results, live)
	grant(false, draw...)
	results[live] = pass
	testcheck.WriteTextFile(t, root, plan.Path, "{}")
	grant(true, draw...)
	testcheck.WriteTextFile(t, root, file, "package latentimage\nfunc DrawH3() int {return 2}\n")
	grant(false, draw...)
}
