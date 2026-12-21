package landing

import (
	"cmp"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/repoanalysis"
	"overgo/internal/testcheck"
)

// streamChild makes this test binary the command landing.run starts: it
// writes a result and a diagnostic and exits with the code it is given.
const streamChild = "OVERGO_LANDING_STREAM_CHILD"

// TestLandingRunKeepsEachStreamOwned holds the gate's command runner to one
// owner per stream: standard output comes back once, as the command wrote
// it, and a failure carries the diagnostic from standard error.
func TestLandingRunKeepsEachStreamOwned(t *testing.T) {
	if code := os.Getenv(streamChild); code != "" {
		fmt.Print("result")
		fmt.Fprint(os.Stderr, "diagnostic")
		exit, _ := strconv.Atoi(code)
		os.Exit(exit)
	}
	t.Parallel()
	l := &landing{Options: Options{Repo: t.TempDir()}}
	for _, code := range []string{"0", "3"} {
		output, err := l.run(t.Context(), append(os.Environ(), streamChild+"="+code), os.Args[0], "-test.run=^TestLandingRunKeepsEachStreamOwned$")
		if output != "result" {
			t.Errorf("exit %s: standard output = %q, want the result once", code, output)
		}
		if failed := code != "0"; failed != (err != nil) || failed && !strings.Contains(err.Error(), "diagnostic") {
			t.Errorf("exit %s: error = %v, want a failure to carry the diagnostic", code, err)
		}
	}
}

// writeModule writes a fixture module's files under repo.
func writeModule(t *testing.T, repo string, files map[string]string) {
	t.Helper()
	for name, content := range files {
		path := filepath.Join(repo, filepath.FromSlash(name))
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
		testcheck.NoError(t, os.WriteFile(path, []byte(content), 0o644))
	}
}

// TestLaneReachSkipsOtherPackagesTests holds a lane's reach to its closure, and
// to naming what pulled the lane in: a path in its own package or under one of
// its prefixes is named alone, production code its closure takes in is named
// with the lane's package that took it in, and of several paths the first that
// reaches it is named. A test file reaches it only from its own packages, never
// another package's, since a test file compiles only into its own test binary;
// data nested under a closure package reaches it, and a module file can move
// any lane's dependencies.
func TestLaneReachSkipsOtherPackagesTests(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod":      "module fixture\n\ngo 1.26\n",
		"a/a.go":      "package a\n\nimport \"fixture/b\"\n\nvar A = b.B\n",
		"a/a_test.go": "package a\n",
		"b/b.go":      "package b\n\nimport \"fixture/c\"\n\nvar B = c.C\n",
		"b/b_test.go": "package b\n",
		"c/c.go":      "package c\n\nvar C = 1\n",
		"d/d.go":      "package d\n",
	})
	candidate := lane{packages: []string{"./a"}, prefixes: []string{"web/"}}
	const pins = "docs/verification/exact-pins/c.json"
	const own = "docs/verification/exact-pins/a.json"
	readers := func() (*documentCensus, error) {
		return &documentCensus{reaches: map[string]repoanalysis.DocumentReach{
			pins:                  {Production: []string{"c"}},
			own:                   {Tests: []string{"a"}},
			"docs/test-only.json": {Tests: []string{"c"}},
		}}, nil
	}
	for _, name := range []string{"cuda", "red-cuda"} {
		check := lane{name: name, tags: cudaTag, packages: []string{"./a", "./d"}}
		selectLane := testcheck.Must(discover(repo, readers, check))(t)
		if got := selectLane(check, []string{pins}); !slices.Equal(got.packages, []string{"./a"}) {
			t.Errorf("%s: pin read by c selected %+v, want only its importer a", name, got)
		}
		if got := selectLane(check, []string{own}); !slices.Equal(got.packages, []string{"./a"}) {
			t.Errorf("%s: test pin in a also reached another package: %+v", name, got)
		}
		if got := selectLane(check, []string{"docs/test-only.json"}); got.by != "" {
			t.Errorf("%s: a test in c reached its importer: %+v", name, got)
		}
	}
	reaches := testcheck.Must(discover(repo, nil, candidate))(t)
	for _, change := range []struct {
		paths []string
		want  string
	}{
		{[]string{"a/a.go"}, "a/a.go"},
		{[]string{"a/a_test.go"}, "a/a_test.go"},
		{[]string{"b/b.go"}, "b/b.go through a"},
		{[]string{"c/c.go"}, "c/c.go through a"},
		{[]string{"b/b_test.go"}, ""},
		{[]string{"d/d.go"}, ""},
		{[]string{"web/page.js"}, "web/page.js"},
		// Data nested under a closure package, such as testdata or an
		// embedded recipe, reaches the lane; under another package it does
		// not.
		{[]string{"b/testdata/golden.json"}, "b/testdata/golden.json through a"},
		{[]string{"d/testdata/golden.json"}, ""},
		{[]string{"go.mod"}, "go.mod"},
		{[]string{"d/d.go", "b/b.go", "c/c.go"}, "b/b.go through a"},
	} {
		if got := reaches(candidate, change.paths).by; got != change.want {
			t.Errorf("a change to %v reached the lane for %q, want %q", change.paths, got, change.want)
		}
	}
}

// TestLaneSelectionUsesTheLaneBuildContext selects lanes in the build
// context their commands run in, once for each context the tagged lanes of
// the gate's and the cycle's tables declare. In a fixture module the lane's
// package imports a dependency only from a test file behind the lane's tags,
// and the dependency's one file carries them too: a change to either selects
// the lane, but neither the same packages listed without the tags nor
// another lane sharing the tagged listing. Unrelated documentation selects
// nothing, and a dependency the tagged build cannot load refuses the
// selection while the untagged one, which never compiles it, still lists. No
// lane's command names tags of its own: the go command takes them from the
// descriptor.
func TestLaneSelectionUsesTheLaneBuildContext(t *testing.T) {
	t.Parallel()
	var tagged []string
	for _, candidate := range hostLanes() {
		if slices.Contains(candidate.command, "-tags") {
			t.Errorf("lane %s's command names its own tags; its build context belongs in the descriptor", candidate.name)
		}
		if candidate.tags != "" && !slices.Contains(tagged, candidate.tags) {
			tagged = append(tagged, candidate.tags)
		}
	}
	if len(tagged) == 0 {
		t.Fatal("no lane builds with tags; the tagged suites would run nowhere")
	}
	for _, tags := range tagged {
		t.Run(tags, func(t *testing.T) {
			t.Parallel()
			constraint := "//go:build " + strings.ReplaceAll(tags, ",", " && ") + "\n\n"
			repo := t.TempDir()
			writeModule(t, repo, map[string]string{
				"go.mod":           "module fixture\n\ngo 1.26\n",
				"a/a.go":           "package a\n",
				"a/tagged_test.go": constraint + "package a\n\nimport _ \"fixture/b\"\n",
				"b/b.go":           constraint + "package b\n",
				"c/c.go":           "package c\n",
				"docs/notes.md":    "notes\n",
			})
			own := lane{name: "tagged", packages: []string{"./a"}, tags: tags}
			untagged := lane{name: "untagged", packages: own.packages}
			neighbour := lane{name: "neighbour", packages: []string{"./c"}, tags: tags}
			reaches := testcheck.Must(discover(repo, nil, own, untagged, neighbour))(t)
			for _, selection := range []struct {
				selected lane
				changed  string
				want     bool
			}{
				{own, "b/b.go", true},
				{own, "a/tagged_test.go", true},
				{own, "c/c.go", false},
				{own, "docs/notes.md", false},
				{untagged, "b/b.go", false},
				{untagged, "a/tagged_test.go", false},
				{neighbour, "b/b.go", false},
				{neighbour, "c/c.go", true},
			} {
				if reached := reaches(selection.selected, []string{selection.changed}).by != ""; reached != selection.want {
					t.Errorf("a change to %s selected lane %s = %t, want %t", selection.changed, selection.selected.name, reached, selection.want)
				}
			}
			writeModule(t, repo, map[string]string{"a/tagged_test.go": constraint + "package a\n\nimport _ \"fixture/missing\"\n"})
			if _, err := discover(repo, nil, own); err == nil || !strings.Contains(err.Error(), "missing") {
				t.Errorf("a dependency the tagged build cannot load: discovery error = %v, want it named", err)
			}
			if _, err := discover(repo, nil, untagged); err != nil {
				t.Errorf("the untagged build, which never compiles the tagged test, refused: %v", err)
			}
		})
	}
}

// cudaLaneFixture writes a module whose packages a and b each carry cudatest files over a shared dependency, beside a
// device package under internal/cuda, a production file quoting the tag, a test file behind CycleTags and a host-only
// command, and returns its root.
func cudaLaneFixture(t *testing.T) string {
	t.Helper()
	repo := t.TempDir()
	gated := func(name string) string {
		return "//go:build " + cudaTag + "\n\npackage " + name + "\n\nimport \"testing\"\n\nfunc TestDevice(t *testing.T) {}\n"
	}
	writeModule(t, repo, map[string]string{
		"go.mod":                         "module fixture\n\ngo 1.26\n",
		"internal/a/a.go":                "package a\n\nimport \"fixture/internal/shared\"\n\nvar A = shared.S\n",
		"internal/a/a_test.go":           gated("a"),
		"internal/a/b_test.go":           gated("a"),
		"internal/b/b.go":                "package b\n\nimport \"fixture/internal/shared\"\n\nvar B = shared.S\n",
		"internal/b/b_test.go":           gated("b"),
		"internal/shared/shared.go":      "package shared\n\nvar S = 1\n",
		"internal/other/other.go":        "package other\n",
		"internal/cuda/kernel/k.go":      "package kernel\n\nvar PTX = 1\n",
		"internal/cuda/kernel/k_test.go": gated("kernel"),
		"internal/quoting/q.go":          "package quoting\n\nconst tag = \"//go:build " + cudaTag + "\"\n",
		"internal/tagged/t_test.go":      "//go:build modeltest\n\npackage tagged\n\nimport \"testing\"\n\nfunc TestModel(t *testing.T) {}\n",
		"cmd/hostonly/h_test.go":         "package main\n",
	})
	return repo
}

// TestEveryCUDATestPackageRunsInTheCUDALane holds the cuda lane to every package one of whose test files, as this
// host builds them, builds only under cudaTag, once however many do, the device packages under internal/cuda among
// them (SQA-663: a device lane ran eleven of them as one go test, keeping no pass, reach or finished package, so each
// yield discarded its work); a production file quoting the tag and a test file behind CycleTags add none. The walk
// reads a fixture tree here, so this package's tests read none of the repository's.
func TestEveryCUDATestPackageRunsInTheCUDALane(t *testing.T) {
	t.Parallel()
	found := testcheck.Must(cudaLanePackages(cudaLaneFixture(t)))(t)
	if want := []string{"./internal/a", "./internal/b", "./internal/cuda/kernel"}; !slices.Equal(found, want) {
		t.Fatalf("the cuda lane found %q, want %q", found, want)
	}
}

// TestTheCUDALaneRunsOnlyThePackagesAChangeEnters holds the cuda lane to the packages its change can move (the
// owner's review, 2026-11-14): it ran every package of a hand-kept list and leaned on go test's cache to replay the
// rest, and a failure is never cached, so trainingworkflow's failing sampler test refused image-readings, which it
// did not enter. Of its packages a change runs those whose test closure it enters: a package's own file that one
// alone, a dependency both take in both, go.mod all, and a package none imports none, the lane unreached.
func TestTheCUDALaneRunsOnlyThePackagesAChangeEnters(t *testing.T) {
	t.Parallel()
	repo := cudaLaneFixture(t)
	found := testcheck.Must(cudaLanePackages(repo))(t)
	candidate := lane{name: "cuda", tags: cudaTag, packages: found, find: cudaLanePackages}
	reaches := testcheck.Must(discover(repo, nil, candidate))(t)
	for _, change := range []struct {
		paths []string
		want  []string
	}{
		{[]string{"internal/a/a.go"}, []string{"./internal/a"}},
		{[]string{"internal/b/b_test.go"}, []string{"./internal/b"}},
		{[]string{"internal/shared/shared.go"}, []string{"./internal/a", "./internal/b"}},
		{[]string{"go.mod"}, []string{"./internal/a", "./internal/b", "./internal/cuda/kernel"}},
		{[]string{"internal/other/other.go"}, nil},
	} {
		got := reaches(candidate, change.paths)
		if !slices.Equal(got.packages, change.want) || (got.by == "") != (change.want == nil) {
			t.Errorf("a change to %v runs %q of the cuda lane (by %q), want %q", change.paths, got.packages, got.by, change.want)
		}
	}
}

// TestLanesMeasurementLine pins the lanes stage's entry in the Measured line over fake lane results: the discovery
// time, each passed lane with how many tests it passed, a lane that read none with its time alone, and the unreached
// lanes as skipped.
func TestLanesMeasurementLine(t *testing.T) {
	t.Parallel()
	var passed []string
	for _, described := range []struct {
		name string
		wall time.Duration
		ran  laneRun
	}{
		{"models", 2 * time.Minute, laneRun{passed: []string{"overgo/internal/cuda/kernel TestKernel"}}},
		{"cuda", 30*time.Minute + time.Second, laneRun{passed: []string{"overgo/internal/hybridtrain TestTrains", "overgo/cmd/recipe TestRecipe"}}},
		{"webui", 3 * time.Second, laneRun{}},
	} {
		passed = append(passed, describeLane(described.name, described.wall, described.ran))
	}
	got := describeLanes(41200*time.Millisecond, passed, []string{"audio", "e4b"})
	want := "discovery 41.2s, models passed 2m0s, 1 test, cuda passed 30m1s, 2 tests, webui passed 3s, skipped audio e4b"
	if got != want {
		t.Errorf("lanes measurement = %q, want %q", got, want)
	}
	if got := describeLanes(900*time.Millisecond, nil, []string{"models", "cuda"}); got != "discovery 900ms, skipped models cuda" {
		t.Errorf("lanes measurement with no lane reached = %q", got)
	}
}

// TestModelsPartitionSplitsCardFromHostByImports verifies SQA-631: CycleTags
// packages whose test closures import internal/cuda/... run in models on the
// card, while host-only CycleTags packages run in models-host without the card.
func TestModelsPartitionSplitsCardFromHostByImports(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod":                         "module fixture\n\ngo 1.26\n",
		"internal/cuda/driver/driver.go": "package driver\n\nvar Ready = true\n",
		"internal/gpu/gpu_model_test.go": "//go:build modeltest\n\npackage gpu\n\nimport (\n\t\"testing\"\n\n\t_ \"fixture/internal/cuda/driver\"\n)\n\nfunc TestGPU(t *testing.T) {}\n",
		"internal/cpu/cpu_model_test.go": "//go:build integration\n\npackage cpu\n\nimport \"testing\"\n\nfunc TestCPU(t *testing.T) {}\n",
	})
	card, host, err := modelsCardPartition(repo)
	testcheck.NoError(t, err)
	if !slices.Equal(card, []string{"./internal/gpu"}) || !slices.Equal(host, []string{"./internal/cpu"}) {
		t.Fatalf("modelsCardPartition = card %v host %v, want [./internal/gpu] and [./internal/cpu]", card, host)
	}
}

// TestTheModelJourneyLaneAdmitsTheCard holds the model-journey lane to the card's switch (failure-cause/cure): its
// Library validation records and replays its suite on the card from its own test process, which the driver refuses a
// context without OVERGO_CUDA_TEST=1, so the lane that runs the journeys sets it.
func TestTheModelJourneyLaneAdmitsTheCard(t *testing.T) {
	t.Parallel()
	table := hostLanes()
	index := slices.IndexFunc(table, func(candidate lane) bool { return candidate.name == "model-journey" })
	if index < 0 || !slices.Contains(table[index].environment, cudaTestEnvironment) {
		t.Fatalf("the model-journey lane runs without %s; its Library validation is refused the card", cudaTestEnvironment)
	}
}

// TestTheJourneyLaneRunsTestByTest holds the model-journey lane to the cycle's per-test runner (SQA-665: one
// cmd/webui-lane process ran its five journeys, about 11 minutes, with no record of any, and was killed mid-run 11
// times): over a fixture tree, the lane runs each journey package alone, cmd/server among them for the reach of the
// binary the journeys build, with the cycle's tags, the card and the journeys' switch, its -run naming the journeys;
// and the lane's tests in a package are its journeys, in tagged files and untagged alike, cmd/server holding none.
func TestTheJourneyLaneRunsTestByTest(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod":                            "module fixture\n\ngo 1.26\n",
		"cmd/server/main.go":                "package main\n\nfunc main() {}\n",
		"cmd/server/main_test.go":           "package main\n\nimport \"testing\"\n\nfunc TestServes(t *testing.T) {}\n",
		"internal/server/journey_test.go":   "package server\n\nimport \"testing\"\n\nfunc TestModelJourneyFirstRun(t *testing.T) {}\n\nfunc TestWebUIBrowserPage(t *testing.T) {}\n\nfunc TestHost(t *testing.T) {}\n",
		"internal/audio/microphone_test.go": "//go:build modeltest\n\npackage audio\n\nimport \"testing\"\n\nfunc TestModelJourneyMicrophone(t *testing.T) {}\n\nfunc TestModel(t *testing.T) {}\n",
	})
	cycles := testcheck.Must(RetestLanes(t.Context(), repo))(t)
	index := slices.IndexFunc(cycles, func(cycle CycleLane) bool { return cycle.Name == "model-journey" })
	if index < 0 {
		t.Fatal("no model-journey lane")
	}
	journeys := cycles[index]
	var packages []string
	for _, pkg := range journeys.Packages {
		packages = append(packages, pkg)
		if step := journeys.Run(pkg, ""); !slices.Contains(step, CycleTags) || !slices.Contains(step, "^TestModelJourney") || slices.Contains(step, "./cmd/webui-lane") {
			t.Errorf("a journey step runs %q; want go test with the cycle's tags and -run ^TestModelJourney", step)
		}
	}
	if !slices.Equal(packages, []string{"./cmd/server", "./internal/audio", "./internal/server"}) {
		t.Fatalf("the journey lane runs packages %v one by one; want cmd/server and the two journey packages", packages)
	}
	if !slices.Contains(journeys.Environment, cudaTestEnvironment) || !slices.Contains(journeys.Environment, "OVERGO_MODEL_JOURNEY=1") {
		t.Fatalf("the journey lane runs under %v; want the card and the journeys' switch", journeys.Environment)
	}
	for pkg, want := range map[string][]string{"./internal/server": {"TestModelJourneyFirstRun"}, "./internal/audio": {"TestModelJourneyMicrophone"}, "./cmd/server": nil} {
		if got := testcheck.Must(journeys.Tests(repo, pkg))(t); !slices.Equal(got, want) {
			t.Errorf("the journey lane's tests in %s are %v; want %v", pkg, got, want)
		}
	}
}

// TestNoTestBelongsToTwoLanes holds the host's lane table to one lane for each test (SQA-768): over a fixture tree, a
// journey in a file that builds only under the cycle's tags is the model-journey lane's and no models lane's, a browser
// test the webui lane's, and a test whose file builds under the cuda lane's tags and the cycle's alike the cuda lane's,
// the first in the table; the gate's lanes and the re-test's list them alike. A declared inapplicability another lane
// kept holds for no other lane, by the rule the re-test and -lanes-passed-at read: the models lane had listed a
// journey, run it without the journeys' switch and kept it inapplicable, and the model-journey lane took that as its own
// current result.
func TestNoTestBelongsToTwoLanes(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod":                             "module fixture\n\ngo 1.26\n",
		"cmd/server/main.go":                 "package main\n\nfunc main() {}\n",
		"internal/cuda/cuda.go":              "// Package cuda is the card.\npackage cuda\n",
		"internal/webuilane/lane_test.go":    "package webuilane\n\nimport \"testing\"\n\nfunc TestWebUIBrowserLane(t *testing.T) {}\n",
		"internal/server/journey_test.go":    "package server\n\nimport \"testing\"\n\nfunc TestModelJourneyFirstRun(t *testing.T) {}\n\nfunc TestWebUIBrowserPage(t *testing.T) {}\n\nfunc TestHost(t *testing.T) {}\n",
		"internal/server/served_test.go":     "//go:build modeltest\n\npackage server\n\nimport \"testing\"\n\nfunc TestModelJourneyServed(t *testing.T) {}\n\nfunc TestServedModel(t *testing.T) {}\n",
		"internal/audio/microphone_test.go":  "//go:build modeltest\n\npackage audio\n\nimport \"testing\"\n\nfunc TestModelJourneyMicrophone(t *testing.T) {}\n\nfunc TestModel(t *testing.T) {}\n",
		"internal/gpu/either_test.go":        "//go:build cudatest || modeltest\n\npackage gpu\n\nimport (\n\t\"testing\"\n\n\t_ \"fixture/internal/cuda\"\n)\n\nfunc TestEither(t *testing.T) {}\n",
		"internal/gpu/card_test.go":          "//go:build cudatest\n\npackage gpu\n\nimport \"testing\"\n\nfunc TestCard(t *testing.T) {}\n",
		"internal/gpu/model_on_card_test.go": "//go:build modeltest\n\npackage gpu\n\nimport \"testing\"\n\nfunc TestModelOnCard(t *testing.T) {}\n",
	})
	git := fixtureGit(t, repo)
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	cycles := testcheck.Must(RetestLanes(t.Context(), repo))(t)
	for _, candidate := range testcheck.Must(lanesOf(t.Context(), repo))(t) {
		if candidate.gateOnly {
			cycles = append(cycles, candidate.cycle(nil))
		}
	}
	listed := map[string][]string{}
	for _, cycle := range cycles {
		for _, pkg := range cycle.Packages {
			for _, test := range testcheck.Must(cycle.Tests(repo, pkg))(t) {
				listed[pkg+" "+test] = append(listed[pkg+" "+test], cycle.Name)
			}
		}
	}
	want := map[string]string{
		"./internal/server TestModelJourneyFirstRun": "model-journey", "./internal/server TestModelJourneyServed": "model-journey",
		"./internal/audio TestModelJourneyMicrophone": "model-journey", "./internal/server TestWebUIBrowserPage": "webui",
		"./internal/server TestServedModel": "models-host", "./internal/audio TestModel": "models-host",
		"./internal/gpu TestEither": "cuda", "./internal/gpu TestCard": "cuda", "./internal/gpu TestModelOnCard": "models",
		"./internal/webuilane TestWebUIBrowserLane": "webui",
	}
	for test, lanes := range listed {
		if len(lanes) != 1 || lanes[0] != want[test] {
			t.Errorf("%s is listed by lanes %v; want the %s lane alone", test, lanes, cmp.Or(want[test], "no"))
		}
	}
	for test, lane := range want {
		if _, found := listed[test]; !found {
			t.Errorf("%s is listed by no lane; want the %s lane", test, lane)
		}
	}
	// The models-host lane, which no longer lists the journey, had kept it inapplicable at the base; the model-journey
	// lane runs it.
	key := plan.PassedTest("fixture/internal/audio", "TestModelJourneyMicrophone")
	results := map[string]plan.TestResult{key: {Commit: base, Lane: "models-host", Inapplicable: true, Reads: map[string]string{}, Ended: time.Now()}}
	testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, repo), map[string]plan.ExecutedReach{key: {Commit: base, Machine: plan.MachineIdentity()}}))
	current := testcheck.Must(CurrentTestsAt(t.Context(), repo, "", trunkAt(t, repo), results))(t)
	standing := testcheck.Must(StandingResults(t.Context(), repo, trunkAt(t, repo), results))(t)
	if !current("models-host", "./internal/audio", key) {
		t.Error("an inapplicability its own lane kept, nothing changed since, is not current for that lane")
	}
	if current("model-journey", "./internal/audio", key) {
		t.Error("the models-host lane's inapplicability is current for the model-journey lane (-lanes-passed-at, the landing)")
	}
	if standing("model-journey", "./internal/audio", key).Holds {
		t.Error("the models-host lane's inapplicability stands for the model-journey lane, whose re-test leaves the journey out")
	}
}

// TestAServedBinaryChangeReachesEveryJourney holds the model-journey lane's reach to the binary its journeys build and
// serve (SQA-670): an edit to cmd/server, or to a package only cmd/server imports, reaches every package that holds a
// journey, though no journey package imports either, while an edit no journey package nor cmd/server takes in reaches
// none. Run package by package, the lane had reached ./cmd/server alone, which holds no journey.
func TestAServedBinaryChangeReachesEveryJourney(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod":                            "module fixture\n\ngo 1.26\n",
		"cmd/server/main.go":                "package main\n\nimport \"fixture/internal/serve\"\n\nfunc main() { serve.Run() }\n",
		"internal/serve/serve.go":           "package serve\n\n// Run serves.\nfunc Run() {}\n",
		"internal/other/other.go":           "package other\n\n// Other is elsewhere.\nfunc Other() {}\n",
		"internal/server/journey_test.go":   "package server\n\nimport \"testing\"\n\nfunc TestModelJourneyFirstRun(t *testing.T) {}\n",
		"internal/audio/microphone_test.go": "//go:build modeltest\n\npackage audio\n\nimport \"testing\"\n\nfunc TestModelJourneyMicrophone(t *testing.T) {}\n",
	})
	cycles := testcheck.Must(lanesOf(t.Context(), repo))(t)
	journeys := cycles[slices.IndexFunc(cycles, func(candidate lane) bool { return candidate.name == "model-journey" })]
	reaches := testcheck.Must(discover(repo, nil, journeys))(t)
	for _, changed := range []string{"cmd/server/main.go", "internal/serve/serve.go"} {
		got := reaches(journeys, []string{changed}).packages
		if !slices.Contains(got, "./internal/server") || !slices.Contains(got, "./internal/audio") {
			t.Errorf("a change to %s reaches journey packages %v; want ./internal/server and ./internal/audio", changed, got)
		}
	}
	if got := reaches(journeys, []string{"internal/other/other.go"}); got.by != "" {
		t.Errorf("a change nothing of the lane takes in reached it by %q, packages %v", got.by, got.packages)
	}
}

// TestALandingResolvesItsLanesOnce holds a landing to one resolution of the lanes its change reaches, which the
// preflight's account and the lanes stage both read (SQA-674: each landing had resolved them three times, 141 to 172 s,
// two thirds outside the recorded stage walls). After the first resolution the fixture landing's paths are cleared,
// which a fresh resolution would find reaching no lane; the lanes read as first resolved.
func TestALandingResolvesItsLanesOnce(t *testing.T) {
	t.Parallel()
	ctx := withLanes(t.Context(), []lane{{name: "fixture", packages: []string{"./internal/a"}, command: []string{"test", "-json"}, gateOnly: true}})
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod":               "module fixture\n\ngo 1.26\n",
		"internal/a/a.go":      "package a\n\n// A is one.\nfunc A() int { return 1 }\n",
		"internal/a/a_test.go": "package a\n\nimport \"testing\"\n\nfunc TestA(t *testing.T) { _ = A() }\n",
	})
	// The change is read against the commit it is made on, as every landing's is.
	git := fixtureGit(t, repo)
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	testcheck.WriteTextFile(t, repo, "internal/a/a.go", "package a\n\n// A is two.\nfunc A() int { return 2 }\n")
	l := &landing{Options: Options{Repo: repo}, paths: []string{"internal/a/a.go"}}
	first := testcheck.Must(l.reachedLanes(ctx))(t)
	if len(first) != 1 {
		t.Fatalf("a change to the lane's package reached lanes %v; want the fixture lane", first)
	}
	l.paths = nil
	if again, _, err := l.resolveLanes(ctx); err != nil || len(again) != len(first) {
		t.Fatalf("the lanes stage resolved %d lanes (%v); want the first resolution", len(again), err)
	}
}

// TestLandingFileChecksSkipUnrelatedReaders checks that classifying files for undo
// and lane selection does not need a census of the checkout's document readers.
func TestLandingFileChecksSkipUnrelatedReaders(t *testing.T) {
	t.Parallel()
	const source = "package p\n\nconst Value = 1\n"
	f := newRowFixture(t, map[string]string{"p/p.go": source, "p/value.txt": "old", "p/p_test.go": laneFixtureTest})
	f.write("p/p.go", source+"// Only a comment.\n")
	f.write("p/p_test.go", laneFixtureTest+"// Only a comment.\n")
	f.write("p/added.go", "package p\n\nconst Added = Value\n")
	f.write("p/value.txt", "new")
	l := f.candidate()
	l.censusOnce.Do(func() {
		l.documents = func() (*documentCensus, error) {
			t.Error("classifying file edits consulted the document census")
			return &documentCensus{}, nil
		}
	})
	restored, _, _, err := l.undoable(t.Context())
	testcheck.NoError(t, err)
	if !slices.Equal(restored, []string{"p/added.go"}) {
		t.Errorf("undo restores %v", restored)
	}
	paths := testcheck.Must(l.reachingPaths(t.Context()))(t)
	if !slices.Equal(paths, []string{"p/added.go", "p/value.txt"}) {
		t.Errorf("lanes see %v", paths)
	}
}

// TestGateDiscoveryFindsOnlyCompetingOwners keeps a closer owner of an untagged
// test even when it runs under other tags. A disjoint prefix cannot compete.
func TestGateDiscoveryFindsOnlyCompetingOwners(t *testing.T) {
	t.Parallel()
	const pkg = "./internal/p"
	f := newRowFixture(t, map[string]string{
		"internal/p/p.go":         "package p\n\nconst Value = 1\n",
		"internal/p/page_test.go": "package p\n\nimport \"testing\"\n\nfunc TestPage(t *testing.T) {}\nfunc TestPageLogin(t *testing.T) {}\nfunc TestPageProfile(t *testing.T) {}\n",
	})
	f.write("internal/p/p.go", "package p\n\nconst Value = 2\n")
	var found []string
	find := func(name string) func(string) ([]string, error) {
		return func(string) ([]string, error) { found = append(found, name); return []string{pkg}, nil }
	}
	ctx := withLanes(t.Context(), []lane{
		{name: "other", testPrefix: "TestOther", find: find("other")},
		{name: "page", gateOnly: true, testPrefix: "TestPage", find: find("page")},
		{name: "login", testPrefix: "TestPageLogin", find: find("login")},
		{name: "profile", testPrefix: "TestPageProfile", tags: CycleTags, find: find("profile")},
		{name: "later", testPrefix: "TestPage", find: find("later")},
	})
	resolved, _, err := f.candidate().resolveLanesNow(ctx)
	testcheck.NoError(t, err)
	if len(resolved) != 1 || !slices.Equal(resolved[0].pkgTests[pkg], []string{"TestPage"}) {
		t.Errorf("gate resolved %v", resolved)
	}
	slices.Sort(found)
	if !slices.Equal(found, []string{"login", "page", "profile"}) {
		t.Errorf("looked up %v", found)
	}
}
