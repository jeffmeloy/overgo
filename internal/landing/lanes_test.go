package landing

import (
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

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
	for _, candidate := range slices.Concat(lanes, cycleLanes) {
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
// yield discarded its work); a production file quoting the tag and a test file behind CycleTags add none. A due record
// written before the device lane joined, which put it off with every path its landing changed, owes the cuda lane the
// retired lane's packages, and names no device lane. The walk reads a fixture tree here, so this package's tests read
// none of the repository's.
func TestEveryCUDATestPackageRunsInTheCUDALane(t *testing.T) {
	t.Parallel()
	found := testcheck.Must(cudaLanePackages(cudaLaneFixture(t)))(t)
	if want := []string{"./internal/a", "./internal/b", "./internal/cuda/kernel"}; !slices.Equal(found, want) {
		t.Fatalf("the cuda lane found %q, want %q", found, want)
	}
	var due struct {
		Deferred DeferredLanes `json:"deferred"`
	}
	record := `{"deferred": {"cuda": ["./internal/a"], "device": ["docs/x.md", "internal/landing/lanes.go"]}}`
	testcheck.NoError(t, json.Unmarshal([]byte(record), &due))
	if want := (DeferredLanes{"cuda": append([]string{"./internal/a"}, retiredDevicePackages...)}); !maps.EqualFunc(due.Deferred, want, slices.Equal) {
		t.Fatalf("a due record from before the device lane joined reads %v, want %v", due.Deferred, want)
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

// TestCPULanesOverlapTheCardLanes holds the lanes a change reaches to the schedule that shares the
// device and no more: the lanes that need none start at once, beside the rest, and the lanes that
// share it keep their order and run one at a time; the page's lane and the host models lane need no
// device, and the cuda and models lanes do.
func TestCPULanesOverlapTheCardLanes(t *testing.T) {
	t.Parallel()
	names := func(candidates []lane) []string {
		var named []string
		for _, candidate := range candidates {
			named = append(named, candidate.name)
		}
		return named
	}
	beside, shared := splitLanes(lanes)
	if !slices.Equal(names(beside), []string{"webui", "models-host"}) || !slices.Equal(names(shared), []string{"cuda", "models"}) {
		t.Fatalf("lanes split into %v beside and %v sharing the device, want webui and models-host beside cuda and models in order", names(beside), names(shared))
	}
	reached := []lane{{name: "a"}, {name: "page", hostOnly: true}, {name: "b"}, {name: "other", hostOnly: true}}
	beside, shared = splitLanes(reached)
	if !slices.Equal(names(beside), []string{"page", "other"}) || !slices.Equal(names(shared), []string{"a", "b"}) {
		t.Fatalf("a host-only lane stayed in the device queue: %v beside, %v sharing", names(beside), names(shared))
	}
	for _, candidate := range cycleLanes {
		if candidate.hostOnly {
			t.Errorf("cycle lane %s is host-only: the cycle's lanes read real models and the store, and take their turns alone", candidate.name)
		}
	}
}

// TestLanesMeasurementLine pins the lanes stage's entry in the Measured line
// over fake lane results: the discovery time, the wait for the card's turn the
// landing takes once for its lanes, each passed lane with the packages its go
// test lines executed or replayed from cache, a lane whose output carries none
// with its time alone, and the unreached lanes as skipped. With no lane
// reached there is no turn to wait for.
func TestLanesMeasurementLine(t *testing.T) {
	t.Parallel()
	models := "ok  \tovergo/internal/cuda/kernel\t12.5s\n"
	cuda := "ok  \tovergo/internal/hybridtrain\t61.204s\n" +
		"ok  \tovergo/internal/torchrng\t(cached)\n" +
		"ok  \tovergo/cmd/recipe\t(cached)\n" +
		"    trainer_test.go:12: ok  \tquoted by a test log\n" +
		"?   \tovergo/internal/fixture\t[no test files]\n"
	var passed []string
	for _, described := range []struct {
		name   string
		wall   time.Duration
		output string
	}{{"models", 2 * time.Minute, models}, {"cuda", 30*time.Minute + time.Second, cuda}, {"webui", 3 * time.Second, "webui lane: PASS browser=edge\n"}} {
		passed = append(passed, describeLane(described.name, described.wall, described.output))
	}
	got := describeLanes(41200*time.Millisecond, 12*time.Minute, passed, []string{"audio", "e4b"})
	want := "discovery 41.2s, card wait 12m0s, models passed 2m0s executed 1 cached 0, " +
		"cuda passed 30m1s executed 1 cached 2, webui passed 3s, skipped audio e4b"
	if got != want {
		t.Errorf("lanes measurement = %q, want %q", got, want)
	}
	if got := describeLanes(900*time.Millisecond, 0, nil, []string{"models", "cuda"}); got != "discovery 900ms, skipped models cuda" {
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
	index := slices.IndexFunc(cycleLanes, func(candidate lane) bool { return candidate.name == "model-journey" })
	if index < 0 || !slices.Contains(cycleLanes[index].environment, cudaTestEnvironment) {
		t.Fatalf("the model-journey lane runs without %s; its Library validation is refused the card", cudaTestEnvironment)
	}
}

// TestARunnersImportsRunOnlyItsOwnTests holds the browser lane's reach to its tests: its runner's own files reach it,
// through a prefix of its directory, and what the runner alone imports does not, since that cannot change a browser
// result and the runner's tests hold the commands it builds. A fixture module pins the
// reading: a lane whose runner imports a package is reached by the runner's own file and not by that package.
func TestARunnersImportsRunOnlyItsOwnTests(t *testing.T) {
	t.Parallel()
	const runner = "cmd/webui-lane"
	index := slices.IndexFunc(lanes, func(candidate lane) bool { return candidate.name == "webui" })
	if index < 0 {
		t.Fatal("no webui lane")
	}
	if candidate := lanes[index]; slices.Contains(candidate.packages, "./"+runner) || !slices.Contains(candidate.prefixes, runner+"/") {
		t.Errorf("the webui lane reaches through %v and prefixes %v, want its runner %s by its own files alone", candidate.packages, candidate.prefixes, runner)
	}
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod":             "module fixture\n\ngo 1.26\n",
		"tests/tests.go":     "package tests\n",
		"runner/main.go":     "package main\n\nimport \"fixture/options\"\n\nfunc main() { _ = options.Name }\n",
		"options/options.go": "package options\n\nvar Name = \"lane\"\n",
	})
	candidate := lane{packages: []string{"./tests"}, prefixes: []string{"runner/"}}
	reaches := testcheck.Must(discover(repo, nil, candidate))(t)
	if got := reaches(candidate, []string{"runner/main.go"}).by; got != "runner/main.go" {
		t.Errorf("a change to the runner's own file reached the lane for %q, want it", got)
	}
	if got := reaches(candidate, []string{"options/options.go"}).by; got != "" {
		t.Errorf("a change to what the runner alone imports reached the lane for %q, want none", got)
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
	cycles := cycleLanesFrom(testcheck.Must(cycleLanesOf(repo))(t))
	index := slices.IndexFunc(cycles, func(cycle CycleLane) bool { return cycle.Name == "model-journey" })
	if index < 0 {
		t.Fatal("no model-journey lane")
	}
	journeys := cycles[index]
	var packages []string
	for _, step := range journeys.Each {
		packages = append(packages, step[len(step)-1])
		if !slices.Contains(step, CycleTags) || !slices.Contains(step, "^TestModelJourney") || slices.Contains(step, "./cmd/webui-lane") {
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
		if got := testcheck.Must(LaneTests(repo, pkg, strings.Split(CycleTags, ","), "TestModelJourney"))(t); !slices.Equal(got, want) {
			t.Errorf("the journey lane's tests in %s are %v; want %v", pkg, got, want)
		}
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
	cycles := testcheck.Must(cycleLanesOf(repo))(t)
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

// TestALandingResolvesItsLanesOnce holds a landing to one resolution of the lanes its change reaches, which the card's
// turn before the lanes, the lanes and the scorecard's turn all read (SQA-674: each landing had resolved them three
// times, 141 to 172 s, two thirds outside the recorded stage walls). After the first resolution the fixture landing's
// paths are cleared, which a fresh resolution would find reaching no lane; the lanes, and the card they use, read as
// first resolved.
func TestALandingResolvesItsLanesOnce(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod":               "module fixture\n\ngo 1.26\n",
		"internal/a/a.go":      "package a\n\n// A is one.\nfunc A() int { return 1 }\n",
		"internal/a/a_test.go": "//go:build " + cudaTag + "\n\npackage a\n\nimport \"testing\"\n\nfunc TestA(t *testing.T) { _ = A() }\n",
	})
	l := &landing{Options: Options{Repo: repo}, paths: []string{"internal/a/a.go"}}
	first := testcheck.Must(l.reachedLanes())(t)
	if !slices.ContainsFunc(first, func(candidate lane) bool { return candidate.name == "cuda" }) {
		t.Fatalf("a change to the cuda package reached lanes %v; want the cuda lane", first)
	}
	l.paths = nil
	if !testcheck.Must(l.reachesCard())(t) {
		t.Fatal("the card's turn asked after the lanes were resolved read a fresh resolution; want the first")
	}
	if again, _, err := l.resolveLanes(t.Context()); err != nil || len(again) != len(first) {
		t.Fatalf("the lanes stage resolved %d lanes (%v); want the %d first resolved", len(again), err, len(first))
	}
}
