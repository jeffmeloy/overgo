//go:build wholetree

package landing

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// Run each test alone for coverage (even a second user of the same OnceValue),
// then run the whole package after each edit, independently of the selection.
func TestRegistryReplayMatchesFullDiscovery(t *testing.T) {
	t.Parallel()
	// A closure's covered blocks belong to its enclosing declaration. Check
	// the actual edits at that granularity without rebuilding the server here.
	tree := newTreeAt(t.Context(), "../..", "")
	owner := func(file, expression string) string {
		t.Helper()
		before := testcheck.Must(tree.read(file))(t)
		after := replaceOnce(t, string(before), expression, "("+expression+")")
		functions, _, _, whole, err := changedDeclarations(file, before, []byte(after))
		if err != nil || whole || len(functions) != 1 {
			t.Fatalf("%s changed %v, whole package %t: %v", expression, functions, whole, err)
		}
		return functions[0]
	}
	const recipes = "internal/modelrecipe/compile.go"
	if owner(recipes, "ModuleRemoteRelay") == owner(recipes, "aceStepCapability.modules(recipe.TaskAudioGeneration)") {
		t.Error("inference and audio registration still change the same function")
	}
	const studio = "internal/server/bookstudio.go"
	for _, finish := range []string{`e.Method == "imagesr"`, "render(src)"} {
		if owner(studio, finish) == studio+" newStudio" {
			t.Errorf("%s changes every studio constructor", finish)
		}
	}
	// Replay one real, multi-test file in isolation so this host check
	// doesn't depend on every other cmd/evaluate test.
	const evaluate = "cmd/evaluate/klein_model_test.go"
	source := testcheck.Must(tree.read(evaluate))(t)
	const entry = "func TestBookStudioZImage(t *testing.T) {"
	edited := replaceOnce(t, string(source), entry, entry+" t.Fail()")
	after := newTreeAt(t.Context(), t.TempDir(), "")
	testcheck.WriteTextFile(t, after.root, evaluate, edited)
	affected, whole, err := changedTests(tree, after, evaluate, source, []byte(edited), true)
	if err != nil || whole || !slices.Equal(affected, []string{"TestBookStudioZImage"}) {
		t.Fatalf("one test edit reached %v, whole package %t: %v", affected, whole, err)
	}

	const (
		pkg          = "./cmd/evaluate"
		code         = "cmd/evaluate/catalog.go"
		tests        = "cmd/evaluate/catalog_model_test.go"
		registration = "cmd/evaluate/register.go"
		api          = "internal/apimanifest/routes.go"
	)
	f := newRepoFixture(t, map[string]string{
		// Bind the real catalog to small host functions. Routes also needs
		// the three fields it projects into the release manifest.
		api:                                string(testcheck.Must(tree.read(api))(t)),
		"internal/apimanifest/document.go": "package apimanifest\ntype Route struct{ Path, Method, Authentication string }\n",
		code: `package main
import ("sync"; "fixture/internal/apimanifest")

func picture() int { return 1 }
func diffusion() int { return 2 }
var selected = sync.OnceValue(picture)
var handlers = apimanifest.Handlers[func() int]{Health: selected, StudioOperation: sync.OnceValue(diffusion)}
func lookup(name string) int {
	for _, route := range apimanifest.Catalog(handlers) {
		if route.Path == name && route.Handler != nil { return route.Handler() }
	}
	return 0
}
func eager() int { return []int{picture(), diffusion()}[0] }
`,
		registration: `package main
func init() { handlers.Models = selected }
`,
		tests: `//go:build modeltest

package main
import ("os"; "testing")
func expected() int { return 1 }
func TestPicture(t *testing.T) { if lookup("/healthz") != expected() { t.Fatal("picture") } }
func TestDynamic(t *testing.T) { if lookup("/models") != expected() { t.Fatal("alias") } }
func TestDiffusion(t *testing.T) {
	data, err := os.ReadFile(os.Getenv("INPUT"))
	if err != nil || string(data) != "ok" || lookup("/bookstudio/finish-still") != 2 { t.Fatal("diffusion") }
}
func TestEager(t *testing.T) { if eager() != 1 { t.Fatal("eager") } }
`,
	})
	data := t.TempDir()
	input := filepath.Join(data, "models", "input")
	testcheck.WriteTextFile(t, data, "models/input", "ok")
	base := f.git("rev-parse", "HEAD")
	candidate := lane{name: "models", tags: "modeltest"}
	run := candidate.cycle([]string{"test", "-count=1"})
	all := testcheck.Must(run.Tests(f.repo, pkg))(t)
	l := &landing{Options: Options{Repo: f.repo}, home: trunkAt(t, t.TempDir())}
	env := append(os.Environ(), dataroot.Env+"="+data, "INPUT="+input)
	scratch := t.TempDir()
	for _, name := range all {
		ran := testcheck.Must(RunLaneTest(t.Context(), LaneTest{
			Root: f.repo, Module: "fixture", Scratch: scratch, Environment: env,
			Lane: run, Package: pkg, Test: name, Reads: true,
		}))(t)
		testcheck.NoError(t, ran.ReachErr)
		testcheck.NoError(t, ran.ReadsErr)
		l.keepLanePass(plan.PassedTest("fixture/cmd/evaluate", name), run.Name, ran)
	}
	testcheck.NoError(t, l.recordReaches(base))
	testcheck.NoError(t, l.recordPasses(t.Context(), base))
	results := testcheck.Must(plan.ReadTestResults(l.home))(t)
	selected := func(t *testing.T) []string {
		t.Helper()
		current := testcheck.Must(CurrentTestsAt(t.Context(), f.repo, "", l.home, results))(t)
		return testcheck.Must(l.reachedTests(candidate, []string{pkg}, current))(t)[pkg]
	}
	if due := selected(t); len(due) != 0 {
		t.Fatalf("unchanged tests due: %v", due)
	}
	both := []string{"TestDynamic", "TestPicture"}
	for _, edit := range []struct {
		file, from, to string
		fail, due      []string
	}{
		{code, "return 1", "return 0", []string{"TestDynamic", "TestEager", "TestPicture"}, nil},
		{code, "return 2", "return 0", []string{"TestDiffusion"}, []string{"TestDiffusion", "TestEager"}},
		{api, `"/healthz"`, `"/moved"`, []string{"TestPicture"}, []string{"TestDiffusion", "TestDynamic", "TestPicture"}},
		// The alias registration reads selected at init, before any test.
		{code, "OnceValue(picture)", "OnceValue(diffusion)", both, all},
		{registration, "= selected", "= diffusion", []string{"TestDynamic"}, all},
		{registration, "", "", []string{"TestDynamic"}, all},
		{tests, "return 1", "return 0", both, nil},
		{tests, `lookup("/healthz")`, `lookup("/missing")`, []string{"TestPicture"}, nil},
		{input, "ok", "broken", []string{"TestDiffusion"}, nil},
	} {
		t.Run(filepath.Base(edit.file)+"/"+edit.from, func(t *testing.T) {
			file := edit.file
			if !filepath.IsAbs(file) {
				file = filepath.Join(f.repo, file)
			}
			before := testcheck.Must(os.ReadFile(file))(t)
			t.Cleanup(func() { testcheck.NoError(t, os.WriteFile(file, before, 0600)) })
			if edit.from == "" {
				testcheck.NoError(t, os.Remove(file))
			} else {
				after := replaceOnce(t, string(before), edit.from, edit.to)
				testcheck.NoError(t, os.WriteFile(file, []byte(after), 0600))
			}
			due := selected(t)
			whole, err := RunLaneTest(t.Context(), LaneTest{Root: f.repo, Lane: run, Environment: env, Package: pkg})
			var ran, failures []string
			for _, result := range whole.Report.TestCosts() {
				ran = append(ran, result.Name)
				if result.Action == "pass" {
					continue
				}
				if whole.Report.FailedAssertion(result.Name) == "" || !slices.Contains(due, result.Name) {
					t.Fatalf("unexpected result for %s, selected %v: %v", result.Name, due, err)
				}
				failures = append(failures, result.Name)
			}
			slices.Sort(ran)
			slices.Sort(failures)
			if err == nil || !slices.Equal(failures, edit.fail) || !slices.Equal(ran, all) {
				t.Fatalf("full replay ran %v, failed %v, want %v: %v", ran, failures, edit.fail, err)
			}
			want := edit.due
			if want == nil {
				want = failures
			}
			if !slices.Equal(due, want) {
				t.Errorf("selected %v, want %v for failures %v", due, want, failures)
			}
		})
	}
	// An earlier profile cannot narrow a newer pass to the functions in that profile.
	testcheck.NoError(t, l.recordReaches("earlier"))
	f.write(code, replaceOnce(t, f.read(code), "return 2", "return 0"))
	if due := selected(t); !slices.Equal(due, all) {
		t.Errorf("stale profiles selected %v, want %v", due, all)
	}
}
