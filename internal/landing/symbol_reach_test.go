package landing

import (
	"bytes"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gosource"
	"overgo/internal/testcheck"
)

func TestNarrowTaggedLanePackagesSymbolReach(t *testing.T) {
	repo := t.TempDir()
	coreBase := `package core

var GlobalSetting = 1

type S struct{}

func (*S) M() int { return 1 }

func fooHelper() int { return 1 }

func Foo() int { return fooHelper() }

func Bar() int { return 2 }
`
	writeModule(t, repo, map[string]string{
		"go.mod":                "module example.com/demo\n\ngo 1.24\n",
		"internal/core/core.go": coreBase,
		"internal/mid/mid.go": `package mid

import "example.com/demo/internal/core"

func CallFoo() int { return core.Foo() }

func CallBar() int { return core.Bar() }
`,
		"cmd/app/main.go": `package main

import "example.com/demo/internal/mid"

func main() { _ = mid.CallFoo() }
`,
		"cmd/app/unit_test.go": `package main

import (
	"testing"
	"example.com/demo/internal/mid"
)

func TestUntaggedUsesFoo(t *testing.T) { _ = mid.CallFoo() }
`,
		"cmd/app/app_model_test.go": `//go:build modeltest

package main

import (
	"os/exec"
	"testing"
	"example.com/demo/internal/mid"
)

func TestAppUsesFoo(t *testing.T) { _ = mid.CallFoo() }

func TestAppUsesBar(t *testing.T) { _ = mid.CallBar() }

func TestAppSpawnsMain(t *testing.T) { _ = exec.Command("go", "run", ".") }
`,
	})

	selection := testcheck.Must(gosource.HostBuildClosure(repo, "-tags", CycleTags, "-test", "./cmd/app"))(t)
	readBase := func(rel string) ([]byte, bool) {
		if rel == "internal/core/core.go" {
			return []byte(coreBase), true
		}
		return nil, false
	}
	updateCore := func(oldText, newText string) {
		t.Helper()
		writeModule(t, repo, map[string]string{"internal/core/core.go": strings.Replace(coreBase, oldText, newText, 1)})
	}

	// 1. Changing unexported fooHelper propagates through Foo -> mid.CallFoo -> TestAppUsesFoo + main -> TestAppSpawnsMain.
	updateCore("func fooHelper() int { return 1 }", "func fooHelper() int { return 42 }")
	got := testcheck.Must(narrowTaggedLanePackages(repo, readBase, []string{"internal/core/core.go"}, CycleTags, []string{"./cmd/app"}, selection))(t)
	if want := []string{"TestAppSpawnsMain", "TestAppUsesFoo"}; !slices.Equal(got["./cmd/app"], want) {
		t.Fatalf("fooHelper change reached %v, want %v", got["./cmd/app"], want)
	}

	// 2. Changing Bar and inserting a new helper above var/method reaches only TestAppUsesBar.
	writeModule(t, repo, map[string]string{
		"internal/core/core.go": strings.Replace(
			strings.Replace(coreBase, "var GlobalSetting = 1", "func addedBarHelper() int { return 99 }\n\nvar GlobalSetting = 1", 1),
			"func Bar() int { return 2 }", "func Bar() int { return addedBarHelper() }", 1,
		),
	})
	got = testcheck.Must(narrowTaggedLanePackages(repo, readBase, []string{"internal/core/core.go"}, CycleTags, []string{"./cmd/app"}, selection))(t)
	if want := []string{"TestAppUsesBar"}; !slices.Equal(got["./cmd/app"], want) {
		t.Fatalf("Bar + added helper above var/method reached %v, want %v", got["./cmd/app"], want)
	}

	// 3. Comment-only edit reaches zero tagged tests.
	writeModule(t, repo, map[string]string{"internal/core/core.go": "// comment only\n" + coreBase})
	got = testcheck.Must(narrowTaggedLanePackages(repo, readBase, []string{"internal/core/core.go"}, CycleTags, []string{"./cmd/app"}, selection))(t)
	if len(got) != 0 {
		t.Fatalf("comment-only change reached %v, want empty", got)
	}

	// 4. Changing a method conservatively escalates to all tagged tests.
	updateCore("func (*S) M() int { return 1 }", "func (*S) M() int { return 7 }")
	got = testcheck.Must(narrowTaggedLanePackages(repo, readBase, []string{"internal/core/core.go"}, CycleTags, []string{"./cmd/app"}, selection))(t)
	if want := []string{"TestAppSpawnsMain", "TestAppUsesBar", "TestAppUsesFoo"}; !slices.Equal(got["./cmd/app"], want) {
		t.Fatalf("method change reached %v, want all %v", got["./cmd/app"], want)
	}

	// 5. Changing a package var conservatively escalates to all tagged tests.
	updateCore("var GlobalSetting = 1", "var GlobalSetting = 2")
	got = testcheck.Must(narrowTaggedLanePackages(repo, readBase, []string{"internal/core/core.go"}, CycleTags, []string{"./cmd/app"}, selection))(t)
	if want := []string{"TestAppSpawnsMain", "TestAppUsesBar", "TestAppUsesFoo"}; !slices.Equal(got["./cmd/app"], want) {
		t.Fatalf("var change reached %v, want all %v", got["./cmd/app"], want)
	}
}

func TestNarrowTaggedLanePackagesIgnoresTestOnlyImportPoisoning(t *testing.T) {
	repo := t.TempDir()
	coreBase := `package core

func Foo() int { return 1 }

func Bar() int { return 2 }
`
	writeModule(t, repo, map[string]string{
		"go.mod":                "module example.com/demo\n\ngo 1.24\n",
		"internal/core/core.go": coreBase,
		"internal/poison/poison.go": `package poison

import "example.com/demo/internal/core"

type Worker struct{}

func (*Worker) Run() int { return core.Foo() }
`,
		"internal/mid/mid.go": `package mid

import "example.com/demo/internal/core"

func CallBar() int { return core.Bar() }
`,
		"internal/mid/mid_test.go": `package mid

import (
	"testing"
	"example.com/demo/internal/poison"
)

func TestMidUsesPoison(t *testing.T) { _ = (&poison.Worker{}).Run() }
`,
		"internal/mid/mid_model_test.go": `//go:build modeltest

package mid

import "testing"

func TestMidModelUsesBar(t *testing.T) { _ = CallBar() }
`,
		"cmd/app/app_model_test.go": `//go:build modeltest

package main

import (
	"testing"
	"example.com/demo/internal/mid"
)

func TestAppUsesMid(t *testing.T) { _ = mid.CallBar() }
`,
	})

	selection := testcheck.Must(gosource.HostBuildClosure(repo, "-tags", CycleTags, "-test", "./internal/mid", "./cmd/app"))(t)
	readBase := func(rel string) ([]byte, bool) {
		if rel == "internal/core/core.go" {
			return []byte(coreBase), true
		}
		return nil, false
	}

	// Changing core.Foo escalates internal/poison (via method Worker.Run), which
	// internal/mid imports only in untagged mid_test.go. Neither mid's modeltest
	// nor cmd/app's modeltest should be poisoned.
	writeModule(t, repo, map[string]string{
		"internal/core/core.go": strings.Replace(coreBase, "func Foo() int { return 1 }", "func Foo() int { return 99 }", 1),
	})
	got := testcheck.Must(narrowTaggedLanePackages(repo, readBase, []string{"internal/core/core.go"}, CycleTags, []string{"./internal/mid", "./cmd/app"}, selection))(t)
	if len(got) != 0 {
		t.Fatalf("test-only import of broad package poisoned %v, want empty", got)
	}
}

func TestTestEventLoggerStreamsTopLevelTests(t *testing.T) {
	var out bytes.Buffer
	logger := &testEventLogger{lane: "models", log: &out}
	lines := strings.Join([]string{
		`{"Action":"run","Package":"overgo/cmd/recipe","Test":"TestFractale"}`,
		`{"Action":"run","Package":"overgo/cmd/recipe","Test":"TestFractale/sub"}`,
		`{"Action":"output","Package":"overgo/cmd/recipe","Test":"TestFractale","Output":"hello\n"}`,
		`{"Action":"pass","Package":"overgo/cmd/recipe","Test":"TestFractale/sub","Elapsed":0.5}`,
		`{"Action":"pass","Package":"overgo/cmd/recipe","Test":"TestFractale","Elapsed":3.42}`,
		`{"Action":"fail","Package":"overgo/cmd/recipe","Test":"TestBroken","Elapsed":1.2}`,
		"",
	}, "\n")
	if _, err := logger.Write([]byte(lines)); err != nil {
		t.Fatal(err)
	}
	want := strings.Join([]string{
		"land: models: run overgo/cmd/recipe TestFractale",
		"land: models: pass overgo/cmd/recipe TestFractale (3.4s)",
		"land: models: fail overgo/cmd/recipe TestBroken (1.2s)",
		"",
	}, "\n")
	if out.String() != want {
		t.Fatalf("streamed log =\n%s\nwant:\n%s", out.String(), want)
	}
}

func TestOrderFailFastPackages(t *testing.T) {
	t.Parallel()
	pkgs := []string{"./cmd/evaluate", "./cmd/recipe", "./internal/inference", "./internal/modelcli", "./internal/server"}
	pkgTests := map[string][]string{
		"./cmd/evaluate":       make([]string, 21),
		"./cmd/recipe":         make([]string, 1),
		"./internal/inference": make([]string, 30),
		"./internal/modelcli":  make([]string, 1),
		"./internal/server":    make([]string, 4),
	}
	got := orderFailFastPackages(pkgs, pkgTests, []string{"internal/inference/runner_generation.go", "internal/server/generation_store_workspace_model_test.go"}, nil)
	want := []string{"./internal/server", "./internal/inference", "./internal/modelcli", "./cmd/recipe", "./cmd/evaluate"}
	if !slices.Equal(got, want) {
		t.Fatalf("orderFailFastPackages = %v, want %v", got, want)
	}
	root := t.TempDir()
	testcheck.Must(RecordRefusal(root, Classify("row/do", "gate: land: lanes: lane models: failed tests/packages: overgo/internal/inference: TestSlow, overgo/internal/inference")))(t)
	refused := lastRefusedPackages(root, "row/do")
	gotRetry := orderFailFastPackages(pkgs, pkgTests, []string{"internal/inference/runner_generation.go", "internal/server/generation_store_workspace_model_test.go"}, refused)
	wantRetry := []string{"./internal/inference", "./internal/server", "./internal/modelcli", "./cmd/recipe", "./cmd/evaluate"}
	if !slices.Equal(gotRetry, wantRetry) {
		t.Fatalf("orderFailFastPackages retry = %v, want %v (refused=%v)", gotRetry, wantRetry, refused)
	}
}
