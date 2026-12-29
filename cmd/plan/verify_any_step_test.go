package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestVerifyRunsANamedStepsCheck verifies that `plan -verify <item>/<step>`
// runs the named open step's check even when it is not the top dispatched step
// or depends on an open step, refuses unknown steps, and leaves dispatch
// unchanged.
func TestVerifyRunsANamedStepsCheck(t *testing.T) {
	// Serial: t.Chdir sets the process working directory.
	base := t.TempDir()
	testcheck.NoError(t, os.Mkdir(dataroot.ForBase(base).Store, 0o700))
	t.Setenv(dataroot.Env, base)
	repo := t.TempDir()
	testcheck.WriteTextFile(t, repo, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, repo, "p/p.go", "// Package p is a fixture.\npackage p\n\n// Value returns one.\nfunc Value() int { return 1 }\n")
	testcheck.WriteTextFile(t, repo, "p/p_test.go", "package p\n\nimport \"testing\"\n\nfunc TestLater(t *testing.T) {\n\tif Value() != 1 {\n\t\tt.Fatal(Value())\n\t}\n}\n")
	testcheck.NoError(t, os.MkdirAll(filepath.Join(repo, "docs"), 0o755))
	testcheck.NoError(t, plan.Save(filepath.Join(repo, filepath.FromSlash(plan.Path)), plan.Plan{
		Campaign: "fixture",
		Items: []plan.Item{
			{
				ID: "first", Title: "first item",
				Steps: []plan.Step{{ID: "one", Title: "first step", Verify: "false"}},
			},
			{
				ID: "second", Title: "second item",
				Steps: []plan.Step{{
					ID:          "later",
					RequiresWin: true,
					Title:       "later step",
					Verify:      "go test ./p -count=1 -run '^TestLater$'",
					Files:       []string{"p"},
					DependsOn:   []string{"first/one"},
				}},
			},
		},
	}))
	git := func(args ...string) {
		t.Helper()
		cmd := exec.Command("git", args...)
		cmd.Dir = repo
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	git("init", "-q")
	git("config", "user.name", "Fixture")
	git("config", "user.email", "fixture@example.invalid")
	git("add", "-A")
	git("commit", "-q", "-m", "base")

	t.Chdir(repo)
	// A passing baseline establishes no new win. Neither a change to
	// another package nor a reviewer edit belongs to this candidate.
	assertBaseline := func() {
		t.Helper()
		if err := run(cli{verify: true}, []string{"second/later"}); err == nil || !strings.Contains(err.Error(), "unchanged candidate") {
			t.Fatalf("a passing baseline must not qualify the trial: %v", err)
		}
	}
	assertBaseline()
	testcheck.WriteTextFile(t, repo, "docs/sqa_findings.json", "{}\n")
	testcheck.WriteTextFile(t, repo, "other.go", "package other\n")
	assertBaseline()

	// The named step can still be verified before first/one. Its new
	// assertion must distinguish the candidate from the original code.
	testcheck.WriteTextFile(t, repo, "p/p.go", "package p\n\nfunc Value() int { return 2 }\n")
	testcheck.WriteTextFile(t, repo, "p/p_test.go", "package p\n\nimport \"testing\"\n\nfunc TestLater(t *testing.T) { if Value() != 2 { t.Fatal(Value()) } }\n")
	testcheck.NoError(t, run(cli{verify: true}, []string{"second/later"}))

	// Unknown step is refused.
	if err := run(cli{verify: true}, []string{"missing/step"}); err == nil || !strings.Contains(err.Error(), "missing/step") {
		t.Fatalf("unknown step verify ended as %v, want refusal naming missing/step", err)
	}

	// Dispatch is unchanged: first/one remains the dispatched step.
	var out bytes.Buffer
	testcheck.NoError(t, printDispatch(cli{next: true}, nil, &out))
	if !strings.Contains(out.String(), "first / one:") {
		t.Fatalf("dispatch changed after named verify:\n%s", out.String())
	}
}
