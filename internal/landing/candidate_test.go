package landing

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestTheChecksReadTheCommitNotTheFolder holds the gate to the commit it makes: on 2026-11-08 another session's
// document in the lead's checkout failed the reader check and the stray-documents rule of every landing, since the
// stages read the folder. Beside a change to cmd/x, the folder holds another session's Go file that does not compile
// and its ignored draft. The change lands, its vet and tests reading the commit in a worktree of its own, and the draft
// is named, not refused; a preflight of the next change reads in the same worktree, since go's caches key what they
// keep by a package's directory.
func TestTheChecksReadTheCommitNotTheFolder(t *testing.T) {
	t.Parallel()
	fixture := newCheckedFixture(t, map[string]string{"cmd/x/x.go": "package main\n\nfunc main() {}\n", ".gitignore": "docs/draft.md\n"}, "grep -q println cmd/x/x.go")
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Steps[0].Files = []string{"cmd/x"}
		document.Items[0].Steps = append(document.Items[0].Steps, plan.Step{ID: "next", Title: "next", Verify: "grep -q println.1 cmd/x/x.go", Files: []string{"cmd/x"}})
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "steps that list their files")
	fixture.write("cmd/x/x.go", "package main\n\nfunc main() { println() }\n")
	fixture.write("cmd/x/x_test.go", "package main\n\nimport \"testing\"\n\nfunc TestX(t *testing.T) {}\n")
	fixture.write("internal/z/z.go", "package z\n\nfunc broken( {\n")
	fixture.write("docs/draft.md", "# another session's plan\n")
	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")

	var said bytes.Buffer
	landed := testcheck.Must(Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: message, Log: &said}))(t)
	if !strings.Contains(said.String(), "docs/draft.md") || fixture.git("show", landed+":cmd/x/x_test.go") == "" {
		t.Fatalf("the landing said\n%s\nwant the change landed and the draft named", said.String())
	}
	fixture.write("cmd/x/x.go", "package main\n\nfunc main() { println(1) }\n")
	testcheck.Must(Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/next", Message: message, Log: &said, Preflight: true}))(t)
	if trees := fixture.git("worktree", "list", "--porcelain"); strings.Count(trees, "worktree ") != 2 ||
		!strings.Contains(trees, processlock.StateDirectory+"/"+processlock.LandingCandidate.Name()+"0") {
		t.Fatalf("the worktrees are\n%s\nwant the checkout and the one both runs read, kept in its process state", trees)
	}
}

// TestTheGeneratorsDeriveFromTheCommit holds what the fix stage regenerates to the commit's source: on 2026-11-08 the
// API manifest regenerated from the folder carried the identity of a file the commit left out, and the commit's own
// test refused it. The repository's manifest command derives the manifest from a file outside the step's files that the
// folder holds changed; the manifest the commit takes, and the checkout keeps, is derived from that file as the commit
// holds it, and child processes in the worktree receive the main checkout's resolved absolute data roots via
// environment without copying local-models.json (SQA-570, SQA-582).
func TestTheGeneratorsDeriveFromTheCommit(t *testing.T) {
	dataDir := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(dataDir, "overgodb-store"), 0o700))
	t.Setenv(dataroot.Env, dataDir)
	boundFile := filepath.Join(t.TempDir(), "bound.txt")
	fixture := newRowFixture(t, map[string]string{
		"cmd/api-manifest/main.go": "package main\n\nimport \"os\"\n\nfunc main() {\n\tsource, _ := os.ReadFile(\"internal/y/y.go\")\n\tos.WriteFile(\"docs/api_manifest.json\", source, 0o644)\n\tos.WriteFile(" +
			"`" + boundFile + "`" + ", []byte(os.Getenv(\"OVERGO_DATA_ROOT\")), 0o600)\n}\n",
		"cmd/x/x.go":             "package main\n\nfunc main() {}\n",
		"internal/y/y.go":        "package y\n",
		"docs/api_manifest.json": "package y\n",
	})
	editPlan(t, fixture, func(document *plan.Plan) { document.Items[0].Steps[0].Files = []string{"cmd/x"} })
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "a step that lists its files")
	fixture.write("cmd/x/x.go", "package main\n\nfunc main() { println() }\n")
	fixture.write("internal/y/y.go", "package y\n\nfunc y() {}\n")
	l := fixture.candidate()
	testcheck.NoError(t, l.fix(t.Context()))
	if derived := fixture.git("show", l.candidate+":docs/api_manifest.json"); derived != "package y" || fixture.read("docs/api_manifest.json") != "package y\n" {
		t.Fatalf("the commit takes the manifest %q and the checkout keeps %q, want both derived from the commit's internal/y/y.go", derived, fixture.read("docs/api_manifest.json"))
	}
	bound := string(testcheck.Must(os.ReadFile(boundFile))(t))
	if bound != dataDir {
		t.Fatalf("child process in candidate worktree saw OVERGO_DATA_ROOT=%q; want %q", bound, dataDir)
	}
}

// TestTheGeneratorsDeriveStrictlyInTheCandidateWorktree verifies SQA-563:
// api-manifest runs and writes strictly in the candidate worktree so preflights
// and refused landings never touch docs/api_manifest.json in the live checkout,
// a successful landing syncs the generated file into an untouched checkout, and
// an unrelated hand edit to docs/api_manifest.json in the live checkout stays
// intact across a successful landing.
func TestTheGeneratorsDeriveStrictlyInTheCandidateWorktree(t *testing.T) {
	t.Parallel()
	const generator = "package main\n\nimport \"os\"\n\nfunc main() {\n\tsource, _ := os.ReadFile(\"cmd/x/x.go\")\n\tos.WriteFile(\"docs/api_manifest.json\", source, 0o644)\n}\n"
	fixture := newCheckedFixture(t, map[string]string{
		"cmd/api-manifest/main.go": generator,
		"cmd/x/x.go":               "package main\n\nfunc main() {}\n",
		"docs/api_manifest.json":   "base\n",
	}, "grep -q println cmd/x/x.go")
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Steps[0].Files = []string{"cmd/x"}
		document.Items[0].Steps = append(document.Items[0].Steps, plan.Step{ID: "next", Title: "next", Verify: "grep -q println.2 cmd/x/x.go", Files: []string{"cmd/x"}})
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "fixture ready")
	msg := []byte("Generator test\n\nCause: verify SQA-563 candidate-only generators.\nPredicted effect: first-output holds.\n")

	// 1. Preflight leaves live checkout's docs/api_manifest.json untouched.
	fixture.write("cmd/x/x.go", "package main\n\nfunc main() { println(1) }\n")
	testcheck.Must(Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: msg, Log: &bytes.Buffer{}, Preflight: true}))(t)
	if got := fixture.read("docs/api_manifest.json"); got != "base\n" {
		t.Fatalf("preflight modified live docs/api_manifest.json to %q; want base", got)
	}

	// 2. Refused landing leaves live checkout's docs/api_manifest.json untouched.
	fixture.write("cmd/x/x.go", "package main\n\nfunc main() {}\n")
	if _, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: msg, Log: &bytes.Buffer{}}); err == nil {
		t.Fatal("expected landing with failing verify to be refused")
	}
	if got := fixture.read("docs/api_manifest.json"); got != "base\n" {
		t.Fatalf("refused landing modified live docs/api_manifest.json to %q; want base", got)
	}

	// 3. Successful landing commits the regenerated manifest and updates an untouched live checkout.
	wantFirst := "package main\n\nfunc main() { println(1) }\n"
	fixture.write("cmd/x/x.go", wantFirst)
	landed := testcheck.Must(Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: msg, Log: &bytes.Buffer{}}))(t)
	if committed := fixture.git("show", landed+":docs/api_manifest.json"); committed != strings.TrimSpace(wantFirst) {
		t.Fatalf("landed manifest = %q, want %q", committed, strings.TrimSpace(wantFirst))
	}
	if got := fixture.read("docs/api_manifest.json"); got != wantFirst {
		t.Fatalf("live docs/api_manifest.json after landing = %q, want %q", got, wantFirst)
	}
	if status := fixture.git("status", "--porcelain"); status != "" {
		t.Fatalf("live checkout dirty after landing: %q", status)
	}

	// 4. Successful landing preserves an unrelated hand-edit in live docs/api_manifest.json.
	wantSecond := "package main\n\nfunc main() { println(2) }\n"
	fixture.write("cmd/x/x.go", wantSecond)
	fixture.write("docs/api_manifest.json", "hand-edit\n")
	landed2 := testcheck.Must(Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/next", Message: msg, Log: &bytes.Buffer{}}))(t)
	if committed := fixture.git("show", landed2+":docs/api_manifest.json"); committed != strings.TrimSpace(wantSecond) {
		t.Fatalf("second landed manifest = %q, want %q", committed, strings.TrimSpace(wantSecond))
	}
	if got := fixture.read("docs/api_manifest.json"); got != "hand-edit\n" {
		t.Fatalf("landing overwrote unrelated hand-edit in docs/api_manifest.json: got %q, want hand-edit", got)
	}
}

// TestAGateCheckInheritsNoRecordingSetting holds a landing's checks to recording nothing (SQA-798: a pin a check wrote
// in the candidate's checkout, which is thrown away, passed the check and was lost). The session that starts the
// landing holds clioptions.RecordExactPinsEnvironment, and the change's test, which fails while its environment names
// the setting, passes in the gate: the landing dropped the setting before it started anything.
func TestAGateCheckInheritsNoRecordingSetting(t *testing.T) {
	t.Setenv(clioptions.RecordExactPinsEnvironment, "1")
	fixture := newCheckedFixture(t, map[string]string{"cmd/x/x.go": "package main\n\nfunc main() {}\n"}, "grep -q println cmd/x/x.go")
	editPlan(t, fixture, func(document *plan.Plan) { document.Items[0].Steps[0].Files = []string{"cmd/x"} })
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "a step that lists its files")
	fixture.write("cmd/x/x.go", "package main\n\nfunc main() { println() }\n")
	fixture.write("cmd/x/x_test.go", "package main\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\nfunc TestX(t *testing.T) {\n\tif set := os.Getenv(\""+
		clioptions.RecordExactPinsEnvironment+"\"); set != \"\" {\n\t\tt.Fatalf(\"a check inherited the recording setting %q\", set)\n\t}\n}\n")
	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
	var said bytes.Buffer
	if _, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: message, Log: &said}); err != nil {
		t.Fatalf("the landing was refused: %v\n%s", err, said.String())
	}
}
