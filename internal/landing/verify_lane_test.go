package landing

import (
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
)

// TestVerifyKeepsAnExactLanePassAfterCommit exercises the real landing,
// including its failed undo and the next commit's coverage decision.
func TestVerifyKeepsAnExactLanePassAfterCommit(t *testing.T) {
	// Only this group sees the private machine and data root. Each
	// parallel checkout changes its own model and holds its own turn.
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("verify-lane"))
	data := t.TempDir()
	testcheck.WriteTextFile(t, data, "overgodb-store/fixture", "")
	t.Setenv("OVERGO_DATA_ROOT", data)
	for i, tc := range []struct {
		lane, tags, flag, constraint string
		different, sibling           bool
	}{
		{"cuda", cudaTag, "-tags=cudatest", "", false, false},
		{"models", CycleTags, "-tags=" + CycleTags, "modeltest && integration", false, false},
		{"models", CycleTags, "-tags=modeltest", "modeltest", false, false},
		{"models-host", CycleTags, "--tags=integration", "integration", false, false},
		{"models", CycleTags, "-tags=modeltest", "modeltest", true, false},
		{"models", CycleTags, "-tags=modeltest", "modeltest", false, true},
		{"models", CycleTags, "-tags=modeltest", "modeltest", true, true},
	} {
		t.Run(tc.lane+"/"+tc.flag, func(t *testing.T) {
			t.Parallel()
			group := lane{name: tc.lane, tags: tc.tags}
			if group.name != "models-host" {
				group.environment = []string{cudaTestEnvironment}
			}
			group.packages = []string{"./internal/p"}
			name := "input-" + strconv.Itoa(i)
			input := filepath.Join(data, "models", name)
			testcheck.WriteTextFile(t, data, "models/"+name, "initial")
			source := strings.Replace(shippedModelTest, "modeltest", "cudatest", 1)
			if group.tags == CycleTags {
				source = `//go:build ` + tc.constraint + `

package p
import ("testing"; "os"; "path/filepath")
func TestShipped(t *testing.T) {
	if a() != "shipped" { t.Fatal(a()) }
	if _, err:=os.ReadFile(filepath.Join(os.Getenv("OVERGO_DATA_ROOT"),"models","` + name + `"));err!=nil { t.Fatal(err) }
}
`
			}
			check := "go test " + tc.flag + " ./internal/p -count=1 -run '^TestShipped$'"
			const file = "internal/p/p.go"
			files := map[string]string{
				"go.mod":                      "module overgo\n\ngo 1.26\n",
				".gitignore":                  "/.overgo-runtime/\n",
				file:                          "package p\n\nfunc a() string { return \"base\" }\n",
				"internal/p/p_device_test.go": source,
			}
			if tc.sibling {
				files["internal/p/sibling_test.go"] = "//go:build integration\n\npackage p\nimport \"testing\"\nfunc TestSibling(t *testing.T) {t.Fatal()}\n"
			}
			if tc.different {
				extra := "internal/p/extra.go"
				if tc.sibling {
					extra = "internal/p/extra_test.go"
				}
				files[extra] = "//go:build integration\n\npackage p\nfunc init() {panic(\"wrong build\")}\n"
			}
			f := newCheckedFixture(t, files, check)
			ctx := withLanes(atLaneTurn(t.Context(), testcheck.MachineName("verify-lane-turn-"+name)), []lane{group})
			f.git("update-ref", "refs/remotes/origin/main", "HEAD")
			f.write(file, "package p\n\nfunc a() string { return \"shipped\" }\n")
			var log strings.Builder
			head, err := Run(ctx, Options{Repo: f.repo, Ref: "row/do", Log: &log, Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")})
			if head == "" || err != nil {
				t.Fatalf("landing: %v\n%s", err, log.String())
			}
			trunk := trunkAt(t, f.repo)
			key := plan.PassedTest("overgo/internal/p", "TestShipped")
			pass := testcheck.Must(plan.ReadTestResults(trunk))(t)[key]
			reach := testcheck.Must(plan.ReadTestReach(trunk))(t)[key]
			if tc.different {
				if pass.Commit != "" || reach.Commit != "" {
					t.Fatalf("different build received credit: %+v, %+v", pass, reach)
				}
				return
			}
			if pass.Commit != head || pass.Failed || pass.Lane != group.name || pass.Reads == nil || reach.Commit != head || reach.Machine != plan.MachineIdentity() || !slices.Contains(slices.Collect(reach.Functions()), file+" a") {
				t.Fatalf("verification kept %+v, reach %+v at %s\n%s", pass, reach, head, log.String())
			}
			if tc.sibling {
				if current := testcheck.Must(CurrentPasses(ctx, f.repo, trunk, map[string]plan.TestResult{key: pass}))(t); !current("overgo/internal/p", "TestShipped") || current("overgo/internal/p", "TestSibling") {
					t.Fatal("only the selected test earns credit")
				}
				return
			}
			if got := testcheck.Must(PendingCheckpoint(ctx, trunk))(t); got != head {
				t.Fatalf("re-test still owes checked commit %s, got %q", head, got)
			}
			f.write(file, "package p\n\nfunc a() string { return \"changed\" }\n")
			f.git("add", file)
			f.git("commit", "-qm", "change executed code")
			if got := testcheck.Must(PendingCheckpoint(ctx, trunk))(t); got != head {
				t.Fatalf("changed code inherited the pass, got %q, want %s", got, head)
			}
			if group.tags == CycleTags {
				if pass.Reads[input] != plan.DataReadDigest(input) {
					t.Fatalf("data read missing: %v", pass.Reads)
				}
				testcheck.WriteTextFile(t, data, "models/"+name, "modified data")
				if got := testcheck.Must(PendingCheckpoint(ctx, trunk))(t); got != "" {
					t.Fatalf("changed model inherited the pass at %s", got)
				}
			}
		})
	}
}

// TestVerificationRejectsPartialLaneCredit exercises the gate with
// selectors the ordinary verifier still owns and two refusals after start.
func TestVerificationRejectsPartialLaneCredit(t *testing.T) {
	t.Parallel()
	const whole = "go test -tags=cudatest -count=1 ./internal/p -run '^TestShipped$'"
	const assertion = "if a() != \"shipped\" { t.Fatal(a()) }"
	for _, tc := range []struct {
		name, check, body string
		refuse            bool
	}{
		{"part", strings.Replace(whole, "Shipped$", "Shipped$/^one$", 1), "t.Run(\"one\", func(t *testing.T) { " + assertion + " })", false},
		{"environment", "ONLY=one " + whole, assertion, false},
		{"flag", whole + " -v", assertion, false},
		{"tag", strings.Replace(whole, "=cudatest", "=cudatest,extra", 1), assertion, false},
		{"skip", whole, "t.Skip(\"not exercised\")", true},
		{"failed", whole, "t.Fatal(\"failed\")", true},
		{"undo-passed", whole, "if a()==\"\" {t.Fatal(a())}", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			f := newCheckedFixture(t, map[string]string{
				"internal/p/p.go":             "package p\n\nfunc a() string { return \"base\" }\n",
				"internal/p/p_device_test.go": "//go:build cudatest\n\npackage p\n\nimport \"testing\"\n\nfunc TestShipped(t *testing.T) { " + tc.body + " }\n",
			}, tc.check)
			f.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped\" }\n")
			ctx := withLanes(atLaneTurn(t.Context(), testcheck.MachineName("verify-partial-"+tc.name)), []lane{{name: "cuda", tags: cudaTag, environment: []string{cudaTestEnvironment}, packages: []string{"./internal/p"}}})
			var log strings.Builder
			head, err := Run(ctx, Options{Repo: f.repo, Ref: "row/do", Log: &log, Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")})
			if (err != nil) != tc.refuse || (head == "") != tc.refuse || tc.refuse && !strings.Contains(log.String(), "verify") {
				t.Fatalf("landing: %s %v\n%s", head, err, log.String())
			}
			trunk := trunkAt(t, f.repo)
			key := plan.PassedTest("fixture/internal/p", "TestShipped")
			if _, kept := testcheck.Must(plan.ReadTestResults(trunk))(t)[key]; kept {
				t.Fatal("kept an unqualified result")
			}
			if _, kept := testcheck.Must(plan.ReadTestReach(trunk))(t)[key]; kept {
				t.Fatal("kept unqualified reach")
			}
		})
	}
}
