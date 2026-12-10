package main

import (
	"bytes"
	"errors"
	"fmt"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
	"overgo/internal/testskip"
)

func TestCIRequiredEvidenceCommand(t *testing.T) {
	t.Parallel()
	events := fmt.Sprintf(
		"{\"Action\":\"pass\",\"Package\":\"x\",\"Test\":\"TestX\"}\n"+
			"{\"Action\":\"attr\",\"Package\":\"x\",\"Test\":\"TestSlow\",\"Key\":%q,\"Value\":%q}\n"+
			"{\"Action\":\"skip\",\"Package\":\"x\",\"Test\":\"TestSlow\"}\n"+
			"{\"Action\":\"pass\",\"Package\":\"x\"}\n",
		testskip.Key, testskip.KindInapplicable,
	)
	var output bytes.Buffer
	err := runTests(t.TempDir(), []string{"./..."}, &output, func([]string) (testevidence.GoTestReport, error) {
		return testevidence.ReadGoTestJSON(strings.NewReader(events), testevidence.GoTestOptions{DiagnosticBytes: clioptions.DiagnosticTailBytes})
	})
	if err != nil || !strings.Contains(output.String(), "tests=1 classified_skips=1") {
		t.Fatalf("err=%v output=%q", err, output.String())
	}

	output.Reset()
	err = runTests(t.TempDir(), nil, &output, func([]string) (testevidence.GoTestReport, error) {
		report, err := testevidence.ReadGoTestJSON(strings.NewReader("{\"Action\":\"skip\",\"Package\":\"x\",\"Test\":\"TestMystery\"}\n"), testevidence.GoTestOptions{Short: true, DiagnosticBytes: clioptions.DiagnosticTailBytes})
		return report, errors.Join(err, errors.New("exit status 1"))
	})
	if err == nil || !strings.Contains(output.String(), "evidence rejected") {
		t.Fatalf("incomplete evidence was accepted: err=%v output=%q", err, output.String())
	}
}

// TestValidateTestsRunsWholeTreeSuite holds validate -tests, the command CI runs, to running the whole-tree tests over
// the whole tree (SQA-729): go test ./... builds none of them, and CI had vetted them alone. A module's failing
// whole-tree test refuses validate -tests over ./..., and a narrower run, which is not the whole tree, leaves it out.
func TestValidateTestsRunsWholeTreeSuite(t *testing.T) {
	t.Parallel()
	module := t.TempDir()
	testcheck.WriteTextFile(t, module, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, module, "internal/plain/plain_test.go", "package plain\n\nimport \"testing\"\n\nfunc TestPlain(t *testing.T) {}\n")
	testcheck.WriteTextFile(t, module, "cmd/whole/whole_test.go", "//go:build wholetree\n\npackage whole\n\nimport \"testing\"\n\n"+
		"func TestWholeTreeInvariant(t *testing.T) { t.Fatal(\"the whole-tree invariant is broken\") }\n")
	run := func(packages ...string) (string, error) {
		var output strings.Builder
		err := runTests(module, packages, &output, func(args []string) (testevidence.GoTestReport, error) {
			return runGoTest(t.Context(), module, args)
		})
		return output.String(), err
	}
	if output, err := run(); err == nil || !strings.Contains(output, "TestWholeTreeInvariant") {
		t.Fatalf("validate -tests over the whole tree passed its broken whole-tree test: err=%v output=%s", err, output)
	}
	if output, err := run("./internal/..."); err != nil || strings.Contains(output, "wholetree") {
		t.Fatalf("validate -tests over one subtree ran the whole-tree tests: err=%v output=%s", err, output)
	}
}
