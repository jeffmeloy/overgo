//go:build wholetree

package landing_test

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

// TestPinnedOracleComparisonsAcrossPackages requires a pass for each comparison,
// including the individual formats and corpora. A parent can pass when a
// subtest skips or disappears. The child tests read only pinned captures,
// never an executable supplied by the environment.
func TestPinnedOracleComparisonsAcrossPackages(t *testing.T) {
	t.Parallel()
	checks := []struct {
		pkg, test string
		cases     []string
	}{
		{"./internal/quant", "TestQuantizeWeightedMatchesPinnedGGML", []string{"iq2_xxs", "iq2_xs", "iq1_s", "iq1_m"}},
		{"./internal/gguf", "TestWriterAcceptedByPinnedLlamaCPPGGUFHash", nil},
		{"./internal/gguf", "TestQuantizerOutputAcceptedByPinnedLlamaCPPGGUFHash", nil},
		{"./internal/gguf", "TestSplitWriterAcceptedByPinnedLlamaCPPMerge", nil},
		{"./cmd/gguf", "TestExecuteMatchesPinnedLlamaCPPGGUFHash", nil},
		{"./internal/tokenizer", "TestUpstreamTokenizerCorpus", []string{"qwen2", "qwen35", "deepseek-llm", "gpt-2", "llama-spm", "llama-bpe", "bert-bge"}},
	}
	var names, packages []string
	for _, check := range checks {
		names = append(names, check.test)
		if !slices.Contains(packages, check.pkg) {
			packages = append(packages, check.pkg)
		}
	}
	args := []string{"test", "-json", "-count=1", "-run", "^(" + strings.Join(names, "|") + ")$"}
	report, err := testevidence.RunGoTestCommand(t.Context(), processcontrol.Command{
		Path: "go", Dir: testcheck.RepoRoot(t), Args: append(args, packages...),
	}, testevidence.GoTestOptions{DiagnosticBytes: clioptions.DiagnosticTailBytes})
	if err != nil {
		t.Fatalf("oracle comparisons: %v\n%s", err, strings.Join(report.Diagnostics, "\n"))
	}
	for _, check := range checks {
		require := func(name string) {
			t.Helper()
			testcheck.NoError(t, oraclePass(report, check.pkg, name))
		}
		require(check.test)
		for _, c := range check.cases {
			require(check.test + "/" + c)
		}
		t.Logf("%s %s %v", check.pkg, check.test, check.cases)
	}
}
