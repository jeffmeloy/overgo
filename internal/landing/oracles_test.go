package landing_test

import (
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

func oraclePass(report testevidence.GoTestReport, pkg, name string) error {
	return testevidence.RequiredPass(report, []string{pkg}, func(test string) bool { return test == name })
}

// TestPinnedOracleComparisonsExecute holds the cross-package runner's pass
// check to a particular child. A green parent and a green sibling cannot
// replace a missing or skipped vocabulary.
func TestPinnedOracleComparisonsExecute(t *testing.T) {
	t.Parallel()
	const events = `{"Action":"start","Package":"overgo/internal/tokenizer"}
{"Action":"run","Package":"overgo/internal/tokenizer","Test":"TestUpstreamTokenizerCorpus"}
{"Action":"run","Package":"overgo/internal/tokenizer","Test":"TestUpstreamTokenizerCorpus/qwen2"}
{"Action":"pass","Package":"overgo/internal/tokenizer","Test":"TestUpstreamTokenizerCorpus/qwen2"}
{"Action":"pass","Package":"overgo/internal/tokenizer","Test":"TestUpstreamTokenizerCorpus"}
{"Action":"pass","Package":"overgo/internal/tokenizer"}
`
	const pkg = "./internal/tokenizer"
	const name = "TestUpstreamTokenizerCorpus/qwen2"
	report := testcheck.Must(testevidence.GoTestJSONReport(events))(t)
	testcheck.NoError(t, oraclePass(report, pkg, name))
	if oraclePass(report, pkg, name+"-missing") == nil || oraclePass(report, "./internal/gguf", name) == nil {
		t.Fatal("credited a missing comparison")
	}
	skipped := testcheck.Must(testevidence.GoTestJSONReport(strings.Replace(events, `"pass"`, `"skip"`, 1)))(t)
	if oraclePass(skipped, pkg, name) == nil {
		t.Fatal("credited a skipped comparison")
	}
}
