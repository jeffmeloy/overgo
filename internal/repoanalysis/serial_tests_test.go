package repoanalysis

import (
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestATestThatGoesParallelAtItsOwnLevelIsNotSerial holds SerialTests, which the parallel-suites rule and the gate's
// rewrite both read, to a test's own t.Parallel() call wherever it stands at the test's level: one that first serves a
// child process it starts itself, and only then goes parallel, had been read as serial, and the rewrite gave it a second
// call, which panics (TestAReplayKeyNamesTheCodeThatComputesIt, SQA-709). A call inside a subtest leaves the test serial.
func TestATestThatGoesParallelAtItsOwnLevelIsNotSerial(t *testing.T) {
	t.Parallel()
	source := "package p\n\nimport \"testing\"\n\n" +
		"func TestServesItsChild(t *testing.T) {\n\tif child() {\n\t\trunChild(t)\n\t\treturn\n\t}\n\tt.Parallel()\n\tcheck(t)\n}\n\n" +
		"func TestParallelFirst(t *testing.T) {\n\tt.Parallel()\n}\n\n" +
		"func TestOnlyItsSubtestIsParallel(t *testing.T) {\n\tt.Run(\"sub\", func(t *testing.T) {\n\t\tt.Parallel()\n\t})\n}\n"
	var got []string
	for _, test := range testcheck.Must(SerialTests(source))(t) {
		got = append(got, test.Name)
	}
	if !slices.Equal(got, []string{"TestOnlyItsSubtestIsParallel"}) {
		t.Fatalf("SerialTests read %v as serial, want only the test whose subtest alone goes parallel", got)
	}
}
