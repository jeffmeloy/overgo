package repoanalysis

import (
	"slices"
	"strings"
	"testing"
	"unicode"
)

// runWritten says pin carries what only a run writes, where its output's parity with its reference holds
// (mediatest.HoldExactPin): the run's name as testing gives it (a test's name and its subtests', which holds no space),
// the reference the parity was checked against and the gap measured, the numeric environment, the output's SHA-256 and
// the identity of its numerical inputs, a SHA-256 too where its test names them.
func runWritten(pin recordedPin) bool {
	return strings.HasPrefix(pin.RecordedBy, "Test") && !strings.ContainsFunc(pin.RecordedBy, unicode.IsSpace) &&
		pin.Reference != "" && pin.Gap != "" && pin.Environment != "" && slices.Equal(sha256Hexes([]byte(pin.SHA256)), []string{pin.SHA256}) &&
		(pin.Inputs == "" || slices.Equal(sha256Hexes([]byte(pin.Inputs)), []string{pin.Inputs}))
}

// TestAChangeCannotWeakenACheckWithoutTheToolsEvidence checks the evidence required of a new or replaced pin.
// TestNoPinIsKeptByHand applies the same rule to every file, including unchanged pins.
func TestAChangeCannotWeakenACheckWithoutTheToolsEvidence(t *testing.T) {
	t.Parallel()
	tool := recordedPin{Case: "p/TestPicture/case-1", Environment: "cublaslt-130800-sm89-114sm", SHA256: strings.Repeat("a", 64),
		Reference: "upstream's picture", Gap: "max abs 0.002, within 0.01", RecordedBy: "TestPicture/case-1"}
	byHand := recordedPin{Case: "p/TestPicture/case-2", Environment: tool.Environment, SHA256: strings.Repeat("b", 64),
		Reference: "the accepted picture", Gap: "parts from it at relative L2 5e-4", RecordedBy: "by hand at 3f8a1c803, before this record"}
	unmeasured, unnamed, named := tool, tool, tool
	unmeasured.Gap = ""
	unnamed.Inputs = "the kernels at HEAD"
	named.Inputs = strings.Repeat("e", 64)
	for _, pin := range []recordedPin{byHand, unmeasured, unnamed} {
		if runWritten(pin) {
			t.Errorf("accepted an unsupported pin %+v", pin)
		}
	}
	for _, pin := range []recordedPin{tool, named} {
		if !runWritten(pin) {
			t.Errorf("refused a recorded pin %+v", pin)
		}
	}
}
