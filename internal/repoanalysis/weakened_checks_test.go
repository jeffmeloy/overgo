package repoanalysis

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unicode"

	"overgo/internal/testcheck"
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

// unrecordedPins names each pin of the record after that the record before does not hold as it is and that does not
// carry what only a run writes (runWritten): a pin replaced or added by hand. A pin the change removes weakens nothing:
// the test's next run records its output again where its parity holds.
func unrecordedPins(before, after []byte) ([]string, error) {
	var held, now struct{ Pins []recordedPin }
	if err := json.Unmarshal(before, &held); err != nil {
		return nil, fmt.Errorf("the trunk's %s: %w", exactPinsRecord, err)
	}
	if err := json.Unmarshal(after, &now); err != nil {
		return nil, fmt.Errorf("the change's %s: %w", exactPinsRecord, err)
	}
	var refused []string
	for _, pin := range now.Pins {
		if slices.Contains(held.Pins, pin) || runWritten(pin) {
			continue
		}
		refused = append(refused, fmt.Sprintf("%s: the pin of %s on %s weakens a check: the change writes it by hand (recorded by %q); a run alone records a pin, where its output's parity with its reference holds (mediatest.HoldExactPin): remove it, and the test's next run records its output",
			exactPinsRecord, pin.Case, pin.Environment, pin.RecordedBy))
	}
	return refused, nil
}

// TestAChangeCannotWeakenACheckWithoutTheToolsEvidence holds the lines and the records a change writes to the
// evidence a weakened check would need (checks-the-agent-cannot-weaken), the half of the check read from the
// checkout's own change (readAddedLines); the landing's rules stage holds the declarations of a test the trunk holds
// that a change alters, its numbers, its skips and its build constraints. On 2026-12-05 two failing outputs were passed
// by raising their bounds by hand (relative L2 5e-4, MAE 3.5), reversed only because the owner noticed. An
// exact pin a change writes into the record carries what only a run writes where its parity holds (unrecordedPins): a
// pin replaced or added by hand, as two were on 2026-12-05 where their tests' parity did not hold, is refused.
func TestAChangeCannotWeakenACheckWithoutTheToolsEvidence(t *testing.T) {
	t.Parallel()
	tool := recordedPin{Case: "p/TestPicture/case-1", Environment: "cublaslt-130800-sm89-114sm", SHA256: strings.Repeat("a", 64),
		Reference: "upstream's picture", Gap: "max abs 0.002, within 0.01", RecordedBy: "TestPicture/case-1"}
	byHand := recordedPin{Case: "p/TestPicture/case-2", Environment: tool.Environment, SHA256: strings.Repeat("b", 64),
		Reference: "the accepted picture", Gap: "parts from it at relative L2 5e-4", RecordedBy: "by hand at 3f8a1c803, before this record"}
	record := func(pins ...recordedPin) []byte {
		return testcheck.Must(json.Marshal(struct {
			Pins []recordedPin `json:"pins"`
		}{pins}))(t)
	}
	trunk := record(tool, byHand)
	replaced, another, unmeasured := byHand, byHand, tool
	replaced.SHA256 = strings.Repeat("c", 64)
	another.Case = "p/TestPicture/case-3"
	unmeasured.Case, unmeasured.Gap = "p/TestPicture/case-4", ""
	rerecorded, unnamed := tool, tool
	rerecorded.SHA256, rerecorded.Environment = strings.Repeat("d", 64), "cublaslt-130900-sm89-114sm"
	unnamed.Case, unnamed.Inputs = "p/TestPicture/case-5", "the kernels at HEAD"
	named := rerecorded
	named.Inputs = strings.Repeat("e", 64)
	for _, weakening := range []struct {
		name   string
		record []byte
		names  string
	}{
		{"a pin replaced by hand", record(tool, replaced), "p/TestPicture/case-2"},
		{"a pin added by hand", record(tool, byHand, another), "p/TestPicture/case-3"},
		{"a pin recorded without the gap its parity held at", record(tool, byHand, unmeasured), "p/TestPicture/case-4"},
		{"a pin whose numerical inputs name no SHA-256", record(tool, byHand, unnamed), "p/TestPicture/case-5"},
	} {
		refused := testcheck.Must(unrecordedPins(trunk, weakening.record))(t)
		if len(refused) != 1 || !strings.Contains(refused[0], "the pin of "+weakening.names+" on ") || !strings.Contains(refused[0], "weakens a check") {
			t.Errorf("%s was refused as %q; want the pin of %s refused alone", weakening.name, refused, weakening.names)
		}
	}
	for _, admitted := range []struct {
		name   string
		record []byte
	}{
		{"the record unchanged", trunk},
		{"a pin removed for its next run to record", record(tool)},
		{"a pin a run recorded on another environment", record(tool, byHand, rerecorded)},
		{"a pin a run recorded from named numerical inputs", record(tool, byHand, named)},
	} {
		if refused := testcheck.Must(unrecordedPins(trunk, admitted.record))(t); len(refused) != 0 {
			t.Errorf("%s was refused: %q", admitted.name, refused)
		}
	}
	head := testcheck.Must(exec.Command("git", "-C", checkoutRoot, "show", "HEAD:"+exactPinsRecord).Output())(t)
	for _, refusal := range testcheck.Must(unrecordedPins(head, testcheck.Must(os.ReadFile(filepath.Join(checkoutRoot, exactPinsRecord)))(t)))(t) {
		t.Error(refusal)
	}
}
