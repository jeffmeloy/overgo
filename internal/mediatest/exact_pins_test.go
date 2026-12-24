package mediatest

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/devicelibraries"
	"overgo/internal/testcheck"
)

// TestAMissingPinIsRecordedOnlyWhereParityHolds holds CheckExactPin in a run that may record, on a record of its own
// and on invented numeric environments, for an output of the numerical inputs its pin was recorded from:
//   - an output on the environment its pin holds for passes where it hashes as the pin, records nothing, and fails
//     where it hashes otherwise, naming both digests and its parity, the record left as it was
//   - an output on an environment the record holds no pin for is compared with its reference: where that parity
//     holds, the run records the pin, with the reference, the gap and the run, and the next run holds the output to it
//   - where the parity does not hold, or the test has no reference, the run records nothing and fails naming the gap
//     or the missing reference
func TestAMissingPinIsRecordedOnlyWhereParityHolds(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	recorded := devicelibraries.NumericEnvironment{CuBLASLtVersion: 130800, GPUArch: "sm_89", SMCount: 114}
	on := func(environment devicelibraries.NumericEnvironment) devicelibraries.Libraries {
		return devicelibraries.Libraries{Driver: "NVIDIA 580.1", CUDA: 13040, Numeric: []devicelibraries.NumericEnvironment{environment}}
	}
	inputs := NumericalInputs{Kernels: "kernels", Policy: "exact", Reference: "reference", Input: "input"}
	pinned := ExactPin{Case: "package/TestPicture/case-1", Environment: recorded.Key(), SHA256: strings.Repeat("a", 64),
		Inputs: inputs.identity(on(recorded)), Reference: "the accepted picture", Gap: "none", RecordedBy: "TestPicture/case-1"}
	record := filepath.Join(root, "pins.json")
	testcheck.NoError(t, os.WriteFile(record, testcheck.Must(json.Marshal(ExactPins{Pins: []ExactPin{pinned}}))(t), 0o644))
	unchanged := func(rule string, before []byte) {
		t.Helper()
		if after := testcheck.Must(os.ReadFile(record))(t); !bytes.Equal(after, before) {
			t.Errorf("%s: the record changed:\n%s", rule, after)
		}
	}
	holds := func() Parity {
		return Parity{Reference: "upstream's picture", Gap: "max abs 0.002, within 0.01", Holds: true}
	}
	parts := func() Parity { return Parity{Reference: "upstream's picture", Gap: "max abs 0.4, outside 0.01"} }

	before := testcheck.Must(os.ReadFile(record))(t)
	if wrote, err := CheckExactPin(record, on(recorded), pinned.Case, pinned.SHA256, inputs, "TestPicture/case-1", true, parts); wrote || err != nil {
		t.Errorf("an output that hashes as its pin wrote %v and failed with %v", wrote, err)
	}
	changed := strings.Repeat("b", 64)
	wrote, err := CheckExactPin(record, on(recorded), pinned.Case, changed, inputs, "TestPicture/case-1", true, holds)
	if wrote || err == nil || !strings.Contains(err.Error(), changed) || !strings.Contains(err.Error(), pinned.SHA256) || !strings.Contains(err.Error(), "max abs 0.002") {
		t.Errorf("an output that hashes otherwise than its pin wrote %v and failed with %v; want a failure naming both digests and its parity", wrote, err)
	}
	unchanged("a changed output", before)

	unpinned := devicelibraries.NumericEnvironment{CuBLASLtVersion: 130900, GPUArch: "sm_89", SMCount: 114}
	for _, row := range []struct {
		rule   string
		parity func() Parity
		want   string
	}{
		{"parity that does not hold", parts, "max abs 0.4, outside 0.01"},
		{"no reference", NoReference, "no reference"},
	} {
		wrote, err := CheckExactPin(record, on(unpinned), pinned.Case, changed, inputs, "TestPicture/case-1", true, row.parity)
		if wrote || err == nil || !strings.Contains(err.Error(), row.want) || !strings.Contains(err.Error(), unpinned.Key()) {
			t.Errorf("an output with %s on an environment with no pin wrote %v and failed with %v; want a failure naming %q and %s", row.rule, wrote, err, row.want, unpinned.Key())
		}
		unchanged(row.rule, before)
	}

	if wrote, err := CheckExactPin(record, on(unpinned), pinned.Case, changed, inputs, "TestPicture/case-1", true, holds); !wrote || err != nil {
		t.Fatalf("an output whose parity holds on an environment with no pin wrote %v and failed with %v; want its pin recorded", wrote, err)
	}
	pins := testcheck.Must(ReadExactPins(record))(t)
	want := ExactPin{Case: pinned.Case, Environment: unpinned.Key(), SHA256: changed, Inputs: inputs.identity(on(unpinned)), Reference: "upstream's picture", Gap: "max abs 0.002, within 0.01", RecordedBy: "TestPicture/case-1"}
	if got, found := pins.Lookup(pinned.Case, unpinned); !found || got != want || len(pins.Pins) != 2 {
		t.Errorf("the record holds %+v; want the pin it had and %+v", pins.Pins, want)
	}
	if kept, found := pins.Lookup(pinned.Case, recorded); !found || kept != pinned {
		t.Errorf("recording a pin on %s left %+v on %s; want %+v", unpinned.Key(), kept, recorded.Key(), pinned)
	}
	before = testcheck.Must(os.ReadFile(record))(t)
	if wrote, err := CheckExactPin(record, on(unpinned), pinned.Case, changed, inputs, "TestPicture/case-1", true, parts); wrote || err != nil {
		t.Errorf("the next run of the recorded output wrote %v and failed with %v; want it held to its pin", wrote, err)
	}
	if wrote, err := CheckExactPin(record, on(unpinned), pinned.Case, pinned.SHA256, inputs, "TestPicture/case-1", true, holds); wrote || err == nil {
		t.Errorf("an output that changed from the pin just recorded wrote %v and failed with %v; want it refused, the pin unreplaced", wrote, err)
	}
	unchanged("a run after the pin was recorded", before)
}

// TestExactPinVerificationNeverWrites holds CheckExactPin in a run that records nothing, as every check is (SQA-798: a
// pin a check wrote in a checkout that is thrown away passed the check and was lost), on a record of its own:
//   - an output with no pin on its environment, and one whose bits moved from a pin recorded from other numerical
//     inputs, fail though their parity with the reference holds, naming that parity, the output's digest and what the
//     record holds, the record's bytes left as they were; the same call in a run that may record writes the pin
//   - an output that hashes as a pin recorded from other inputs passes where its parity with the reference holds, and
//     fails where it does not; a run that may record writes its inputs
//   - an output that hashes as its pin, from the inputs the pin was recorded with, passes, its reference not consulted
//   - an output that hashes otherwise than its pin from the same inputs is drift: refused whichever the run, the pin
//     never replaced
//   - where the parity does not hold, or there is no reference, neither run writes
func TestExactPinVerificationNeverWrites(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	environment := devicelibraries.NumericEnvironment{CuBLASLtVersion: 130800, GPUArch: "sm_89", SMCount: 114}
	libraries := devicelibraries.Libraries{Driver: "NVIDIA 580.1", CUDA: 13040, Numeric: []devicelibraries.NumericEnvironment{environment}}
	inputs := NumericalInputs{Kernels: "kernels", Policy: "exact", Reference: "reference", Input: "input"}
	changedKernels := inputs
	changedKernels.Kernels = "kernels after a change"
	const pinned, unpinned, run = "package/TestPicture/pinned", "package/TestPicture/unpinned", "TestPicture/pinned"
	digest, moved := strings.Repeat("a", 64), strings.Repeat("b", 64)
	record := filepath.Join(root, "pins.json")
	standing := ExactPin{Case: pinned, Environment: environment.Key(), SHA256: digest, Inputs: inputs.identity(libraries),
		Reference: "upstream's picture", Gap: "max abs 0.002, within 0.01", RecordedBy: run}
	committed := append(testcheck.Must(json.MarshalIndent(ExactPins{Pins: []ExactPin{standing}}, "", "  "))(t), '\n')
	holds := Parity{Reference: "upstream's picture", Gap: "max abs 0.002, within 0.01", Holds: true}
	parts := Parity{Reference: "upstream's picture", Gap: "max abs 0.4, outside 0.01"}

	for _, row := range []struct {
		rule         string
		name, digest string
		inputs       NumericalInputs
		parity       Parity
		// passes is whether a run that records nothing passes, records whether a run that may record writes, and names
		// what the failure of the run that records nothing says.
		passes, records bool
		names           []string
	}{
		{"an output that hashes as its pin", pinned, digest, inputs, parts, true, false, nil},
		{"an output with no pin, its parity holding", unpinned, moved, inputs, holds, false, true,
			[]string{"holds no pin", moved, "max abs 0.002, within 0.01", "records nothing", environment.Key()}},
		{"a pin recorded from other inputs, the output unchanged", pinned, digest, changedKernels, holds, true, true, nil},
		{"a pin recorded from other inputs, the output unchanged, its parity parted", pinned, digest, changedKernels, parts, false, false,
			[]string{"does not hold", "max abs 0.4, outside 0.01"}},
		{"a pin recorded from other inputs, the output moved", pinned, moved, changedKernels, holds, false, true,
			[]string{"recorded from other numerical inputs", moved, "records nothing"}},
		{"drift from the same inputs, its parity holding", pinned, moved, inputs, holds, false, false, []string{moved, digest, "changed"}},
		{"an output with no pin, its parity parted", unpinned, moved, inputs, parts, false, false, []string{"does not hold", "max abs 0.4, outside 0.01"}},
		{"an output with no pin and no reference", unpinned, moved, inputs, NoReference(), false, false, []string{"no reference"}},
	} {
		testcheck.NoError(t, os.WriteFile(record, committed, 0o644))
		asked := false
		wrote, err := CheckExactPin(record, libraries, row.name, row.digest, row.inputs, run, false, func() Parity { asked = true; return row.parity })
		if wrote || (err == nil) != row.passes {
			t.Errorf("%s, in a run that records nothing: wrote %v and failed with %v; want it to pass %v and write nothing", row.rule, wrote, err, row.passes)
		}
		if changed := row.inputs != inputs; row.passes && asked != changed {
			t.Errorf("%s: its reference was consulted %v; want that only for a pin recorded from other inputs", row.rule, asked)
		}
		for _, named := range row.names {
			if err != nil && !strings.Contains(err.Error(), named) {
				t.Errorf("%s fails with %v; want it to name %q", row.rule, err, named)
			}
		}
		if errors.Is(err, errUnrecorded) != (row.records && !row.passes) {
			t.Errorf("%s fails with %v; want it to say a recording run would write it only where one would (%v)", row.rule, err, row.records)
		}
		if after := testcheck.Must(os.ReadFile(record))(t); !bytes.Equal(after, committed) {
			t.Errorf("%s: a run that records nothing changed the record:\n%s", row.rule, after)
		}
		wrote, err = CheckExactPin(record, libraries, row.name, row.digest, row.inputs, run, true, func() Parity { return row.parity })
		if wrote != row.records || (err == nil) != (row.passes || row.records) {
			t.Errorf("%s, in a run that may record: wrote %v and failed with %v; want it to write %v", row.rule, wrote, err, row.records)
		}
		if after := testcheck.Must(os.ReadFile(record))(t); bytes.Equal(after, committed) == row.records {
			t.Errorf("%s: a run that may record left the record changed %v; want %v:\n%s", row.rule, !bytes.Equal(after, committed), row.records, after)
		}
	}
}

// TestTheRecordingCommandNamesItsOwnRun holds the command a failed pin prints to this test binary: its package, its
// build tags where it has any, the test's top-level name, and the setting that lets a run record.
func TestTheRecordingCommandNamesItsOwnRun(t *testing.T) {
	t.Parallel()
	command := recordingCommand("TestPicture/case-1")
	for _, part := range []string{"OVERGO_RECORD_EXACT_PINS=1 ", " -run-tests -card", " -packages ./internal/mediatest", " -run '^TestPicture$'"} {
		if !strings.Contains(command, part) {
			t.Errorf("the recording command is %q; want it to hold %q", command, part)
		}
	}
}
