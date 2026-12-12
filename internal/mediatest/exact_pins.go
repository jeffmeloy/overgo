package mediatest

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"sync"
	"testing"

	"overgo/internal/atomicfile"
	"overgo/internal/cuda/cublas"
	"overgo/internal/devicelibraries"
	"overgo/internal/testcheck"
)

// ExactPinsPath is the record of every exact output pin a GPU test holds, from the checkout's root. A pin names the
// SHA-256 of one output on one numeric environment (devicelibraries.NumericEnvironment.Key), and only a run writes one
// (HoldExactPin), where the output's parity with its reference holds; no test and no document keeps a copy of it.
const ExactPinsPath = "docs/verification/exact-pins.json"

// ExactPin is one output's SHA-256 on one numeric environment, with the parity with its reference that let a run
// record it and the run that recorded it.
type ExactPin struct {
	Case        string `json:"case"`
	Environment string `json:"environment"`
	SHA256      string `json:"sha256"`
	// Inputs is the identity of the numerical inputs the output was computed from on the device libraries it ran on
	// (NumericalInputs.identity), none where its test names none: a pin of unknown provenance, which a run holds to
	// its reference as well as to the pin.
	Inputs     string `json:"inputs,omitempty"`
	Reference  string `json:"reference"`
	Gap        string `json:"gap"`
	RecordedBy string `json:"recorded_by"`
}

// NumericalInputs are what an exact output is computed from besides its numeric environment and the device libraries
// HoldExactPin reads: the SHA-256 of the kernel code it ran, its numeric policy (the node and the arithmetic it was
// built under), and the SHA-256 of its reference's values and of its input. A pin is reused while all of them and the
// libraries are the ones it was recorded with; a change to any invalidates it, and the run records the output again
// where its parity with its reference holds. None named (the zero value), or any left empty, is unknown provenance,
// and the output is held to its reference at every run as well as to its pin.
type NumericalInputs struct {
	Kernels, Policy, Reference, Input string
}

// identity is the SHA-256 of inputs on libraries' driver and CUDA version, which a pin records (ExactPin.Inputs); none
// where any is unknown.
func (inputs NumericalInputs) identity(libraries devicelibraries.Libraries) string {
	if inputs.Kernels == "" || inputs.Policy == "" || inputs.Reference == "" || inputs.Input == "" || libraries.Driver == "" || libraries.CUDA == 0 {
		return ""
	}
	hash := sha256.New()
	for _, part := range []string{inputs.Kernels, inputs.Policy, inputs.Reference, inputs.Input, libraries.Driver, strconv.Itoa(libraries.CUDA)} {
		fmt.Fprintf(hash, "%d:%s;", len(part), part)
	}
	return hex.EncodeToString(hash.Sum(nil))
}

// ExactPins is the record at ExactPinsPath, its pins ordered by case and environment.
type ExactPins struct {
	Pins []ExactPin `json:"pins"`
}

// Lookup returns the pin of the output name on environment.
func (pins ExactPins) Lookup(name string, environment devicelibraries.NumericEnvironment) (ExactPin, bool) {
	key := environment.Key()
	at := slices.IndexFunc(pins.Pins, func(pin ExactPin) bool { return pin.Case == name && pin.Environment == key })
	if at < 0 {
		return ExactPin{}, false
	}
	return pins.Pins[at], true
}

// ReadExactPins reads the record of the checkout at root.
func ReadExactPins(root string) (ExactPins, error) {
	var pins ExactPins
	data, err := os.ReadFile(filepath.Join(root, ExactPinsPath))
	if err != nil {
		return ExactPins{}, err
	}
	if err := json.Unmarshal(data, &pins); err != nil {
		return ExactPins{}, fmt.Errorf("%s: %w", ExactPinsPath, err)
	}
	return pins, nil
}

// Parity is an output's comparison with its reference, upstream's or ComfyUI's or an accepted output's: what it was
// compared with, the gap measured, and whether that gap lies within the comparison the test declares.
type Parity struct {
	Reference string
	Gap       string
	Holds     bool
}

// NoReference is the parity of an output whose test holds no reference to compare it with: none is recorded for it on
// an environment that has no pin, and the run fails saying so.
func NoReference() Parity { return Parity{} }

// recording keeps a process's runs from writing the record over each other. Runs in two processes that record at once
// can lose one pin, which the next run records again where its parity holds: a pin is never written that a run did not
// check.
var recording sync.Mutex

// HoldExactPin holds the output name, whose SHA-256 is digest, computed from inputs, to its pin on device 0's numeric
// environment (CheckExactPin), and fails with what parts them.
func HoldExactPin(t testing.TB, name, digest string, inputs NumericalInputs, parity func() Parity) {
	t.Helper()
	libraries := testcheck.Must(cublas.CardLibraries(0))(t)
	recorded, err := CheckExactPin(testcheck.RepoRoot(t), libraries, name, digest, inputs, t.Name(), parity)
	testcheck.NoError(t, err)
	if recorded {
		t.Logf("%s: recorded its exact pin %s on %s in %s; commit it with the change", name, digest, libraries.Numeric[0].Key(), ExactPinsPath)
	}
}

// CheckExactPin holds the output name, whose SHA-256 is digest, computed from inputs on libraries (one card's), to its
// pin in the record of the checkout at root on that card's numeric environment, run by the test run; it reports
// whether it recorded the pin, or why the output fails it:
//   - a pin recorded from the same numerical inputs on the same libraries is reused: the output must hash as it, and
//     its reference is not consulted
//   - a pin recorded from other inputs, and an output with no pin, are held to the reference (parity): where that
//     parity holds the run records the output with its inputs, replacing the pin; otherwise it records nothing
//   - a pin or an output of unknown inputs is held to the reference and to the pin both, and a pin of unknown inputs
//     takes the output's where both hold
func CheckExactPin(root string, libraries devicelibraries.Libraries, name, digest string, inputs NumericalInputs, run string, parity func() Parity) (bool, error) {
	if len(libraries.Numeric) != 1 {
		return false, fmt.Errorf("%s: an exact pin holds on one card's numeric environment, and the libraries name %d", name, len(libraries.Numeric))
	}
	environment, identity := libraries.Numeric[0], inputs.identity(libraries)
	recording.Lock()
	defer recording.Unlock()
	pins, err := ReadExactPins(root)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return false, err
	}
	key := environment.Key()
	pin, found := pins.Lookup(name, environment)
	known := found && pin.Inputs != "" && identity != ""
	if known && pin.Inputs == identity && pin.SHA256 == digest {
		return false, nil
	}
	measured := parity()
	switch {
	case found && pin.SHA256 != digest && (!known || pin.Inputs == identity):
		provenance := "from the numerical inputs its pin was recorded with"
		if !known {
			provenance = "the numerical inputs of its output or its pin unknown"
		}
		return false, fmt.Errorf("%s changed on %s, %s: its output hashes %s, its pin %s (recorded by %s); its parity with %s: %s. A run alone replaces a pin: "+
			"remove it from %s, and the next run records the output where its parity holds", name, key, provenance, digest, pin.SHA256, pin.RecordedBy,
			cmp.Or(measured.Reference, "no reference"), cmp.Or(measured.Gap, "none measured"), ExactPinsPath)
	case measured.Reference == "":
		return false, fmt.Errorf("%s has no exact pin on %s from its numerical inputs and its test no reference to check its parity with, so none is recorded (its output hashes %s)",
			name, key, digest)
	case !measured.Holds:
		return false, fmt.Errorf("%s has no exact pin on %s from its numerical inputs, and its parity with %s does not hold: %s; nothing is recorded (its output hashes %s)",
			name, key, measured.Reference, measured.Gap, digest)
	case found && identity == "":
		return false, nil
	}
	recorded := ExactPin{Case: name, Environment: key, SHA256: digest, Inputs: identity, Reference: measured.Reference, Gap: measured.Gap, RecordedBy: run}
	if at := slices.Index(pins.Pins, pin); found && at >= 0 {
		pins.Pins[at] = recorded
	} else {
		pins.Pins = append(pins.Pins, recorded)
	}
	slices.SortFunc(pins.Pins, func(left, right ExactPin) int {
		return cmp.Or(cmp.Compare(left.Case, right.Case), cmp.Compare(left.Environment, right.Environment))
	})
	data, err := json.MarshalIndent(pins, "", "  ")
	if err != nil {
		return false, err
	}
	if err := atomicfile.Write(filepath.Join(root, ExactPinsPath), append(data, '\n'), 0o644); err != nil {
		return false, fmt.Errorf("record %s's exact pin on %s: %w", name, key, err)
	}
	return true, nil
}
