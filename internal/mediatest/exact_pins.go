package mediatest

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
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
	Reference   string `json:"reference"`
	Gap         string `json:"gap"`
	RecordedBy  string `json:"recorded_by"`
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

// HoldExactPin holds the output name, whose SHA-256 is digest, to its pin on device 0's numeric environment. Where the
// record holds one, the digest must be it. Where it holds none, the output is compared with its reference (parity),
// and the pin is recorded only where that parity holds; otherwise the run fails with the gap and records nothing.
func HoldExactPin(t testing.TB, name, digest string, parity func() Parity) {
	t.Helper()
	environment := testcheck.Must(cublas.DetectNumericEnvironment(0))(t)
	recorded, err := checkExactPin(testcheck.RepoRoot(t), environment, name, digest, t.Name(), parity)
	testcheck.NoError(t, err)
	if recorded {
		t.Logf("%s: recorded its exact pin %s on %s in %s; commit it with the change", name, digest, environment.Key(), ExactPinsPath)
	}
}

// checkExactPin is HoldExactPin on the checkout at root and on environment, run by the test run: whether it recorded
// the pin, or why the output fails it.
func checkExactPin(root string, environment devicelibraries.NumericEnvironment, name, digest, run string, parity func() Parity) (bool, error) {
	recording.Lock()
	defer recording.Unlock()
	pins, err := ReadExactPins(root)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return false, err
	}
	key := environment.Key()
	if pin, found := pins.Lookup(name, environment); found {
		if pin.SHA256 == digest {
			return false, nil
		}
		measured := parity()
		return false, fmt.Errorf("%s changed on %s: its output hashes %s, its pin %s (recorded by %s); its parity with %s: %s. A run alone replaces a pin: "+
			"remove it from %s, and the next run records the output where its parity holds", name, key, digest, pin.SHA256, pin.RecordedBy,
			cmp.Or(measured.Reference, "no reference"), cmp.Or(measured.Gap, "none measured"), ExactPinsPath)
	}
	measured := parity()
	switch {
	case measured.Reference == "":
		return false, fmt.Errorf("%s has no exact pin on %s and its test no reference to check its parity with, so none is recorded (its output hashes %s)",
			name, key, digest)
	case !measured.Holds:
		return false, fmt.Errorf("%s has no exact pin on %s, and its parity with %s does not hold: %s; nothing is recorded (its output hashes %s)",
			name, key, measured.Reference, measured.Gap, digest)
	}
	pins.Pins = append(pins.Pins, ExactPin{Case: name, Environment: key, SHA256: digest, Reference: measured.Reference, Gap: measured.Gap, RecordedBy: run})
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
