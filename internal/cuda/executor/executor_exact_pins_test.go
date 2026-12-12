//go:build cudatest

package executor

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/cuda/cublas"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/kernel"
	"overgo/internal/devicelibraries"
	"overgo/internal/mediatest"
	"overgo/internal/testcheck"
)

// executorPin is one executor output a test holds to its exact pin (mediatest.HoldExactPin): its values, the numerical
// inputs it was computed from and its parity with its host reference.
type executorPin struct {
	got    []float32
	inputs mediatest.NumericalInputs
	parity mediatest.Parity
}

// newExecutorPin is the pin of got, computed under policy from input, whose host reference is the values reference
// (each value's bytes) and whose parity with it is parity. Its kernel code is the modules every executor run loads, in
// ensureResources's order: each run loads them all, so a change to any invalidates every executor pin.
func newExecutorPin(t testing.TB, got []float32, policy string, reference []byte, parity mediatest.Parity, input ...[]byte) executorPin {
	t.Helper()
	modules := [kernelModuleCount]string{kernel.OpsF32SHA256, kernel.OpsNativeSHA256, kernel.StrataQsaSHA256, kernel.StrataNativeSHA256}
	if slices.Contains(modules[:], "") {
		t.Fatalf("the executor loads %d kernel modules and its pins name %q", kernelModuleCount, modules)
	}
	digest := func(parts ...[]byte) string {
		hash := sha256.New()
		for _, part := range parts {
			hash.Write(part)
		}
		return hex.EncodeToString(hash.Sum(nil))
	}
	return executorPin{got: got, parity: parity, inputs: mediatest.NumericalInputs{
		Kernels: strings.Join(modules[:], " "), Policy: policy, Reference: digest(reference), Input: digest(input...),
	}}
}

// digest is the SHA-256 of the output's bytes.
func (p executorPin) digest() string {
	digest := sha256.Sum256(driver.Bytes(p.got))
	return hex.EncodeToString(digest[:])
}

// hold holds the output to its pin in the record, named by the test that runs it.
func (p executorPin) hold(t *testing.T) {
	t.Helper()
	mediatest.HoldExactPin(t, "executor/"+t.Name(), p.digest(), p.inputs, func() mediatest.Parity { return p.parity })
}

// TestPinReuseRequiresMatchingNumericalInputs holds an executor output's exact pin, on a record of its own, to the
// numerical inputs it was computed from (mediatest.CheckExactPin), with the Q1_0 case one-block-one-row run on the card:
//   - two runs compute the same output from the same named inputs; the first records its pin where its parity with the
//     host reference holds, and the second reuses it without consulting the reference, as it does after another
//     case's pin is recorded from other inputs
//   - a change to any one of the kernel code, the numeric policy, the device libraries, the reference or the input
//     invalidates the pin: an output whose bits moved is held to the reference, refused with the record left as it was
//     where that parity does not hold, and recorded where it does
//   - a pin of unknown provenance, and an output whose inputs are unknown, are held to the reference at every run as
//     well as to the pin, and a pin of unknown provenance takes the output's inputs where both hold
//   - a run that records nothing refuses every output a recording run would write, a first pin and one whose inputs
//     changed alike, and leaves the record as it was
func TestPinReuseRequiresMatchingNumericalInputs(t *testing.T) {
	cuda := newFixtureExecutor(t)
	libraries := testcheck.Must(cublas.CardLibraries(cudaFixtureDevice))(t)
	c := q1PinnedCases[slices.IndexFunc(q1PinnedCases, func(c q1PinnedCase) bool { return c.name == "one-block-one-row" })]
	first, second := c.run(t, cuda), c.run(t, cuda)
	if first.digest() != second.digest() || first.inputs != second.inputs {
		t.Fatalf("two runs of %s computed %s from %+v and %s from %+v; want one output from one set of inputs", c.name, first.digest(), first.inputs, second.digest(), second.inputs)
	}
	if !first.parity.Holds {
		t.Fatalf("%s parts from %s: %s", c.name, first.parity.Reference, first.parity.Gap)
	}
	parts := mediatest.Parity{Reference: first.parity.Reference, Gap: "outside its bound"}
	root := t.TempDir()
	record := filepath.Join(root, filepath.FromSlash(mediatest.ExactPinsPath))
	// The record's folder stands in a checkout; the run writes the record, never its folder.
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(record), 0o755))
	const name, run = "executor/one-block-one-row", "TestPinReuseRequiresMatchingNumericalInputs"
	// check runs CheckExactPin and holds what it wrote, whether it consulted the reference and whether it refused. A run
	// records only what it is told it may: what a recording run would write, a run that records nothing refuses first,
	// the record left as it was, and every other outcome is that of a run that records nothing.
	check := func(rule string, on devicelibraries.Libraries, pinCase, digest string, inputs mediatest.NumericalInputs, parity mediatest.Parity, wrote, consulted, refused bool) {
		t.Helper()
		before, _ := os.ReadFile(record)
		if wrote {
			recorded, err := mediatest.CheckExactPin(root, on, pinCase, digest, inputs, run, false, func() mediatest.Parity { return parity })
			if after, _ := os.ReadFile(record); recorded || err == nil || !bytes.Equal(after, before) {
				t.Errorf("%s, by a run that records nothing: wrote %v, failed with %v, the record now:\n%s\nwant it refused and the record as it was", rule, recorded, err, after)
			}
		}
		asked := false
		recorded, err := mediatest.CheckExactPin(root, on, pinCase, digest, inputs, run, wrote, func() mediatest.Parity { asked = true; return parity })
		if recorded != wrote || asked != consulted || (err != nil) != refused {
			t.Errorf("%s: wrote %v, consulted the reference %v, failed with %v; want %v, %v, refused %v", rule, recorded, asked, err, wrote, consulted, refused)
		}
		if after, _ := os.ReadFile(record); !wrote && !bytes.Equal(after, before) {
			t.Errorf("%s: the record changed:\n%s", rule, after)
		}
	}
	moved := strings.Repeat("0", 64)
	check("the first run", libraries, name, first.digest(), first.inputs, first.parity, true, true, false)
	check("a run of the same inputs", libraries, name, second.digest(), second.inputs, parts, false, false, false)
	other := first.inputs
	other.Input += " another case's"
	check("another case's run", libraries, "executor/another", moved, other, first.parity, true, true, false)
	check("a run after another case's", libraries, name, second.digest(), second.inputs, parts, false, false, false)

	driverChanged := libraries
	driverChanged.Driver += " (another build)"
	for _, change := range []struct {
		rule string
		on   devicelibraries.Libraries
		// field is the input the change moves, none where it moves the libraries.
		field func(*mediatest.NumericalInputs) *string
	}{
		{"changed kernel code", libraries, func(inputs *mediatest.NumericalInputs) *string { return &inputs.Kernels }},
		{"a changed numeric policy", libraries, func(inputs *mediatest.NumericalInputs) *string { return &inputs.Policy }},
		{"changed device libraries", driverChanged, nil},
		{"a changed reference", libraries, func(inputs *mediatest.NumericalInputs) *string { return &inputs.Reference }},
		{"a changed input", libraries, func(inputs *mediatest.NumericalInputs) *string { return &inputs.Input }},
	} {
		changed := first.inputs
		if change.field != nil {
			*change.field(&changed) += " changed"
		}
		check(change.rule+", its parity parted", change.on, name, moved, changed, parts, false, true, true)
		check(change.rule+", its parity held", change.on, name, moved, changed, first.parity, true, true, false)
		check(change.rule+", run again", change.on, name, moved, changed, parts, false, false, false)
		check(change.rule+", undone", libraries, name, first.digest(), first.inputs, first.parity, true, true, false)
	}
	check("the same inputs after the changes", libraries, name, second.digest(), second.inputs, parts, false, false, false)
	check("the same inputs, the bits moved", libraries, name, moved, second.inputs, first.parity, false, true, true)

	testcheck.NoError(t, os.Remove(record))
	unknown := mediatest.NumericalInputs{}
	check("an output of unknown inputs with no pin", libraries, name, first.digest(), unknown, first.parity, true, true, false)
	check("a pin of unknown provenance, its parity parted", libraries, name, first.digest(), first.inputs, parts, false, true, true)
	check("a pin of unknown provenance, the bits moved", libraries, name, moved, first.inputs, first.parity, false, true, true)
	check("an output of unknown inputs, its parity parted", libraries, name, first.digest(), unknown, parts, false, true, true)
	check("an output of unknown inputs, its parity held", libraries, name, first.digest(), unknown, first.parity, false, true, false)
	check("a pin of unknown provenance, its parity held", libraries, name, first.digest(), first.inputs, first.parity, true, true, false)
	check("the pin, its provenance known", libraries, name, second.digest(), second.inputs, parts, false, false, false)
	check("an output of unknown inputs against a known pin", libraries, name, first.digest(), unknown, parts, false, true, true)
}
