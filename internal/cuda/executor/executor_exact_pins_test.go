//go:build cudatest

package executor

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/cuda/cublas"
	"overgo/internal/cuda/device"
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

// pinKernels traces only the run that produced the pinned output on the fixture worker.
func pinKernels(t *testing.T, cuda *Executor, run func()) string {
	t.Helper()
	census := map[string]int{}
	var previous *device.LaunchTrace
	testcheck.NoError(t, cuda.worker.Do(t.Context(), func(state *device.State) error {
		previous, state.Trace = state.Trace, &device.LaunchTrace{Census: census}
		return nil
	}))
	defer func() {
		testcheck.NoError(t, cuda.worker.Do(context.WithoutCancel(t.Context()), func(state *device.State) error {
			state.Trace = previous
			return nil
		}))
	}()
	run()
	var key string
	testcheck.NoError(t, cuda.worker.Do(t.Context(), func(state *device.State) error {
		var err error
		key, err = launchedModuleKey(state.Driver, census)
		return err
	}))
	return key
}

// launchedModuleKey hashes the selected PTX once per launched module in ensureResources order.
func launchedModuleKey(lib *driver.Library, census map[string]int) (string, error) {
	if len(census) == 0 {
		return "", fmt.Errorf("no kernel launches for the pinned output")
	}
	var used [kernelModuleCount]bool
	for name, count := range census {
		id := slices.Index(kernelFunctionNames[:], name)
		if id < 0 || count <= 0 {
			return "", fmt.Errorf("invalid kernel census entry %q: %d launches", name, count)
		}
		used[kernelFunctionModules[id]] = true
	}
	var digests []string
	for index, module := range [kernelModuleCount][]byte{kernel.OpsF32PTX, kernel.OpsNativePTX, kernel.StrataQsaPTX, kernel.StrataNativePTX} {
		if !used[index] {
			continue
		}
		ptx, err := kernel.SelectPTX(lib, module)
		if err != nil {
			return "", err
		}
		sum := sha256.Sum256(ptx)
		digests = append(digests, hex.EncodeToString(sum[:]))
	}
	return strings.Join(digests, " "), nil
}

// newExecutorPin binds got to its launched kernels, policy, reference and input bytes.
func newExecutorPin(got []float32, kernels, policy string, reference []byte, parity mediatest.Parity, input ...[]byte) executorPin {
	digest := func(parts ...[]byte) string {
		hash := sha256.New()
		for _, part := range parts {
			hash.Write(part)
		}
		return hex.EncodeToString(hash.Sum(nil))
	}
	return executorPin{got: got, parity: parity, inputs: mediatest.NumericalInputs{
		Kernels: kernels, Policy: policy, Reference: digest(reference), Input: digest(input...),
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
	for _, invalid := range []map[string]int{nil, {"add_f32": 1, "missing": 1}, {"add_f32": 0}} {
		if key, err := launchedModuleKey(nil, invalid); err == nil {
			t.Fatalf("invalid launches %v earned key %q", invalid, key)
		}
	}
	census := map[string]int{"strata_block_scores": 1, "exp_f32": 2, "add_f32": 1}
	key := testcheck.Must(launchedModuleKey(nil, census))(t)
	f32 := sha256.Sum256(testcheck.Must(kernel.SelectPTX(nil, kernel.OpsF32PTX))(t))
	qsa := sha256.Sum256(testcheck.Must(kernel.SelectPTX(nil, kernel.StrataQsaPTX))(t))
	if want := fmt.Sprintf("%x %x", f32, qsa); key != want {
		t.Fatalf("launches %v pinned %q, want %q", census, key, want)
	}
	cuda := newFixtureExecutor(t)
	libraries := testcheck.Must(cublas.CardLibraries(cudaFixtureDevice))(t)
	c := q1PinnedCases[slices.IndexFunc(q1PinnedCases, func(c q1PinnedCase) bool { return c.name == "one-block-one-row" })]
	first, second := c.run(t, cuda), c.run(t, cuda)
	// This Q1 product launches only ops_f32. Loading the other modules must not bind their code to this output.
	var expected string
	testcheck.NoError(t, cuda.worker.Do(t.Context(), func(state *device.State) error {
		ptx, err := kernel.SelectPTX(state.Driver, kernel.OpsF32PTX)
		sum := sha256.Sum256(ptx)
		expected = hex.EncodeToString(sum[:])
		return err
	}))
	if first.inputs.Kernels != expected {
		t.Fatalf("one Q1 product pinned %q, want only the launched ops_f32 module %s", first.inputs.Kernels, expected)
	}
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
