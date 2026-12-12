package repoanalysis

import (
	"encoding/json"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// sha256Hexes are the SHA-256 digests text names in lowercase hex, each a run of exactly 64 hex digits.
func sha256Hexes(text []byte) []string {
	var found []string
	start := -1
	for at := 0; at <= len(text); at++ {
		if at < len(text) && (text[at] >= '0' && text[at] <= '9' || text[at] >= 'a' && text[at] <= 'f') {
			if start < 0 {
				start = at
			}
			continue
		}
		if start >= 0 && at-start == 64 {
			found = append(found, string(text[start:at]))
		}
		start = -1
	}
	return found
}

// exactPinsRecord is the record of every exact output pin (mediatest.ExactPinsPath), from the checkout's root.
const exactPinsRecord = "docs/verification/exact-pins.json"

// recordedPin is one pin of the record as mediatest.HoldExactPin writes it.
type recordedPin struct {
	Case        string `json:"case"`
	Environment string `json:"environment"`
	SHA256      string `json:"sha256"`
	Inputs      string `json:"inputs,omitempty"`
	Reference   string `json:"reference"`
	Gap         string `json:"gap"`
	RecordedBy  string `json:"recorded_by"`
}

// TestNoPinOrAcceptedOutputIsCopied holds each exact output pin and each accepted output to the one record that keeps
// it (exact-pins-by-environment/do): no Go source under cmd or internal, and no document under docs/verification but
// the pin record itself (docs/verification/exact-pins.json), names a pin's SHA-256, which a run alone writes where its
// parity holds (mediatest.HoldExactPin); and no Go source names an output a coverage document accepts for a case,
// which a frozen generation test reads there (mediatest.AcceptedOutput). Each had been kept in step by hand, landings
// refused with printed edits to carry one digest between image-video-coverage.json and its test.
func TestNoPinOrAcceptedOutputIsCopied(t *testing.T) {
	t.Parallel()
	if got := sha256Hexes([]byte(`"` + strings.Repeat("a", 64) + `" output:sha256:` + strings.Repeat("b", 64) + ".png " + strings.Repeat("c", 65))); !slices.Equal(got, []string{strings.Repeat("a", 64), strings.Repeat("b", 64)}) {
		t.Fatalf("the digests named are %q; want the two runs of 64 hex digits and not the run of 65", got)
	}
	const record = exactPinsRecord
	var pins struct{ Pins []recordedPin }
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(checkoutRoot, record)))(t), &pins))
	kept := map[string]string{}
	for _, pin := range pins.Pins {
		kept[pin.SHA256] = "the pin of " + pin.Case + " on " + pin.Environment + " (" + record + ")"
	}
	if len(kept) == 0 {
		t.Fatalf("%s holds no pin", record)
	}
	accepted := 0
	for _, coverage := range []string{"text-vision-coverage.json", "image-video-coverage.json", "specialized-coverage.json"} {
		var document struct {
			Cases []struct{ Case, Output string }
		}
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(checkoutRoot, "docs", "verification", coverage)))(t), &document))
		for _, binding := range document.Cases {
			for _, digest := range sha256Hexes([]byte(binding.Output)) {
				kept[digest], accepted = "the output docs/verification/"+coverage+" accepts for "+binding.Case, accepted+1
			}
		}
	}
	if accepted == 0 {
		t.Fatal("the coverage documents accept no output")
	}
	for _, file := range testcheck.Must(liveTree())(t).Files {
		for _, digest := range sha256Hexes(file.Data) {
			if keeper, found := kept[digest]; found {
				t.Errorf("%s names %s, %s: read it there", file.Path, digest, keeper)
			}
		}
	}
	testcheck.NoError(t, filepath.WalkDir(filepath.Join(checkoutRoot, "docs", "verification"), func(path string, entry fs.DirEntry, err error) error {
		if err != nil || entry.IsDir() || filepath.ToSlash(path) == filepath.ToSlash(filepath.Join(checkoutRoot, record)) {
			return err
		}
		for _, digest := range sha256Hexes(testcheck.Must(os.ReadFile(path))(t)) {
			if keeper, found := kept[digest]; found && strings.HasPrefix(keeper, "the pin of ") {
				t.Errorf("%s names %s, %s: a pin lives in its record alone", filepath.ToSlash(path), digest, keeper)
			}
		}
		return nil
	}))
}

// TestNoPinIsKeptByHand holds every pin of the record (docs/verification/exact-pins.json) to what only a run writes
// where its output's parity with its reference holds (runWritten, mediatest.HoldExactPin): the run's name, the reference
// and the gap measured. The record carried over the pins once kept in step by hand, marked recorded by hand at the
// commit that took them (exact-pins-by-environment/hand-pins), two of them where their own test's parity did not hold
// (MOSS's feed-down projection and Wan's cuDNN clip, 2026-12-05): a pin no run recorded holds an output to itself.
func TestNoPinIsKeptByHand(t *testing.T) {
	t.Parallel()
	var record struct{ Pins []recordedPin }
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(checkoutRoot, exactPinsRecord)))(t), &record))
	for _, pin := range record.Pins {
		if !runWritten(pin) {
			t.Errorf("%s: the pin of %s on %s was recorded %q, by no run of its test where its parity with its reference holds (mediatest.HoldExactPin): remove it, and the test's next run records its output where that parity holds",
				exactPinsRecord, pin.Case, pin.Environment, pin.RecordedBy)
		}
	}
}
