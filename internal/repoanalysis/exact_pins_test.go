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

// exactPinsRoot holds one record per package that checks pinned outputs.
const exactPinsRoot = "docs/verification/exact-pins"

// exactPinRecords reads the records and checks that every case belongs to its file.
func exactPinRecords(t *testing.T) map[string][]recordedPin {
	t.Helper()
	records := map[string][]recordedPin{}
	files := testcheck.Must(filepath.Glob(filepath.Join(checkoutRoot, exactPinsRoot, "*.json")))(t)
	if len(files) == 0 {
		t.Fatalf("no pin records in %s", exactPinsRoot)
	}
	for _, file := range files {
		pkg := strings.TrimSuffix(filepath.Base(file), ".json")
		var record struct{ Pins []recordedPin }
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(file))(t), &record))
		for _, pin := range record.Pins {
			if !strings.HasPrefix(pin.Case, pkg+"/") {
				t.Errorf("%s holds another package's pin %s", file, pin.Case)
			}
		}
		records[file] = record.Pins
	}
	return records
}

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
// the owning package's pin record, names a pin's SHA-256, which a run alone writes where its
// parity holds (mediatest.HoldExactPin); and no Go source names an output a coverage document accepts for a case,
// which a frozen generation test reads there (mediatest.AcceptedOutput). Each had been kept in step by hand, landings
// refused with printed edits to carry one digest between image-video-coverage.json and its test.
func TestNoPinOrAcceptedOutputIsCopied(t *testing.T) {
	t.Parallel()
	if got := sha256Hexes([]byte(`"` + strings.Repeat("a", 64) + `" output:sha256:` + strings.Repeat("b", 64) + ".png " + strings.Repeat("c", 65))); !slices.Equal(got, []string{strings.Repeat("a", 64), strings.Repeat("b", 64)}) {
		t.Fatalf("the digests named are %q; want the two runs of 64 hex digits and not the run of 65", got)
	}
	records, kept := exactPinRecords(t), map[string]string{}
	for file, pins := range records {
		for _, pin := range pins {
			kept[pin.SHA256] = "the pin of " + pin.Case + " on " + pin.Environment + " (" + file + ")"
		}
	}
	if len(kept) == 0 {
		t.Fatalf("%s holds no pin", exactPinsRoot)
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
		if _, record := records[path]; err != nil || entry.IsDir() || record {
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

// TestNoPinIsKeptByHand holds every pin of every package to what only a run writes
// where its output's parity with its reference holds (runWritten, mediatest.HoldExactPin): the run's name, the reference
// and the gap measured. The record carried over the pins once kept in step by hand, marked recorded by hand at the
// commit that took them (exact-pins-by-environment/hand-pins), two of them where their own test's parity did not hold
// (MOSS's feed-down projection and Wan's cuDNN clip, 2026-12-05): a pin no run recorded holds an output to itself.
func TestNoPinIsKeptByHand(t *testing.T) {
	t.Parallel()
	for file, pins := range exactPinRecords(t) {
		for _, pin := range pins {
			if !runWritten(pin) {
				t.Errorf("%s: pin %s on %s has incomplete parity or recording evidence from %q", file, pin.Case, pin.Environment, pin.RecordedBy)
			}
		}
	}
}
