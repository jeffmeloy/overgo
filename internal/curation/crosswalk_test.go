package curation

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io/fs"
	"maps"
	"os"
	"path"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testskip"
)

// crosswalkPinFile is the reference's qualification pin without its baseline review notes, copied from
// fixtures/qualification_pin.json at CrosswalkPinCommit.
const crosswalkPinFile = "testdata/combine_sharegpt_pin.json"

// referencePin is the part of the reference's qualification pin the crosswalk reads.
type referencePin struct {
	Commit string `json:"commit"`
	Spec   struct {
		Path   string `json:"path"`
		SHA256 string `json:"sha256"`
	} `json:"spec"`
	Inventory struct {
		Root   string            `json:"root"`
		Count  int               `json:"count"`
		Digest string            `json:"digest"`
		Files  map[string]string `json:"files"`
		Slices map[string]struct {
			Files  int    `json:"files"`
			Digest string `json:"digest"`
		} `json:"slices"`
	} `json:"inventory"`
	Parity struct {
		Configuration map[string]string `json:"configuration"`
		Fixtures      string            `json:"fixtures"`
	} `json:"parity"`
}

func loadReferencePin(t *testing.T) referencePin {
	t.Helper()
	var pin referencePin
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(crosswalkPinFile))(t), &pin))
	return pin
}

// pinMappingDigest is the pin's digest of a path-to-digest mapping: SHA-256 of Python's
// json.dumps(mapping, sort_keys=True, separators=(",", ":")), which for the plain ASCII paths and hex digests the pin
// holds is each pair quoted as is.
func pinMappingDigest(mapping map[string]string) (string, error) {
	var text strings.Builder
	text.WriteByte('{')
	for index, key := range slices.Sorted(maps.Keys(mapping)) {
		for _, value := range []string{key, mapping[key]} {
			if strings.ContainsFunc(value, func(r rune) bool { return r < ' ' || r > '~' || r == '"' || r == '\\' }) {
				return "", errors.New("pin entry " + strconv.Quote(value) + " needs JSON escaping the digest rule here does not apply")
			}
		}
		if index > 0 {
			text.WriteByte(',')
		}
		text.WriteString(`"` + key + `":"` + mapping[key] + `"`)
	}
	text.WriteByte('}')
	sum := sha256.Sum256([]byte(text.String()))
	return hex.EncodeToString(sum[:]), nil
}

// pinSlice is the fixture location a golden file belongs to, as the pin groups them: stages, m<n> for a file directly
// in m<n>, else m<n>/<part>.
func pinSlice(root, file string) string {
	parts := strings.Split(strings.TrimPrefix(file, root+"/"), "/")
	if parts[0] == "stages" || len(parts) == 2 {
		return parts[0]
	}
	return parts[0] + "/" + parts[1]
}

// stageEntryPattern names a per-stage golden entry: entries/NNN-<stage>.jsonl.gz.
var stageEntryPattern = regexp.MustCompile(`^fixtures/golden/stages/entries/[0-9]+-([a-z0-9-]+)\.jsonl\.gz$`)

// boundName is the qualified name of a symbol bound by value.
func boundName(value any) string {
	reflected := reflect.ValueOf(value)
	if reflected.Kind() != reflect.Func {
		return ""
	}
	return runtime.FuncForPC(reflected.Pointer()).Name()
}

// ownerProblems says what is wrong with one Go place of an entry.
func ownerProblems(owner GoOwner, role string) []string {
	var problems []string
	if !strings.HasPrefix(owner.Package, "internal/") && !strings.HasPrefix(owner.Package, "cmd/") {
		problems = append(problems, role+" names no module package: "+strconv.Quote(owner.Package))
	}
	if strings.TrimSpace(owner.Lacks) == "" {
		problems = append(problems, role+" does not say what it lacks or must do")
	}
	switch owner.State {
	case OwnerExists:
		if owner.Symbol == "" {
			problems = append(problems, role+" exists but names no symbol")
		}
		if owner.Bound == nil && (owner.Package == curationPackage || owner.Package == datasetPackage || owner.Package == artifactPackage) {
			problems = append(problems, role+" "+owner.Package+"."+owner.Symbol+" is importable but not bound by value")
		}
		if owner.Bound != nil {
			if got, want := boundName(owner.Bound), "overgo/"+owner.Package+"."+owner.Symbol; got != want {
				problems = append(problems, role+" binds "+strconv.Quote(got)+" under the name "+strconv.Quote(want))
			}
		}
	case OwnerToMake:
		if owner.Symbol != "" || owner.Bound != nil {
			problems = append(problems, role+" is to be made but names a symbol")
		}
	default:
		problems = append(problems, role+" has no state")
	}
	return problems
}

// TestEveryImportedStageHasAnOwnerAndComparisonFixture holds the crosswalk (Crosswalk) to the pinned reference
// (SQA-779): the testdata pin is intact (its inventory and slice digests recompute from its files, and it names the
// reviewed commit and SPEC digest the crosswalk records); every stage the pin's per-stage harness holds an entry for has
// an entry that names it; every entry has one Go owner and a comparison; every comparison names only fixtures the
// pin's inventory holds under the digest it gives, a numerical one a tolerance the reference declares, a reviewed
// difference its reason; every golden slice is compared somewhere; and the first text fixture is pinned.
func TestEveryImportedStageHasAnOwnerAndComparisonFixture(t *testing.T) {
	t.Parallel()
	pin := loadReferencePin(t)
	if pin.Commit != CrosswalkReviewedCommit || pin.Spec.Path != SpecificationFixture.Path || pin.Spec.SHA256 != CrosswalkSpecificationSHA {
		t.Fatalf("the pin names commit %s and %s %s; the crosswalk records %s and %s %s",
			pin.Commit, pin.Spec.Path, pin.Spec.SHA256, CrosswalkReviewedCommit, SpecificationFixture.Path, CrosswalkSpecificationSHA)
	}
	if pin.Inventory.Count != len(pin.Inventory.Files) {
		t.Errorf("the pin counts %d golden files and lists %d", pin.Inventory.Count, len(pin.Inventory.Files))
	}
	if digest := testcheck.Must(pinMappingDigest(pin.Inventory.Files))(t); digest != pin.Inventory.Digest {
		t.Errorf("the pin's inventory digests to %s, not its recorded %s", digest, pin.Inventory.Digest)
	}
	bySlice := map[string]map[string]string{}
	for file, digest := range pin.Inventory.Files {
		name := pinSlice(pin.Inventory.Root, file)
		if bySlice[name] == nil {
			bySlice[name] = map[string]string{}
		}
		bySlice[name][file] = digest
	}
	if !slices.Equal(slices.Sorted(maps.Keys(bySlice)), slices.Sorted(maps.Keys(pin.Inventory.Slices))) {
		t.Errorf("the pin's files fall in slices %v, it records %v", slices.Sorted(maps.Keys(bySlice)), slices.Sorted(maps.Keys(pin.Inventory.Slices)))
	}
	for name, recorded := range pin.Inventory.Slices {
		if digest := testcheck.Must(pinMappingDigest(bySlice[name]))(t); recorded.Files != len(bySlice[name]) || recorded.Digest != digest {
			t.Errorf("slice %s holds %d files digesting to %s; the pin records %d and %s", name, len(bySlice[name]), digest, recorded.Files, recorded.Digest)
		}
	}
	for file, digest := range pin.Parity.Configuration {
		if pin.Inventory.Files[file] != digest {
			t.Errorf("parity configuration %s is %s, the inventory holds %s", file, digest, pin.Inventory.Files[file])
		}
	}

	pinned := func(fixture FixtureRef) string {
		if fixture.Path == SpecificationFixture.Path {
			if fixture.SHA256 != pin.Spec.SHA256 {
				return fixture.Path + " is pinned as " + pin.Spec.SHA256 + ", not " + fixture.SHA256
			}
			return ""
		}
		held, found := pin.Inventory.Files[fixture.Path]
		switch {
		case !found:
			return fixture.Path + " is not in the pin's golden inventory"
		case held != fixture.SHA256:
			return fixture.Path + " is pinned as " + held + ", not " + fixture.SHA256
		}
		return ""
	}
	declared := DeclaredTolerances()
	for _, tolerance := range declared {
		value, err := strconv.ParseFloat(tolerance.Value, 64)
		if err != nil || value <= 0 || tolerance.File == "" || tolerance.Line <= 0 || tolerance.Text == "" || !sectionPattern.MatchString(tolerance.Section) {
			t.Errorf("declared tolerance %+v is incomplete", *tolerance)
		}
	}

	compared := map[string]bool{}
	entries := Crosswalk()
	byName := map[string]CrosswalkEntry{}
	for _, entry := range entries {
		label := "entry " + strconv.Quote(entry.Name)
		if _, duplicate := byName[entry.Name]; duplicate || entry.Name == "" {
			t.Errorf("%s is listed twice or unnamed", label)
		}
		byName[entry.Name] = entry
		if entry.Kind < CrosswalkMapStage || entry.Kind > CrosswalkEntryPoint || !sectionPattern.MatchString(entry.Section) || strings.TrimSpace(entry.Reference) == "" {
			t.Errorf("%s lacks its kind, SPEC section or reference entry point", label)
		}
		for _, problem := range ownerProblems(entry.Owner, "owner") {
			t.Errorf("%s: %s", label, problem)
		}
		for role, places := range map[string][]GoOwner{"reused": entry.Reuses, "duplicate": entry.Duplicates} {
			for _, place := range places {
				for _, problem := range ownerProblems(place, role+" "+place.Package+"."+place.Symbol) {
					t.Errorf("%s: %s", label, problem)
				}
				if place.State != OwnerExists {
					t.Errorf("%s: a %s place must exist", label, role)
				}
			}
		}
		if len(entry.Comparisons) == 0 {
			t.Errorf("%s has no comparison", label)
		}
		golden := false
		for _, comparison := range entry.Comparisons {
			if len(comparison.Fixtures) == 0 {
				t.Errorf("%s has a comparison naming no fixture", label)
			}
			for _, fixture := range comparison.Fixtures {
				if problem := pinned(fixture); problem != "" {
					t.Errorf("%s: %s", label, problem)
					continue
				}
				if fixture.Path != SpecificationFixture.Path {
					golden = true
					compared[pinSlice(pin.Inventory.Root, fixture.Path)] = true
				}
			}
			switch comparison.Kind {
			case CompareExact:
			case CompareNumerical:
				if !slices.Contains(declared, comparison.Tolerance) {
					t.Errorf("%s: a numerical comparison names no tolerance the reference declares", label)
				}
			case CompareReviewedDifference:
				if strings.TrimSpace(comparison.Reason) == "" {
					t.Errorf("%s: a reviewed difference gives no reason", label)
				}
			default:
				t.Errorf("%s has a comparison of no kind", label)
			}
			if comparison.Kind != CompareNumerical && comparison.Tolerance != nil || comparison.Kind != CompareReviewedDifference && comparison.Reason != "" {
				t.Errorf("%s: a comparison carries a tolerance or reason its kind does not take", label)
			}
		}
		if entry.Kind <= CrosswalkReduceStage && !golden && strings.TrimSpace(entry.Unpinned) == "" {
			t.Errorf("%s compares on no golden file and does not say what is unpinned", label)
		}
	}

	for file := range pin.Inventory.Files {
		match := stageEntryPattern.FindStringSubmatch(file)
		if match == nil {
			continue
		}
		entry, found := byName[match[1]]
		switch {
		case !found:
			t.Errorf("stage %q has a pinned golden entry (%s) and no crosswalk entry", match[1], file)
		case entry.Kind != CrosswalkMapStage && entry.Kind != CrosswalkReduceStage:
			t.Errorf("stage %q is a crosswalk entry of another kind", match[1])
		case !slices.ContainsFunc(entry.Comparisons, func(comparison Comparison) bool {
			return slices.ContainsFunc(comparison.Fixtures, func(fixture FixtureRef) bool { return fixture.Path == file })
		}):
			t.Errorf("stage %q is not compared on its pinned golden entry %s", match[1], file)
		}
	}

	first := CrosswalkFirstTextFixture()
	for _, fixture := range []FixtureRef{first.Source, first.Configuration, first.ExpectedRows, first.Exclusions} {
		if problem := pinned(fixture); problem != "" {
			t.Errorf("first text fixture: %s", problem)
		}
	}
	if _, configured := pin.Parity.Configuration[first.Configuration.Path]; !configured || first.Occurrences <= 0 || len(first.Excluded) == 0 {
		t.Error("the first text fixture lacks its parity configuration, rows or exclusions")
	}
	for name := range pin.Inventory.Slices {
		if !compared[name] {
			t.Errorf("golden slice %s is compared by no crosswalk entry", name)
		}
	}
}

// sectionPattern is a SPEC section citation.
var sectionPattern = regexp.MustCompile(`^§[1-9][0-9]*$`)

// referenceCheckout is the reference repository beside this checkout, where this machine keeps it.
var referenceCheckout = filepath.Join("..", "..", "..", CrosswalkReference)

// TestCrosswalkPinMatchesTheReference shows drift on a machine that holds the reference: the testdata pin equals the
// reference's fixtures/qualification_pin.json without its baseline, each declared tolerance is on the line it cites, the
// first text fixture's rows and exclusions are those its pinned ingest entry holds, and the crosswalk's stages are those
// of the modules the reference's stage registry imports.
func TestCrosswalkPinMatchesTheReference(t *testing.T) {
	t.Parallel()
	referencePinPath := filepath.Join(referenceCheckout, "fixtures", "qualification_pin.json")
	data, err := os.ReadFile(referencePinPath)
	if errors.Is(err, fs.ErrNotExist) {
		testskip.NotApplicable(t, "the reference repository is not beside this checkout")
	}
	testcheck.NoError(t, err)
	var reference, copied map[string]any
	testcheck.NoError(t, json.Unmarshal(data, &reference))
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(crosswalkPinFile))(t), &copied))
	delete(reference, "baseline")
	if !reflect.DeepEqual(reference, copied) {
		t.Fatalf("%s differs from %s without its baseline: the reference was pinned again; copy the new pin and review the crosswalk", crosswalkPinFile, referencePinPath)
	}

	for _, tolerance := range DeclaredTolerances() {
		lines := strings.Split(string(testcheck.Must(os.ReadFile(filepath.Join(referenceCheckout, filepath.FromSlash(tolerance.File))))(t)), "\n")
		if tolerance.Line > len(lines) || !strings.Contains(lines[tolerance.Line-1], tolerance.Text) {
			t.Errorf("%s:%d no longer reads %q", tolerance.File, tolerance.Line, tolerance.Text)
		}
	}

	first := CrosswalkFirstTextFixture()
	source := path.Base(first.Source.Path)
	entryBytes := testcheck.Must(os.ReadFile(filepath.Join(referenceCheckout, filepath.FromSlash(first.ExpectedRows.Path))))(t)
	if sum := sha256.Sum256(entryBytes); hex.EncodeToString(sum[:]) != first.ExpectedRows.SHA256 {
		t.Fatalf("%s is not the pinned file", first.ExpectedRows.Path)
	}
	rows := testcheck.Must(gzip.NewReader(bytes.NewReader(entryBytes)))(t)
	occurrences, excluded := 0, map[string]int{}
	decoder := json.NewDecoder(rows)
	for decoder.More() {
		var row struct {
			Table string `json:"table"`
			Row   struct {
				Source string `json:"source"`
				Reason string `json:"reason"`
			} `json:"row"`
		}
		testcheck.NoError(t, decoder.Decode(&row))
		if row.Row.Source != source {
			continue
		}
		switch row.Table {
		case "occurrence":
			occurrences++
		case "quarantine":
			excluded[row.Row.Reason]++
		}
	}
	if occurrences != first.Occurrences || !maps.Equal(excluded, first.Excluded) {
		t.Errorf("%s holds %d occurrences and exclusions %v of %s; the crosswalk records %d and %v", first.ExpectedRows.Path, occurrences, excluded, source, first.Occurrences, first.Excluded)
	}

	registry := testcheck.Must(os.ReadFile(filepath.Join(referenceCheckout, "combine_sharegpt", "stages.py")))(t)
	imported := map[string]bool{}
	for _, match := range registryImport.FindAllStringSubmatch(string(registry), -1) {
		imported["combine_sharegpt."+match[1]+"."+match[2]] = true
	}
	mapped := map[string]bool{}
	for _, entry := range Crosswalk() {
		if entry.Kind == CrosswalkMapStage || entry.Kind == CrosswalkReduceStage {
			mapped[entry.Reference[:strings.LastIndex(entry.Reference, ".")]] = true
		}
	}
	if !maps.Equal(imported, mapped) {
		t.Errorf("the reference's stage registry imports %v; the crosswalk's stages are in %v", slices.Sorted(maps.Keys(imported)), slices.Sorted(maps.Keys(mapped)))
	}
}

// registryImport is one stage module combine_sharegpt/stages.py imports to register it.
var registryImport = regexp.MustCompile(`(?m)^from \.(\w+) import (\w+) as _\w+`)
