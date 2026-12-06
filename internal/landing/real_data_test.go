package landing

import (
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestARealDataTestOfAnUneditedPackageRunsAfterTheCommit verifies that the tests the data root says resolved it are
// recorded by package, each once and only for the module; that the native test stage then runs a recorded package the
// change does not edit alone with those tests skipped, leaves out one recorded as reading it outside any test, runs an
// edited one whole with the rest, and puts the first two off to the re-test, which runs them on the host test by test;
// and that with nothing recorded the stage is one run of ./... as before.
func TestARealDataTestOfAnUneditedPackageRunsAfterTheCommit(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	noted := filepath.Join(t.TempDir(), "readers.txt")
	lines := "overgo/internal/audio\tTestASRAcceptance\novergo/internal/audio\tTestASRAcceptance\novergo/internal/serve\t\nother/module\tTestElsewhere\n"
	testcheck.NoError(t, os.WriteFile(noted, []byte(lines), 0o600))
	testcheck.NoError(t, keepRealDataReaders(root, noted, "overgo"))
	record := testcheck.Must(realDataReaders(root))(t)
	want := map[string][]string{"./internal/audio": {"TestASRAcceptance"}, "./internal/serve": {""}}
	if !maps.EqualFunc(record, want, slices.Equal) {
		t.Fatalf("the record holds %v, want %v", record, want)
	}

	record["./internal/edited"] = []string{"TestEditedReads"}
	packages := []string{"./internal/audio", "./internal/plain", "./internal/serve", "./internal/edited"}
	runs, putOff := realDataRuns(packages, record, map[string]bool{"./internal/edited": true})
	wantRuns := [][]string{{"./internal/plain", "./internal/edited"}, {"-skip", "^(TestASRAcceptance)$", "./internal/audio"}}
	if !slices.EqualFunc(runs, wantRuns, slices.Equal) || !slices.Equal(putOff, []string{"./internal/audio", "./internal/serve"}) {
		t.Fatalf("the stage runs %q and puts off %q, want %q and the audio and serve packages", runs, putOff, wantRuns)
	}
	if runs, putOff := realDataRuns(packages, map[string][]string{}, nil); !slices.EqualFunc(runs, [][]string{{"./..."}}, slices.Equal) || putOff != nil {
		t.Fatalf("with nothing recorded the stage runs %q and puts off %q, want one run of ./...", runs, putOff)
	}

	cycles := testcheck.Must(DeferredCycleLanes(DeferredLanes{RealDataLane: putOff}, filepath.Join(t.TempDir(), "unused")))(t)
	if len(cycles) != 1 || cycles[0].Name != RealDataLane || len(cycles[0].Each) != 2 || len(cycles[0].Environment) != 0 || slices.Contains(cycles[0].Each[0], "-json") {
		t.Fatalf("the re-test is given %+v, want the two packages on the host, test by test", cycles)
	}
}
