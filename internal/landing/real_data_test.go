package landing

import (
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestARealDataTestOfAnUneditedPackageRunsAfterTheCommit verifies that the record keeps only top-level tests that
// read data in the gate's own data root, by package, each once and only for the module (not a temporary root's, the
// scratch roots tests make there, a helper's, or a line naming no path); that the native test stage then runs a recorded package the
// change reaches but does not edit alone with those tests skipped, putting them off to the re-test, which runs them on
// the host test by test, while a recorded package the change does not reach, and an edited one, run with the rest; and
// that with nothing reached the stage is one run of ./... as before.
func TestARealDataTestOfAnUneditedPackageRunsAfterTheCommit(t *testing.T) {
	t.Parallel()
	root, dataRoot := t.TempDir(), t.TempDir()
	noted := filepath.Join(t.TempDir(), "readers.txt")
	model := filepath.Join(dataRoot, "models", "asr", "model.safetensors")
	lines := "overgo/internal/audio\tTestASRAcceptance\t" + model + "\n" +
		"overgo/internal/audio\tTestASRAcceptance\t" + filepath.Join(dataRoot, "overgodb-store") + "\n" +
		"overgo/internal/audio\tTestOnATemporaryRoot\t" + filepath.Join(t.TempDir(), "models", "asr") + "\n" +
		"overgo/internal/audio\tTestInItsOwnScratchRoot\t" + filepath.Join(dataRoot, "scratch", "pid-1-overgodbtest-x", "overgodb-store") + "\n" +
		"overgo/internal/serve\tTestServesARealModel\t" + model + "\n" +
		"overgo/internal/serve\ttestAHelper\t" + model + "\n" +
		"overgo/internal/serve\t\n" +
		"other/module\tTestElsewhere\t" + model + "\n"
	testcheck.NoError(t, os.WriteFile(noted, []byte(lines), 0o600))
	tests, packages, err := keepRealDataReaders(root, noted, "overgo", dataRoot)
	testcheck.NoError(t, err)
	record := testcheck.Must(realDataReaders(root))(t)
	want := map[string][]string{"./internal/audio": {"TestASRAcceptance"}, "./internal/serve": {"TestServesARealModel"}}
	if !maps.EqualFunc(record, want, slices.Equal) || tests != 2 || packages != 2 {
		t.Fatalf("the record holds %v (%d tests in %d packages), want %v", record, tests, packages, want)
	}

	record["./internal/edited"] = []string{"TestEditedReads"}
	record["./internal/audio"] = append(record["./internal/audio"], "testAHelper")
	all := []string{"./internal/audio", "./internal/plain", "./internal/serve", "./internal/edited"}
	reached := map[string]bool{"./internal/audio": true, "./internal/edited": true}
	runs, putOff := realDataRuns(all, record, map[string]bool{"./internal/edited": true}, reached)
	wantRuns := [][]string{{"./internal/plain", "./internal/serve", "./internal/edited"}, {"-skip", "^(TestASRAcceptance)$", "./internal/audio"}}
	if !slices.EqualFunc(runs, wantRuns, slices.Equal) || !slices.Equal(putOff, []string{"./internal/audio"}) {
		t.Fatalf("the stage runs %q and puts off %q, want %q and the audio package alone", runs, putOff, wantRuns)
	}
	if runs, putOff := realDataRuns(all, record, nil, nil); !slices.EqualFunc(runs, [][]string{{"./..."}}, slices.Equal) || putOff != nil {
		t.Fatalf("with nothing reached the stage runs %q and puts off %q, want one run of ./...", runs, putOff)
	}

	cycles := testcheck.Must(DeferredCycleLanes(DeferredLanes{RealDataLane: putOff}, filepath.Join(t.TempDir(), "unused")))(t)
	if len(cycles) != 1 || cycles[0].Name != RealDataLane || len(cycles[0].Each) != 1 || len(cycles[0].Environment) != 0 || slices.Contains(cycles[0].Each[0], "-json") {
		t.Fatalf("the re-test is given %+v, want the audio package on the host, test by test", cycles)
	}
}
