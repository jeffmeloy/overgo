package devicelibraries

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestAProcessNamesTheLibrariesItsCardsRanOn holds a process's record to what its device work ran on: a process that
// loaded cuBLASLt but made no context on a card names none, so a host run keeps its environment; one that made a
// context names the driver and the CUDA version of the newest, and each card's numeric environment once, in key order;
// and a load begun in the background is waited for, so what the record names does not depend on whether it had ended.
func TestAProcessNamesTheLibrariesItsCardsRanOn(t *testing.T) {
	t.Parallel()
	var record process
	record.loadedBuild(&record.cuBLASLt, 130800)
	if libraries := record.loaded(); !libraries.IsZero() || !libraries.Valid() {
		t.Fatalf("a process that made no context names %+v", libraries)
	}
	ada := Card{Driver: "fixture driver 615.78.08", CUDA: 13040, Major: 8, Minor: 9, Processors: 114}
	hopper := Card{Driver: "fixture driver 615.78.08", CUDA: 13040, Major: 9, Minor: 0, Processors: 132}
	record.ranOn(hopper)
	record.ranOn(ada)
	record.ranOn(ada)
	done := func() func() {
		record.loading.Add(1)
		return record.loading.Done
	}()
	go func() {
		defer done()
		record.loadedBuild(&record.cuBLASLt, 130900)
	}()
	want := Libraries{Driver: ada.Driver, CUDA: ada.CUDA, Numeric: []NumericEnvironment{
		{CuBLASLtVersion: 130900, GPUArch: "sm_89", SMCount: 114}, {CuBLASLtVersion: 130900, GPUArch: "sm_90", SMCount: 132},
	}}
	if libraries := record.loaded(); !reflect.DeepEqual(libraries, want) || !libraries.Valid() {
		t.Errorf("a process that ran on two cards names %+v; want %+v", libraries, want)
	}
	for _, invalid := range []Libraries{
		{Driver: ada.Driver, CUDA: ada.CUDA},
		{Driver: ada.Driver, Numeric: want.Numeric},
		{Driver: ada.Driver, CUDA: ada.CUDA, Numeric: []NumericEnvironment{want.Numeric[1], want.Numeric[0]}},
		{Driver: "two\nlines", CUDA: ada.CUDA, Numeric: want.Numeric},
	} {
		if invalid.Valid() {
			t.Errorf("libraries %+v are accepted", invalid)
		}
	}
}

// TestALibraryUpgradeOwesWhatRanOnIt holds the two readings of the libraries to an upgrade of one
// (libraries-everywhere/credit-on-toolkit). Files, which a host process reads without loading the card, names each
// library once at each directory it is in, by its place, size and time, a directory linked under two names once, and
// a library in none nowhere; an upgrade of a library changes what it says. A process that made a context on a card
// and loaded cuDNN names the cuDNN build, so a result after a cuDNN upgrade is another environment's; one that loaded
// none names none and keeps the identity it had, and one that made no context names nothing whatever it loaded.
func TestALibraryUpgradeOwesWhatRanOnIt(t *testing.T) {
	t.Parallel()
	directory := t.TempDir()
	linked := filepath.Join(t.TempDir(), "linked")
	testcheck.NoError(t, os.Symlink(directory, linked))
	library := filepath.Join(directory, "libcublasLt.so.13")
	testcheck.NoError(t, os.WriteFile(library, []byte("cuBLASLt 13.0.8"), 0o644))
	names := []string{"libcublasLt.so.13", "libcudnn.so.9"}
	installed := Files(names, directory, linked)
	if lines := strings.Count(installed, "\n"); lines != 1 || !strings.Contains(installed, "libcublasLt.so.13") {
		t.Fatalf("one library in a directory linked under two names reads as %q", installed)
	}
	testcheck.NoError(t, os.WriteFile(library, []byte("cuBLASLt 13.1.0, rebuilt"), 0o644))
	if upgraded := Files(names, directory, linked); upgraded == installed {
		t.Errorf("a cuBLASLt upgrade reads as the build before it, %q", installed)
	}
	var record process
	record.ranOn(Card{Driver: "fixture driver 615.78.08", CUDA: 13040, Major: 8, Minor: 9, Processors: 114})
	record.loadedBuild(&record.cuBLASLt, 130800)
	unconvolved := record.loaded()
	record.loadedBuild(&record.cuDNN, 91300)
	convolved := record.loaded()
	record.loadedBuild(&record.cuDNN, 91400)
	upgraded := record.loaded()
	if unconvolved.CuDNN != 0 || convolved.CuDNN != 91300 || !convolved.Valid() {
		t.Errorf("a process that loaded no cuDNN names %d, one that loaded 91300 names %+v", unconvolved.CuDNN, convolved)
	}
	if reflect.DeepEqual(convolved, upgraded) {
		t.Errorf("a cuDNN upgrade names the libraries before it, %+v", convolved)
	}
	var host process
	host.loadedBuild(&host.cuDNN, 91300)
	if libraries := host.loaded(); !libraries.IsZero() {
		t.Errorf("a process that made no context names %+v", libraries)
	}
}
