package devicelibraries

import (
	"reflect"
	"testing"
)

// TestAProcessNamesTheLibrariesItsCardsRanOn holds a process's record to what its device work ran on: a process that
// loaded cuBLASLt but made no context on a card names none, so a host run keeps its environment; one that made a
// context names the driver and the CUDA version of the newest, and each card's numeric environment once, in key order;
// and a load begun in the background is waited for, so what the record names does not depend on whether it had ended.
func TestAProcessNamesTheLibrariesItsCardsRanOn(t *testing.T) {
	t.Parallel()
	var record process
	record.loadedCuBLASLt(130800)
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
		record.loadedCuBLASLt(130900)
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
