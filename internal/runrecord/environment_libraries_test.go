package runrecord

import (
	"encoding/json"
	"reflect"
	"testing"

	"overgo/internal/devicelibraries"
	"overgo/internal/testcheck"
)

// TestAServingEnvironmentNamesItsLibraries holds the environment a serving attempt is recorded under to the device
// libraries its process ran on (environment-names-libraries). Once the process has made a context on a card, as
// internal/cuda/driver records where it makes one, and loaded a cuBLASLt build, as internal/cuda/cublas records where it
// opens one, the environment names the driver's report of itself, the CUDA version its library serves and the card's
// numeric environment, the key the exact pins are kept by. It is not the environment of the same process naming none,
// which every Linux serving cell was judged under; and a reading after the cuBLASLt build or the driver changes is
// another environment's, so the scorecard, which joins and compares the readings of one environment only, never judges
// a library's effect as the code's.
func TestAServingEnvironmentNamesItsLibraries(t *testing.T) {
	card := devicelibraries.Card{Driver: "NVRM version: fixture kernel module 615.78.08", CUDA: 13040, Major: 8, Minor: 9, Processors: 114}
	devicelibraries.RanOn(card)
	devicelibraries.LoadedCuBLASLt(130800)
	served := testcheck.Must(CurrentEnvironment("process", "go"))(t)
	var named struct {
		Libraries devicelibraries.Libraries `json:"libraries"`
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(served.Content())(t).Data, &named))
	want := devicelibraries.Libraries{Driver: card.Driver, CUDA: card.CUDA, Numeric: []devicelibraries.NumericEnvironment{
		{CuBLASLtVersion: 130800, GPUArch: "sm_89", SMCount: 114},
	}}
	if !reflect.DeepEqual(named.Libraries, want) {
		t.Fatalf("the environment of a process that ran on a card names libraries %+v; want %+v", named.Libraries, want)
	}
	if key := named.Libraries.Numeric[0].Key(); key != "cublaslt-130800-sm89-114sm" {
		t.Errorf("the card's numeric environment is %s, not the exact pins' key cublaslt-130800-sm89-114sm", key)
	}
	unnamed := testcheck.Must(NewEnvironment(Environment{Host: served.Host, OS: served.OS, Arch: served.Arch, Device: served.Device,
		Backend: served.Backend, Driver: served.Driver, Runtime: served.Runtime, DeviceBudgetBytes: served.DeviceBudgetBytes}))(t)
	if served.ID == unnamed.ID {
		t.Errorf("the environment that names its libraries is %s, the identity of one that names none", served.ID)
	}
	parsed := testcheck.Must(ParseEnvironment(testcheck.Must(served.Content())(t).Data))(t)
	if parsed.ID != served.ID {
		t.Errorf("the environment reads back as %s; it was %s", parsed.ID, served.ID)
	}
	devicelibraries.LoadedCuBLASLt(130900)
	upgradedLibrary := testcheck.Must(CurrentEnvironment("process", "go"))(t)
	devicelibraries.LoadedCuBLASLt(130800)
	card.Driver = "NVRM version: fixture kernel module 615.90.01"
	devicelibraries.RanOn(card)
	upgradedDriver := testcheck.Must(CurrentEnvironment("process", "go"))(t)
	for name, after := range map[string]Environment{"a cuBLASLt upgrade": upgradedLibrary, "a driver upgrade": upgradedDriver} {
		if after.ID == served.ID {
			t.Errorf("a reading after %s is under %s, the environment of the readings before it", name, after.ID)
		}
	}
}
