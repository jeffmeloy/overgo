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

// TestEveryCUDACampaignNamesItsLibraries holds an environment named before its work loads to the libraries the work
// runs on once it has (evaluators-name-libraries). A campaign named from a reading of its card names the card's
// cuBLASLt build and no cuDNN; once its work has loaded cuDNN, as an autoencoder's first clip does, the environment the
// work ran in names that build too (Ran), where it had kept its first reading, so a reconstruction's answers outlived a
// cuDNN upgrade. A process record that names the card with cuDNN and no cuBLASLt, as one does whose work loaded cuDNN
// and not cuBLAS, and the reading of the card name together the card under its cuBLASLt build with cuDNN, whichever is
// named first, and the result is another environment than the card's reading alone and than the one after a cuDNN
// upgrade. It runs alone: the process's record is the package's.
func TestEveryCUDACampaignNamesItsLibraries(t *testing.T) {
	t.Cleanup(func() { devicelibraries.LoadedCuDNN(0) })
	card := devicelibraries.Card{Driver: "NVRM version: fixture kernel module 615.78.08", CUDA: 13040, Major: 8, Minor: 9, Processors: 114}
	read := card.Libraries(130800)
	const cuDNN = 91300
	convolved, contextOnly := card.Libraries(130800), card.Libraries(0)
	convolved.CuDNN, contextOnly.CuDNN = cuDNN, cuDNN
	unnamed := testcheck.Must(NewEnvironment(Environment{Host: "fixture", OS: "linux", Arch: "amd64", Device: "cuda:0", Backend: "cuda", Driver: "process"}))(t)
	named := testcheck.Must(unnamed.On(read))(t)
	if !reflect.DeepEqual(named.Libraries, read) {
		t.Fatalf("an environment named from a reading of its card names %+v; want %+v", named.Libraries, read)
	}
	devicelibraries.RanOn(card)
	devicelibraries.LoadedCuBLASLt(130800)
	devicelibraries.LoadedCuDNN(cuDNN)
	ran := testcheck.Must(named.Ran())(t)
	if !reflect.DeepEqual(ran.Libraries, convolved) {
		t.Errorf("an environment named from its card's reading names %+v once its work loaded cuDNN; want %+v", ran.Libraries, convolved)
	}
	for order, environment := range map[string]func() (Environment, error){
		"the card's reading, then the process's record": func() (Environment, error) { return testcheck.Must(unnamed.On(read))(t).On(contextOnly) },
		"the process's record, then the card's reading": func() (Environment, error) { return testcheck.Must(unnamed.On(contextOnly))(t).On(read) },
	} {
		got := testcheck.Must(environment())(t)
		if !reflect.DeepEqual(got.Libraries, convolved) || got.ID != ran.ID {
			t.Errorf("%s name %+v under %s; want %+v under %s", order, got.Libraries, got.ID, convolved, ran.ID)
		}
		if !got.Libraries.Valid() {
			t.Errorf("%s name libraries no record holds: %+v", order, got.Libraries)
		}
	}
	upgraded := card.Libraries(130800)
	upgraded.CuDNN = 91400
	after := testcheck.Must(named.On(upgraded))(t)
	for name, other := range map[string]Environment{"the card's reading alone": named, "the environment after a cuDNN upgrade": after, "no libraries": unnamed} {
		if other.ID == ran.ID {
			t.Errorf("the environment whose work loaded cuDNN is %s, the identity of %s", ran.ID, name)
		}
	}
}
