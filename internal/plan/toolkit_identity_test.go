package plan

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestALibraryUpgradeOwesWhatRanOnIt holds the machine a test pass and a cell's measurement hold on to the CUDA toolkit
// and cuDNN a process there may load, as well as the driver and the cards (libraries-everywhere/credit-on-toolkit). A
// cuBLAS or a cuDNN upgrade where the CUDA libraries load from (here a toolkit under CUDA_PATH) names another machine,
// so every pass and every cell's credit taken before it is owed again; the machine read twice with nothing changed is
// the same machine. It had named the driver and the cards only, and every pass and credit outlived a toolkit upgrade.
func TestALibraryUpgradeOwesWhatRanOnIt(t *testing.T) {
	// Serial: it sets CUDA_PATH, where the machine's toolkit is read.
	toolkit := t.TempDir()
	libraries := filepath.Join(toolkit, "lib64")
	testcheck.NoError(t, os.Mkdir(libraries, 0o755))
	t.Setenv("CUDA_PATH", toolkit)
	install := func(name, build string) {
		testcheck.NoError(t, os.WriteFile(filepath.Join(libraries, name), []byte(build), 0o644))
	}
	install("libcublasLt.so.13", "cuBLASLt 13.0.8")
	install("libcudnn.so.9", "cuDNN 9.13.0")
	machine := MachineIdentity()
	if again := MachineIdentity(); again != machine {
		t.Fatalf("the machine read twice with nothing changed is %q, then %q", machine, again)
	}
	for _, upgrade := range []struct{ name, library, build string }{
		{"a cuBLAS upgrade", "libcublasLt.so.13", "cuBLASLt 13.1.0, rebuilt"},
		{"a cuDNN upgrade", "libcudnn.so.9", "cuDNN 9.14.0, rebuilt"},
	} {
		install(upgrade.library, upgrade.build)
		upgraded := MachineIdentity()
		if upgraded == machine {
			t.Errorf("after %s the machine is named as before, %q: every pass and every cell's credit taken before it holds", upgrade.name, machine)
		}
		machine = upgraded
	}
}
