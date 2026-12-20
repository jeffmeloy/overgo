package latentimage

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"overgo/internal/dataroot"
	"overgo/internal/devicelibraries"
)

// MOSSGoldenProvenance records how a keyed MOSS golden was produced from upstream PyTorch.
type MOSSGoldenProvenance struct {
	EnvironmentKey  string `json:"environment_key"`
	CuBLASLtVersion int    `json:"cublaslt_version"`
	CuBLASLtLibrary string `json:"cublaslt_library"`
	GPUArch         string `json:"gpu_arch"`
	SMCount         int    `json:"sm_count"`
	Device          string `json:"device"`
	TorchVersion    string `json:"torch_version"`
	LibraryBinding  string `json:"library_binding"`
	PipelineSHA256  string `json:"pipeline_sha256"`
	ScriptCommit    string `json:"script_commit"`
	Cases           map[string]struct {
		Path   string `json:"path"`
		SHA256 string `json:"sha256"`
	} `json:"cases"`
}

type mossEnvironmentEntry struct {
	Directory string
	Cases     map[string]string
}

// mossReferenceSource is the SHA-256 of upstream MOSS-Image's pipeline source at its pinned commit, the code every
// golden is recorded from (its provenance's pipeline_sha256).
const mossReferenceSource = "1dac1aca9feb1bfdfc727a401e4b67d61a505d3190706d1b7d2d784f88678b31"

// mossEnvironmentGoldens names, for each numeric environment (devicelibraries.NumericEnvironment.Key) an upstream PyTorch
// golden was recorded on, its directory under references/moss-image/ and the SHA-256 of each case's golden: these are
// the references MOSS's outputs are held to, recorded by record_moss_golden.py from upstream, not pins of overgo's
// output. A golden is the reference of the environment it was recorded on alone (resolveMOSSReference).
var mossEnvironmentGoldens = map[string]mossEnvironmentEntry{
	"cublaslt-120901-sm89-114sm": {
		Directory: "goldens-797fa8e678b4f",
		Cases: map[string]string{
			"full-english":           "88de812dba7af834b44863064343fd89337c8df6d41368fcafaa861c84cfc97d",
			"full-chinese-rectangle": "972464914a558ad9eeeb2c377faff7fbf069ad51f09ef0f8b7bfeb67ac35bb3f",
			"full-layout":            "37d02b7270d3f9cc77c0b3ac12e4b505a59b23b22aed392b64afe189ee11fb80",
		},
	},
	"cublaslt-130800-sm89-114sm": {
		Directory: "goldens-797fa8e678b4f-cublaslt-130800-sm89-114sm",
		Cases: map[string]string{
			"full-english":           "2e9eeb77ea6fe9181fd397760d5b8b302aca46bb3213bb8694895e16d1836ac8",
			"full-chinese-rectangle": "0bf11206489abf75c82ef4787180cf79d55c702799180ec16b9beaca8e9a92b4",
			"full-layout":            "de05494e42cb0db85ee8ac78472c67c91232617b1159d1e10cfe17ee236d1c44",
		},
	},
	"cublaslt-131000-sm89-114sm": {
		Directory: "goldens-797fa8e678b4f-cublaslt-131000-sm89-114sm",
		Cases: map[string]string{
			"full-english":           "35193a53db294b3883ebd94d3c39878fc1c22266b7268c5d3476724b59e4ee06",
			"full-chinese-rectangle": "06ab86b82048849f66d09830a6f4cd34504c3da23f1a03946af6b123b0c89a81",
			"full-layout":            "f385c36ec95eac084d6640dfaf8983e7a99ff24357908d24dea638b31ecbfde7",
		},
	},
}

func mossRecordCommand(referenceBase string, env devicelibraries.NumericEnvironment) string {
	parent := filepath.Dir(referenceBase)
	script := filepath.Join(parent, "record_moss_golden.py")
	out := filepath.Join(parent, "goldens-797fa8e678b4f-"+env.Key())
	return fmt.Sprintf("LD_PRELOAD=/opt/cuda/lib64/libcublasLt.so.13:/opt/cuda/lib64/libcublas.so.13 python %s --model <MOSS-Image-SFT-797fa8e678b4f> --base %s --out %s", script, referenceBase, out)
}

func resolveMOSSReference(referenceBase string, env devicelibraries.NumericEnvironment) (string, map[string]string, error) {
	key := env.Key()
	entry, ok := mossEnvironmentGoldens[key]
	if !ok {
		return "", nil, fmt.Errorf("MOSS has no golden registered for numeric environment %s (cuBLASLt %d, %s, %d SMs); record one from upstream PyTorch with: %s",
			key, env.CuBLASLtVersion, env.GPUArch, env.SMCount, mossRecordCommand(referenceBase, env))
	}
	dir := dataroot.ReadPath(filepath.Join(filepath.Dir(referenceBase), entry.Directory))
	if _, err := os.Stat(dir); err != nil {
		return "", nil, fmt.Errorf("MOSS golden directory for numeric environment %s is absent at %s (%w); record one from upstream PyTorch with: %s",
			key, dir, err, mossRecordCommand(referenceBase, env))
	}
	provPath := filepath.Join(dir, "provenance.json")
	var prov MOSSGoldenProvenance
	if err := readJSON(provPath, &prov); err != nil {
		return "", nil, fmt.Errorf("MOSS golden provenance for %s is absent or invalid at %s (%w); record one from upstream PyTorch with: %s",
			key, provPath, err, mossRecordCommand(referenceBase, env))
	}
	// A golden recorded on another environment, or from other upstream code, is stale here: it fails before any output is
	// compared with it.
	if prov.EnvironmentKey != key || prov.CuBLASLtVersion != env.CuBLASLtVersion || prov.GPUArch != env.GPUArch || prov.SMCount != env.SMCount ||
		prov.PipelineSHA256 != mossReferenceSource || prov.TorchVersion == "" || prov.LibraryBinding == "" || prov.ScriptCommit == "" {
		return "", nil, fmt.Errorf("MOSS golden provenance at %s was recorded on %s (cuBLASLt %d, %s, %d SMs) from pipeline %q, not on numeric environment %s from %s, or omits torch/library/script provenance; record one from upstream PyTorch with: %s",
			provPath, prov.EnvironmentKey, prov.CuBLASLtVersion, prov.GPUArch, prov.SMCount, prov.PipelineSHA256, key, mossReferenceSource, mossRecordCommand(referenceBase, env))
	}
	for name, digest := range entry.Cases {
		recorded, found := prov.Cases[name]
		if !found || recorded.SHA256 != digest {
			return "", nil, fmt.Errorf("MOSS golden provenance at %s case %q digest %q differs from pinned %q", provPath, name, recorded.SHA256, digest)
		}
	}
	if len(entry.Cases) == 0 {
		return "", nil, errors.New("MOSS environment entry has no pinned cases")
	}
	return dir, entry.Cases, nil
}
