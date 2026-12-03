package latentimage

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/cuda/cublas"
	"overgo/internal/cuda/driver"
)

// MOSSNumericEnv identifies the numeric environment NVIDIA guarantees bit-identical
// cuBLASLt results within: the loaded cuBLASLt build (cublasLtGetVersion), the GPU
// compute architecture, and the SM count.
type MOSSNumericEnv struct {
	CuBLASLtVersion int    `json:"cublaslt_version"`
	GPUArch         string `json:"gpu_arch"`
	SMCount         int    `json:"sm_count"`
}

// Key returns the canonical directory/registry key for this numeric environment.
func (e MOSSNumericEnv) Key() string {
	return fmt.Sprintf("cublaslt-%d-%s-%dsm", e.CuBLASLtVersion, strings.ReplaceAll(e.GPUArch, "_", ""), e.SMCount)
}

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

var mossOct18WindowsCases = map[string]string{
	"full-english":           "88de812dba7af834b44863064343fd89337c8df6d41368fcafaa861c84cfc97d",
	"full-chinese-rectangle": "972464914a558ad9eeeb2c377faff7fbf069ad51f09ef0f8b7bfeb67ac35bb3f",
	"full-layout":            "37d02b7270d3f9cc77c0b3ac12e4b505a59b23b22aed392b64afe189ee11fb80",
}

// mossEnvironmentGoldens pins each supported numeric environment to its upstream
// PyTorch golden directory under references/moss-image/ and its case SHA-256 digests.
var mossEnvironmentGoldens = map[string]mossEnvironmentEntry{
	"cublaslt-120604-sm89-114sm": {
		Directory: "goldens-797fa8e678b4f",
		Cases:     mossOct18WindowsCases,
	},
	"cublaslt-120901-sm89-114sm": {
		Directory: "goldens-797fa8e678b4f",
		Cases:     mossOct18WindowsCases,
	},
	"cublaslt-130800-sm89-114sm": {
		Directory: "goldens-797fa8e678b4f-cublaslt-130800-sm89-114sm",
		Cases: map[string]string{
			"full-english":           "2e9eeb77ea6fe9181fd397760d5b8b302aca46bb3213bb8694895e16d1836ac8",
			"full-chinese-rectangle": "0bf11206489abf75c82ef4787180cf79d55c702799180ec16b9beaca8e9a92b4",
			"full-layout":            "de05494e42cb0db85ee8ac78472c67c91232617b1159d1e10cfe17ee236d1c44",
		},
	},
}

// DetectMOSSNumericEnv queries the loaded cuBLASLt library version (via cublasLtGetVersion)
// and the active GPU architecture and SM count at runtime.
func DetectMOSSNumericEnv(deviceIndex int) (MOSSNumericEnv, error) {
	drv, err := driver.Open()
	if err != nil {
		return MOSSNumericEnv{}, fmt.Errorf("detect MOSS numeric env: open CUDA driver: %w", err)
	}
	if err := drv.Init(); err != nil {
		return MOSSNumericEnv{}, fmt.Errorf("detect MOSS numeric env: init CUDA driver: %w", err)
	}
	info, err := drv.DeviceInfo(deviceIndex)
	if err != nil {
		return MOSSNumericEnv{}, fmt.Errorf("detect MOSS numeric env: device %d info: %w", deviceIndex, err)
	}
	blas, err := cublas.Open()
	if err != nil {
		return MOSSNumericEnv{}, fmt.Errorf("detect MOSS numeric env: open cuBLAS: %w", err)
	}
	version := blas.LtVersion()
	if err := blas.Close(); err != nil {
		return MOSSNumericEnv{}, fmt.Errorf("detect MOSS numeric env: close cuBLAS: %w", err)
	}
	if version <= 0 {
		return MOSSNumericEnv{}, fmt.Errorf("detect MOSS numeric env: cublasLtGetVersion returned %d", version)
	}
	return MOSSNumericEnv{
		CuBLASLtVersion: version,
		GPUArch:         fmt.Sprintf("sm_%d%d", info.ComputeCapabilityMajor, info.ComputeCapabilityMinor),
		SMCount:         info.MultiprocessorCount,
	}, nil
}

func mossRecordCommand(referenceBase string, env MOSSNumericEnv) string {
	parent := filepath.Dir(referenceBase)
	script := filepath.Join(parent, "record_moss_golden.py")
	out := filepath.Join(parent, "goldens-797fa8e678b4f-"+env.Key())
	return fmt.Sprintf("LD_PRELOAD=/opt/cuda/lib64/libcublasLt.so.13:/opt/cuda/lib64/libcublas.so.13 python %s --model <MOSS-Image-SFT-797fa8e678b4f> --base %s --out %s", script, referenceBase, out)
}

func resolveMOSSReference(referenceBase string, env MOSSNumericEnv) (string, map[string]string, error) {
	key := env.Key()
	entry, ok := mossEnvironmentGoldens[key]
	if !ok {
		return "", nil, fmt.Errorf("MOSS has no golden registered for numeric environment %s (cuBLASLt %d, %s, %d SMs); record one from upstream PyTorch with: %s",
			key, env.CuBLASLtVersion, env.GPUArch, env.SMCount, mossRecordCommand(referenceBase, env))
	}
	dir := filepath.Join(filepath.Dir(referenceBase), entry.Directory)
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
	if prov.GPUArch != env.GPUArch || prov.SMCount != env.SMCount || prov.TorchVersion == "" || prov.LibraryBinding == "" || prov.ScriptCommit == "" {
		return "", nil, fmt.Errorf("MOSS golden provenance at %s does not match numeric environment %s or omits torch/library/script provenance", provPath, key)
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
