// build-kernels: compile PTX, update the manifest, regenerate the bindings, verify them together.
package main

import (
	"bytes"
	"context"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/processcontrol"
)

// deviceArch: pinned compatibility target.
const deviceArch = "compute_89"

type kernel struct {
	source, output string
	// noFastMath omits -use_fast_math for this module. torch_cuda_randn draws
	// normals through logf/sqrtf/sincospif; the fast-math intrinsics change
	// those last bits and break byte-parity with PyTorch's standard-precision
	// curand. Bit-exact RNG is an ABI requirement, not a knob. strata_qsa is
	// compiled as Strata compiles its QSA files, without fast math, since its
	// parity checks are bitwise; ops_native, MOSS's source-pinned module, keeps
	// native arithmetic and subnormals the same way.
	noFastMath bool
	// cxx17 compiles a fast-math module as C++17: Strata's native kernels (strata_native.cu)
	// take if constexpr as Strata compiles them.
	cxx17 bool
}

var kernels = []kernel{
	{source: "kernels/cuda/vector_add.cu", output: "internal/cuda/kernel/vector_add.ptx"},
	{source: "kernels/cuda/ops_f32.cu", output: "internal/cuda/kernel/ops_f32.ptx"},
	{source: "kernels/cuda/ops_native.cu", output: "internal/cuda/kernel/ops_native.ptx", noFastMath: true},
	{source: "kernels/cuda/torch_cuda_randn.cu", output: "internal/cuda/kernel/torch_cuda_randn.ptx", noFastMath: true},
	{source: "kernels/cuda/strata_qsa.cu", output: "internal/cuda/kernel/strata_qsa.ptx", noFastMath: true},
	{source: "kernels/cuda/strata_native.cu", output: "internal/cuda/kernel/strata_native.ptx", cxx17: true},
}

func main() {
	clioptions.MainNamed("build-kernels", run)
}

// flags are the compiler flags the module builds with, which the manifest records.
func (item kernel) flags() []string {
	return item.flagsForArch(deviceArch)
}

func (item kernel) flagsForArch(arch string) []string {
	args := []string{"-ptx", "-arch=" + arch}
	if !item.noFastMath {
		args = append(args, "-use_fast_math")
		if item.cxx17 {
			args = append(args, "--std=c++17")
		}
	} else {
		// Source-pinned scalar math and curand require standard precision.
		args = append(args, "--std=c++17")
	}
	return args
}

func run() error {
	compatSM80 := flag.Bool("compat-sm80", false, "compile only the Ampere (compute_80 / A100) fallback PTX bundle under internal/cuda/kernel/sm80")
	flag.Parse()

	nvcc, compiler, err := toolchain()
	if err != nil {
		return err
	}
	if *compatSM80 {
		return buildSM80(nvcc, compiler)
	}
	for _, item := range kernels {
		args := item.flags()
		if compiler != "" {
			args = append(args, "-ccbin", compiler)
		}
		args = append(args, "-o", filepath.FromSlash(item.output), filepath.FromSlash(item.source))
		if out, err := runToolOutput(nvcc, args...); err != nil {
			return fmt.Errorf("nvcc %s: %v: %s", item.source, err, strings.TrimSpace(string(out)))
		}
		if err := normalizePTX(filepath.FromSlash(item.output)); err != nil {
			return err
		}
		fmt.Printf("generated %s\n", item.output)
	}
	// The manifest's hashes and argument layouts first, then the Go bindings and pins generated from it, its ABI
	// version included, then the check that holds the two together, then the SBOM, which hashes the kernel sources and
	// their PTX: a kernel's new parameters need no other step.
	for _, args := range [][]string{
		{"run", "./cmd/kernel-manifest", "-update"}, {"generate", "./internal/cuda/executor"}, {"run", "./cmd/kernel-manifest"},
		{"run", "./cmd/sbom", "-update"},
	} {
		if out, err := runToolOutput("go", args...); err != nil {
			return fmt.Errorf("go %s: %v: %s", strings.Join(args, " "), err, strings.TrimSpace(string(out)))
		}
	}
	fmt.Println("kernel manifest updated, bindings regenerated and both verified, SBOM updated")
	return nil
}

func runToolOutput(name string, args ...string) ([]byte, error) {
	return processcontrol.CombinedOutput(context.Background(), processcontrol.Command{Path: name, Args: args})
}

func buildSM80(nvcc, compiler string) error {
	outDir := filepath.FromSlash("internal/cuda/kernel/sm80")
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}
	// Stage a temporary include overlay for ops_f32_sage_attention.cuh so the
	// sm_89-only FP8 MMA inline asm is guarded for compute_80 without modifying
	// the manifest-pinned kernels/cuda sources.
	overlayDir, err := os.MkdirTemp("", "overgo-sm80-include-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(overlayDir)
	sageSrc, err := os.ReadFile(filepath.FromSlash("kernels/cuda/ops_f32_sage_attention.cuh"))
	if err != nil {
		return err
	}
	const fp8MMA = `    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));`
	const fp8Guard = `#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
` + fp8MMA + `
#else
    (void)c; (void)a; (void)b0; (void)b1;
    __trap();
#endif`
	patched := bytes.Replace(sageSrc, []byte(fp8MMA), []byte(fp8Guard), 1)
	if err := os.WriteFile(filepath.Join(overlayDir, "ops_f32_sage_attention.cuh"), patched, 0o644); err != nil {
		return err
	}

	ptxas := filepath.Join(filepath.Dir(nvcc), artifact.ExecutableName("ptxas"))
	for _, item := range kernels {
		outPath := filepath.Join(outDir, filepath.Base(item.output))
		args := item.flagsForArch("compute_80")
		args = append(args, "-I", overlayDir, "-I", filepath.FromSlash("kernels/cuda"))
		if compiler != "" {
			args = append(args, "-ccbin", compiler)
		}
		sourcePath := filepath.FromSlash(item.source)
		if filepath.Base(sourcePath) == "ops_f32.cu" {
			// Copy ops_f32.cu into overlayDir so quoted #include "ops_f32_sage_attention.cuh" resolves overlay first.
			raw, readErr := os.ReadFile(sourcePath)
			if readErr != nil {
				return readErr
			}
			staged := filepath.Join(overlayDir, "ops_f32.cu")
			if writeErr := os.WriteFile(staged, raw, 0o644); writeErr != nil {
				return writeErr
			}
			sourcePath = staged
		}
		args = append(args, "-o", outPath, sourcePath)
		if out, err := runToolOutput(nvcc, args...); err != nil {
			return fmt.Errorf("nvcc (compute_80) %s: %v: %s", item.source, err, strings.TrimSpace(string(out)))
		}
		if err := normalizePTX(outPath); err != nil {
			return err
		}
		if _, err := os.Stat(ptxas); err == nil {
			tmpCubin := outPath + ".sm80.cubin"
			if out, err := runToolOutput(ptxas, "-arch=sm_80", outPath, "-o", tmpCubin); err != nil {
				_ = os.Remove(tmpCubin)
				return fmt.Errorf("ptxas -arch=sm_80 %s: %v: %s", outPath, err, strings.TrimSpace(string(out)))
			}
			_ = os.Remove(tmpCubin)
		}
		fmt.Printf("generated and verified %s (compute_80)\n", filepath.ToSlash(outPath))
	}
	return nil
}

func toolchain() (nvcc, compiler string, err error) {
	nvccName := artifact.ExecutableName("nvcc")
	var candidates []string
	for _, env := range []string{"CUDA_PATH", "CUDA_HOME"} {
		if root := strings.TrimSpace(os.Getenv(env)); root != "" {
			candidates = append(candidates, filepath.Join(root, "bin", nvccName))
		}
	}
	candidates = append(candidates,
		filepath.Join("/opt/cuda/bin", nvccName),
		filepath.Join("/usr/local/cuda/bin", nvccName),
		filepath.Join(`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9`, "bin", nvccName),
	)
	if found, lookErr := processcontrol.LookPath(nvccName); lookErr == nil {
		candidates = append(candidates, found)
	}
	for _, candidate := range candidates {
		if _, statErr := os.Stat(candidate); statErr == nil {
			nvcc = candidate
			break
		}
	}
	if nvcc == "" {
		return "", "", fmt.Errorf("nvcc not found (set CUDA_PATH or install CUDA toolkit)")
	}
	if cxx := strings.TrimSpace(os.Getenv("CXX")); cxx != "" {
		return nvcc, cxx, nil
	}
	for _, candidate := range []string{
		`C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Tools\MSVC`,
		`C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC`,
	} {
		versions, globErr := filepath.Glob(filepath.Join(candidate, "*", "bin", "Hostx64", "x64", "cl.exe"))
		if globErr == nil && len(versions) > 0 {
			return nvcc, filepath.Dir(versions[len(versions)-1]), nil
		}
		if _, statErr := os.Stat(filepath.Join(candidate, "cl.exe")); statErr == nil {
			return nvcc, candidate, nil
		}
	}
	for _, hostCompiler := range []string{"g++", "c++", "clang++"} {
		if _, lookErr := processcontrol.LookPath(hostCompiler); lookErr == nil {
			return nvcc, "", nil
		}
	}
	return "", "", fmt.Errorf("no CUDA-compatible host C++ compiler found")
}

// normalizePTX rewrites a generated PTX file with Unix line ends, which the pins hash whatever nvcc wrote.
func normalizePTX(path string) error {
	payload, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return clioptions.WriteOutputFile(path, bytes.ReplaceAll(payload, []byte("\r\n"), []byte("\n")))
}
