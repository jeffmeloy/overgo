package main

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	cudaKernel "overgo/internal/cuda/kernel"
	"overgo/internal/testcheck"
)

// TestEveryIncludedKernelSourceIsPinned: every header a module compiles in is pinned, whichever file includes it, so a
// planted include refuses the manifest, and a pin of a header no longer included does too.
func TestEveryIncludedKernelSourceIsPinned(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	write := func(name, content string) {
		t.Helper()
		file := filepath.Join(root, filepath.FromSlash(name))
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(file), 0o755))
		testcheck.NoError(t, os.WriteFile(file, []byte(content), 0o644))
	}
	write("kernels/cuda/main.cu", "#include <stdint.h>\n  #include \"first.cuh\"\n// #include is prose here\n")
	write("kernels/cuda/first.cuh", "#  include \"nested/second.cuh\"\n")
	write("kernels/cuda/nested/second.cuh", "#include \"../first.cuh\"\n")
	included := testcheck.Must(includedSources(root, "kernels/cuda/main.cu"))(t)
	if want := []string{"kernels/cuda/first.cuh", "kernels/cuda/nested/second.cuh"}; !slices.Equal(included, want) {
		t.Fatalf("included = %v, want %v", included, want)
	}
	item := &module{Source: "kernels/cuda/main.cu", SourceDependencies: pinnedAs(included, nil)}
	testcheck.NoError(t, requirePinned(item, included))
	write("kernels/cuda/first.cuh", "#include \"planted.cuh\"\n#include \"nested/second.cuh\"\n")
	write("kernels/cuda/planted.cuh", "\n")
	planted := testcheck.Must(includedSources(root, "kernels/cuda/main.cu"))(t)
	if err := requirePinned(item, planted); err == nil || !strings.Contains(err.Error(), "planted.cuh") {
		t.Fatalf("a planted include: %v", err)
	}
	if err := requirePinned(item, included[:1]); err == nil || !strings.Contains(err.Error(), "does not include") {
		t.Fatalf("a pin of a header no longer included: %v", err)
	}
}

// fixtureCompiler is the line nvcc writes into a PTX file, naming the toolchain the fixture manifest records.
const fixtureCompiler = "// Cuda compilation tools, release 12.9, V12.9.86\n"

// TestRecordedToolchainMatchesCompiledCode: a PTX file naming another release is refused, as one that names none is, and
// the committed assets name what the manifest records.
func TestRecordedToolchainMatchesCompiledCode(t *testing.T) {
	t.Parallel()
	recorded := manifest{CUDAToolkit: "12.9", NVCC: "12.9.86"}
	testcheck.NoError(t, requireToolchain(recorded, "x.ptx", []byte(fixtureCompiler)))
	for name, ptx := range map[string]string{
		"another release": "// Cuda compilation tools, release 13.0, V13.0.1\n",
		"another build":   "// Cuda compilation tools, release 12.9, V12.9.99\n",
		"no compiler":     ".version 8.8\n",
	} {
		if err := requireToolchain(recorded, "x.ptx", []byte(ptx)); err == nil {
			t.Errorf("%s was accepted", name)
		}
	}
}

// alignedLoads counts, in compiled code, the words aligned down by and.b64 -4 whose second word is read behind a branch and
// those whose second word is read regardless. A device test cannot force an unmapped neighbour, so this reads the code.
func alignedLoads(ptx string) (guarded, unguarded int) {
	const window = 16
	lines := strings.Split(ptx, "\n")
	for index, line := range lines {
		fields := strings.Fields(strings.TrimSuffix(strings.TrimSpace(line), ";"))
		if len(fields) != 4 || fields[0] != "and.b64" || fields[3] != "-4" {
			continue
		}
		second, branched := "["+strings.TrimSuffix(fields[1], ",")+"+4]", false
		for _, following := range lines[index+1 : min(index+window, len(lines))] {
			branched = branched || strings.Contains(following, " bra ")
			if !strings.Contains(following, second) {
				continue
			}
			if branched {
				guarded++
			} else {
				unguarded++
			}
			break
		}
	}
	return guarded, unguarded
}

// TestAnAlignedWordLoadsOnce: load_i32_unaligned reads a second word only for an unaligned address, in every copy the
// compiler inlined: at a tensor's last word that word lies past the allocation.
func TestAnAlignedWordLoadsOnce(t *testing.T) {
	t.Parallel()
	const planted = "and.b64  	%rd60, %rd59, -4;\n\tld.u32 	%r547, [%rd60];\n\tld.u32 	%r548, [%rd60+4];\n"
	if guarded, unguarded := alignedLoads(planted); guarded != 0 || unguarded != 1 {
		t.Fatalf("a planted unguarded load reads as %d guarded, %d unguarded", guarded, unguarded)
	}
	compiled := testcheck.Must(os.ReadFile(filepath.Join("..", "..", "internal", "cuda", "kernel", "ops_f32.ptx")))(t)
	guarded, unguarded := alignedLoads(string(compiled))
	if guarded == 0 || unguarded != 0 {
		t.Fatalf("ops_f32.ptx holds %d guarded and %d unguarded second loads", guarded, unguarded)
	}
}

// TestANormRowNamesItsRounding: every float add, subtract, multiply, fused multiply-add and division of a rounded function
// (roundedFunctions) names its rounding, so the driver's compiler, which compiles the PTX when it loads it, has no fusing
// of its own to choose (kernels/cuda/rounding.cuh): the manifest refuses a rounded function that leaves one to it, as it
// refused a layer-norm row whose mean the driver fused into each centred value (ocr-determinism), and a rounded name
// the module does not export. Every normalization row, a function named for a norm or an RMS, is rounded, and the
// manifest refuses a module that exports one it does not name so, as it refuses the tree's (TestKernelManifestIsCurrent).
func TestANormRowNamesItsRounding(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	for _, directory := range []string{"kernels", "src", "asset/sm80"} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(root, directory), 0o755))
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "src", "x.cu"), []byte("\n"), 0o644))
	plant := func(body string, rounded string) error {
		t.Helper()
		entries := ".visible .entry x_norm(\n\t.param .u64 x_param_0\n)\n{\n" + body + "}\n" +
			".visible .entry y(\n\t.param .u64 y_param_0\n)\n{\n\tsub.ftz.f32 \t%f1, %f2, %f3;\n}\n"
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, "asset", "x.ptx"), []byte(fixtureCompiler+".target sm_89\n"+entries), 0o644))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, "asset", "sm80", "x.ptx"), []byte(fixtureCompiler+".target sm_80\n"+entries), 0o644))
		document := fmt.Sprintf(`{"schema": 2, "abiVersion": %d, "cudaToolkit": "12.9", "nvcc": "12.9.86", "target": "compute_89",
  "compilerFlags": ["-ptx"], "defaultThreads": 256, "vaeConvTile": %d, "sharedMemoryABI": "explicit-per-launch-v1",
  "modules": [{"source": "src/x.cu", "sourceSha256": "", "asset": "asset/x.ptx", "assetSha256": "",
    "functions": ["x_norm", "y"], "roundedFunctions": [%q], "argumentLayouts": []}]}`,
			cudaKernel.BundleABIVersion, cudaKernel.BundleVAEConvTile, rounded)
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, filepath.FromSlash(manifestPath)), []byte(document), 0o644))
		return run(root, true)
	}
	rounded := "\tdiv.rn.ftz.f32 \t%f3, %f1, %f2;\n\t@%p1 sub.rn.ftz.f32 \t%f4, %f5, %f3;\n\tfma.rn.ftz.f32 \t%f6, %f4, %f4, %f6;\n" +
		"\tmul.wide.u32 \t%rd1, %r1, 4;\n\trcp.approx.ftz.f32 \t%f7, %f8;\n"
	testcheck.NoError(t, plant(rounded, "x_norm"))
	err := plant(rounded+"\tdiv.approx.ftz.f32 \t%f9, %f1, %f2;\n\t@%p1 sub.ftz.f32 \t%f4, %f5, %f9;\n", "x_norm")
	if err == nil || !strings.Contains(err.Error(), "x_norm: div.approx.ftz.f32 %f9, %f1, %f2; x_norm: sub.ftz.f32 %f4, %f5, %f9") {
		t.Fatalf("a rounded function's unrounded division and difference: %v", err)
	}
	if err := plant(rounded, "z_norm"); err == nil || !strings.Contains(err.Error(), `"z_norm" rounded and exports no such`) {
		t.Fatalf("a rounded name the module does not export: %v", err)
	}
	if err := plant(rounded, "y"); err == nil || !strings.Contains(err.Error(), `exports the normalization row "x_norm" and does not name it rounded`) {
		t.Fatalf("a normalization row the module does not name rounded: %v", err)
	}
}

func TestPTXEntriesSorted(t *testing.T) {
	got := ptxEntries([]byte(fixtureCompiler + ".visible .entry z(\n.visible .entry a(\n"))
	if !slices.Equal(got, []string{"a", "z"}) {
		t.Fatalf("entries = %v", got)
	}
}

func TestPTXEntryABIsPreserveOrderSizeAndAlignment(t *testing.T) {
	data := []byte(`.visible .entry x(
	.param .u64 x_param_0,
	.param .align 8 .b8 x_param_1[16],
	.param .f32 x_param_2
)
`)
	got := ptxEntryABIs(data)["x"]
	want := []string{".u64", ".align 8 .b8[16]", ".f32"}
	if !slices.Equal(got, want) {
		t.Fatalf("ABI = %v, want %v", got, want)
	}
}

func TestFileHashCanonicalizesCheckoutNewlines(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "source.cu")
	testcheck.NoError(t, os.WriteFile(path, []byte("first\nsecond\n"), 0o644))
	want := testcheck.Must(fileHash(root, "source.cu"))(t)
	testcheck.NoError(t, os.WriteFile(path, []byte("first\r\nsecond\r\n"), 0o644))
	got := testcheck.Must(fileHash(root, "source.cu"))(t)
	if got != want {
		t.Fatalf("checkout newline changed source hash: %s != %s", got, want)
	}
}

func checkManifestRegeneration(t *testing.T) {
	root := t.TempDir()
	for _, directory := range []string{"kernels", "src", "asset/sm80"} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(root, directory), 0o755))
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "src", "x.cu"), []byte("#include \"x.cuh\"\n"), 0o644))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "src", "x.cuh"), []byte("table"), 0o644))
	primary := filepath.Join(root, "asset", "x.ptx")
	ampere := filepath.Join(root, "asset", "sm80", "x.ptx")
	const entry = ".visible .entry x(\n\t.param .u64 x_param_0\n)\n"
	const sm80 = fixtureCompiler + ".target sm_80\n" + entry
	const sm89 = fixtureCompiler + ".target sm_89\n" + entry
	testcheck.NoError(t, os.WriteFile(primary, []byte(sm89), 0o644))
	testcheck.NoError(t, os.WriteFile(ampere, []byte(sm80), 0o644))
	document := fmt.Sprintf(`{
  "schema": 2,
  "abiVersion": %d,
  "cudaToolkit": "12.9",
  "nvcc": "12.9.86",
  "target": "compute_89",
  "compilerFlags": ["-ptx"],
  "defaultThreads": 256,
  "vaeConvTile": %d,
  "sharedMemoryABI": "explicit-per-launch-v1",
  "modules": [{
    "source": "src/x.cu",
    "sourceSha256": "",
    "sourceDependencies": [{
      "path": "src/x.cuh",
      "sha256": ""
    }],
    "asset": "asset/x.ptx",
    "assetSha256": "",
    "functions": ["x"],
    "argumentLayouts": [{
      "parameters": [".u64"],
      "functions": ["x"]
    }]
  }]
}`, cudaKernel.BundleABIVersion, cudaKernel.BundleVAEConvTile)
	file := filepath.Join(root, filepath.FromSlash(manifestPath))
	testcheck.NoError(t, os.WriteFile(file, []byte(document), 0o644))
	refuse := func(update bool, reason string) {
		t.Helper()
		if err := run(root, update); err == nil || !strings.Contains(filepath.ToSlash(err.Error()), reason) {
			t.Fatalf("update=%v: want refusal naming %q, got %v", update, reason, err)
		}
	}
	refuse(false, "sm80/x.ptx")
	testcheck.NoError(t, run(root, true))
	testcheck.NoError(t, run(root, false))
	testcheck.NoError(t, os.WriteFile(ampere, []byte(sm80+"// changed\n"), 0o644))
	refuse(false, "sm80/x.ptx")
	testcheck.NoError(t, run(root, true))
	testcheck.NoError(t, run(root, false))
	current := string(testcheck.Must(os.ReadFile(file))(t))
	testcheck.NoError(t, run(root, true))
	if string(testcheck.Must(os.ReadFile(file))(t)) != current {
		t.Fatal("updating unchanged assets changed the manifest")
	}
	testcheck.NoError(t, os.Remove(ampere))
	refuse(false, "sm80/x.ptx")
	refuse(true, "sm80/x.ptx")
	testcheck.NoError(t, os.WriteFile(ampere, []byte(sm89), 0o644))
	refuse(true, "sm_80")
	testcheck.NoError(t, os.WriteFile(ampere, []byte(strings.Replace(sm80, ".entry x", ".entry y", 1)), 0o644))
	refuse(true, "PTX entries")
	testcheck.NoError(t, os.WriteFile(ampere, []byte(strings.Replace(sm80, "12.9.86", "12.9.99", 1)), 0o644))
	refuse(true, "12.9.99")
	testcheck.NoError(t, os.WriteFile(ampere, []byte(sm80+"// changed\n"), 0o644))
	unlisted := filepath.Join(filepath.Dir(ampere), "unlisted.ptx")
	testcheck.NoError(t, os.WriteFile(unlisted, []byte(sm80), 0o644))
	refuse(false, "unlisted.ptx")
	refuse(true, "unlisted.ptx")
	testcheck.NoError(t, os.Remove(unlisted))
	testcheck.NoError(t, run(root, false))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "src", "x.cuh"), []byte("changed"), 0o644))
	refuse(false, "src/x.cuh")
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "src", "x.cuh"), []byte("table"), 0o644))
	testcheck.NoError(t, os.WriteFile(primary, []byte(sm89+"// changed\n"), 0o644))
	refuse(false, "asset/x.ptx")
	testcheck.NoError(t, os.WriteFile(primary, []byte(strings.Replace(sm89, ".u64", ".u32", 1)), 0o644))
	refuse(true, "argument ABI")
	testcheck.NoError(t, os.WriteFile(ampere, []byte(strings.Replace(sm80, ".u64", ".u32", 1)), 0o644))
	testcheck.NoError(t, run(root, true))
	testcheck.NoError(t, run(root, false))
}
