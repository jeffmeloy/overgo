package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/clioptions"
	cudaKernel "overgo/internal/cuda/kernel"
	"overgo/internal/strictjson"
)

const manifestPath = "kernels/manifest.json"

// compilerWords is how many words the compiler line ends in: release, its version, and the compiler's.
const compilerWords = 3

// compilerLine is what a PTX file's comment says of the compiler that wrote it, release 13.0, V13.0.88.
func compilerLine(data []byte) (string, bool) {
	for line := range strings.Lines(string(data)) {
		named, found := strings.CutPrefix(line, "// Cuda compilation tools, ")
		if !found {
			continue
		}
		named = strings.TrimSpace(named)
		words := strings.Fields(named)
		if len(words) == compilerWords && words[0] == "release" && strings.HasSuffix(words[1], ",") && strings.HasPrefix(words[2], "V") {
			return named, true
		}
	}
	return "", false
}

// projectIncludes are the headers a source includes by quotes: a system header's angle brackets name nothing the manifest pins.
func projectIncludes(data []byte) []string {
	var included []string
	for line := range strings.Lines(string(data)) {
		directive, found := strings.CutPrefix(strings.TrimLeft(line, " \t"), "#")
		if !found {
			continue
		}
		target, found := strings.CutPrefix(strings.TrimLeft(directive, " \t"), "include")
		if !found {
			continue
		}
		quoted, found := strings.CutPrefix(strings.TrimLeft(target, " \t"), `"`)
		if !found {
			continue
		}
		if name, _, closed := strings.Cut(quoted, `"`); closed && name != "" {
			included = append(included, name)
		}
	}
	return included
}

// ptxEntry is one kernel entry of a PTX file: its name and the lines that declare its parameters.
type ptxEntry struct {
	name       string
	parameters []string
}

// ptxEntryList reads a PTX file's entries, each from its .visible .entry line to the line that closes it.
func ptxEntryList(data []byte) []ptxEntry {
	var entries []ptxEntry
	open := false
	for line := range strings.Lines(string(data)) {
		if head, found := strings.CutPrefix(line, ".visible .entry "); found {
			name, rest, _ := strings.Cut(head, "(")
			entries = append(entries, ptxEntry{name: name})
			open = !strings.HasPrefix(rest, ")")
			continue
		}
		if !open {
			continue
		}
		if strings.HasPrefix(line, ")") {
			open = false
			continue
		}
		entries[len(entries)-1].parameters = append(entries[len(entries)-1].parameters, line)
	}
	return entries
}

// parameterWords is the fewest words a parameter line holds: .param, its type and its name.
const parameterWords = 3

// parameterLayout is a parameter's declaration without its name: .u64, or .align 4 .b8[16].
func parameterLayout(line string) string {
	words := strings.Fields(strings.TrimRight(strings.TrimSpace(line), ","))
	if len(words) < parameterWords || words[0] != ".param" {
		return ""
	}
	last := len(words) - 1
	_, extent, sized := strings.Cut(words[last], "[")
	layout := strings.Join(words[1:last], " ")
	if sized {
		layout += "[" + extent
	}
	return layout
}

type manifest struct {
	Schema          int      `json:"schema"`
	ABIVersion      int      `json:"abiVersion"`
	CUDAToolkit     string   `json:"cudaToolkit"`
	NVCC            string   `json:"nvcc"`
	Target          string   `json:"target"`
	CompilerFlags   []string `json:"compilerFlags"`
	DefaultThreads  int      `json:"defaultThreads"`
	VAEConvTile     int      `json:"vaeConvTile"`
	SharedMemoryABI string   `json:"sharedMemoryABI"`
	Modules         []module `json:"modules"`
}

type module struct {
	Executor           bool               `json:"executor,omitempty"`
	Source             string             `json:"source"`
	SourceSHA256       string             `json:"sourceSha256"`
	SourceDependencies []sourceDependency `json:"sourceDependencies,omitempty"`
	Asset              string             `json:"asset"`
	AssetSHA256        string             `json:"assetSha256"`
	// Both targets export the same functions with the same argument layouts.
	SM80Asset       string `json:"sm80Asset"`
	SM80AssetSHA256 string `json:"sm80AssetSha256"`
	// CompilerFlags: optional per-module nvcc flag override recorded when a
	// module deviates from the manifest-global compilerFlags. torch_cuda_randn
	// omits -use_fast_math for bit-exact curand normals.
	CompilerFlags []string `json:"compilerFlags,omitempty"`
	Functions     []string `json:"functions"`
	// RoundedFunctions are the functions whose every float add, subtract, multiply, fused multiply-add and division
	// names its rounding (requireRounded): every normalization row, written to the rounding each compiled to
	// (kernels/cuda/rounding.cuh).
	RoundedFunctions []string         `json:"roundedFunctions,omitempty"`
	ArgumentLayouts  []argumentLayout `json:"argumentLayouts"`
}

type sourceDependency struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}

type argumentLayout struct {
	Parameters []string `json:"parameters"`
	Functions  []string `json:"functions"`
}

func main() {
	update := flag.Bool("update", false, "update source and asset hashes")
	flag.Parse()
	if flag.NArg() != 0 {
		fmt.Fprintln(os.Stderr, "usage: kernel-manifest [-update]")
		os.Exit(1)
	}
	if err := run(".", *update); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(root string, update bool) error {
	manifestFile := filepath.Join(root, filepath.FromSlash(manifestPath))
	data, err := os.ReadFile(manifestFile)
	if err != nil {
		return err
	}
	var document manifest
	if err := strictjson.DecodeBytes(data, &document); err != nil {
		return fmt.Errorf("kernel manifest: %w", err)
	}
	if document.Schema != 2 || document.ABIVersion < 1 {
		return errors.New("kernel manifest: unsupported schema or ABI version")
	}
	if document.Target != "compute_89" || document.DefaultThreads <= 0 ||
		document.VAEConvTile <= 0 || document.SharedMemoryABI == "" {
		return errors.New("kernel manifest: target or launch ABI is incomplete")
	}
	// An update runs before the Go bindings are regenerated from it (build-kernels), so only a check holds them to it.
	if !update && (document.ABIVersion != cudaKernel.BundleABIVersion ||
		document.Target != cudaKernel.BundleTarget ||
		document.DefaultThreads != cudaKernel.BundleDefaultThreads ||
		document.VAEConvTile != cudaKernel.BundleVAEConvTile) {
		return errors.New("kernel manifest: Go host kernel ABI identity is stale")
	}
	if len(document.Modules) == 0 {
		return errors.New("kernel manifest: no modules")
	}
	assetDir := path.Dir(document.Modules[0].Asset)
	ampereDir := path.Join(assetDir, "sm80")
	seenSource := map[string]struct{}{}
	seenAsset := map[string]string{}
	for index := range document.Modules {
		item := &document.Modules[index]
		if _, duplicate := seenSource[item.Source]; duplicate {
			return fmt.Errorf("kernel manifest: duplicate source %q", item.Source)
		}
		if _, duplicate := seenAsset[item.Asset]; duplicate {
			return fmt.Errorf("kernel manifest: duplicate asset %q", item.Asset)
		}
		seenSource[item.Source] = struct{}{}
		if path.Dir(item.Asset) != assetDir {
			return fmt.Errorf("kernel manifest: expected %q under %q", item.Asset, assetDir)
		}
		ampere := path.Join(ampereDir, path.Base(item.Asset))
		if update {
			item.SM80Asset = ampere
		} else if item.SM80Asset != ampere {
			return fmt.Errorf("kernel manifest: %q must also pin %q", item.Asset, ampere)
		}
		sourceHash, err := fileHash(root, item.Source)
		if err != nil {
			return err
		}
		if update {
			item.SourceSHA256 = sourceHash
		} else if item.SourceSHA256 != sourceHash {
			return fmt.Errorf("kernel manifest: hash for %q is stale", item.Source)
		}
		included, err := includedSources(root, item.Source)
		if err != nil {
			return err
		}
		if update {
			item.SourceDependencies = pinnedAs(included, item.SourceDependencies)
		} else if err := requirePinned(item, included); err != nil {
			return err
		}
		for dependencyIndex := range item.SourceDependencies {
			dependency := &item.SourceDependencies[dependencyIndex]
			dependencyHash, dependencyErr := fileHash(root, dependency.Path)
			if dependencyErr != nil {
				return dependencyErr
			}
			if update {
				dependency.SHA256 = dependencyHash
			} else if dependency.SHA256 != dependencyHash {
				return fmt.Errorf(
					"kernel manifest: source dependency %q is stale",
					dependency.Path,
				)
			}
		}
		if err := checkPTX(root, document, item, item.Asset, &item.AssetSHA256, "sm_89", update); err != nil {
			return err
		}
		if err := checkPTX(root, document, item, item.SM80Asset, &item.SM80AssetSHA256, "sm_80", update); err != nil {
			return err
		}
		seenAsset[item.Asset] = item.AssetSHA256
		seenAsset[ampere] = item.SM80AssetSHA256
	}
	for _, dir := range []string{assetDir, ampereDir} {
		entries, err := os.ReadDir(filepath.Join(root, filepath.FromSlash(dir)))
		if err != nil {
			return err
		}
		for _, entry := range entries {
			name := path.Join(dir, entry.Name())
			if _, listed := seenAsset[name]; !listed && path.Ext(name) == ".ptx" {
				return fmt.Errorf("kernel manifest: unlisted PTX %q", name)
			}
		}
	}
	if !update {
		for name, pin := range cudaKernel.AssetHashes() {
			asset := path.Join(assetDir, name)
			if hash, ok := seenAsset[asset]; ok && hash != pin {
				return fmt.Errorf("kernel manifest: Go host hash for %q is stale", asset)
			}
		}
		return nil
	}
	output, err := json.MarshalIndent(document, "", "  ")
	if err != nil {
		return err
	}
	return clioptions.WriteOutputFile(manifestFile, append(output, '\n'))
}

// An update derives the ABI from the primary PTX. The fallback must already match it.
func checkPTX(root string, document manifest, item *module, asset string, pin *string, target string, update bool) error {
	data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(asset)))
	if err != nil {
		return fmt.Errorf("kernel manifest: %w", err)
	}
	if err := requireToolchain(document, asset, data); err != nil {
		return err
	}
	if !bytes.Contains(data, []byte("\n.target "+target+"\n")) {
		return fmt.Errorf("kernel manifest: %q must target %s", asset, target)
	}
	if err := requireRounded(item, asset, data); err != nil {
		return err
	}
	sum := sha256.Sum256(data)
	hash := hex.EncodeToString(sum[:])
	if update {
		*pin = hash
	} else if *pin != hash {
		return fmt.Errorf("kernel manifest: hash for %q is stale", asset)
	}
	gotFunctions := ptxEntries(data)
	wantFunctions := slices.Clone(item.Functions)
	slices.Sort(wantFunctions)
	if !slices.Equal(gotFunctions, wantFunctions) {
		return fmt.Errorf("kernel manifest: PTX entries for %q differ: got %v want %v", asset, gotFunctions, wantFunctions)
	}
	gotLayouts := ptxEntryABIs(data)
	if update && asset == item.Asset {
		item.ArgumentLayouts = groupArgumentLayouts(item.Functions, gotLayouts)
	}
	if err := verifyArgumentLayouts(item, gotLayouts); err != nil {
		return fmt.Errorf("kernel manifest: argument ABI for %q: %w", asset, err)
	}
	return nil
}

// requireToolchain holds a compiled asset to the toolchain the manifest records.
func requireToolchain(document manifest, asset string, data []byte) error {
	named, found := compilerLine(data)
	if !found {
		return fmt.Errorf("kernel manifest: %q names no compiler", asset)
	}
	if recorded := "release " + document.CUDAToolkit + ", V" + document.NVCC; named != recorded {
		return fmt.Errorf("kernel manifest: %q was compiled by %s, and the manifest records %s", asset, named, recorded)
	}
	return nil
}

// requireRounded refuses a module that names a function rounded (roundedFunctions) and does not export it, that exports
// a normalization row, a function named for a norm or an RMS, it does not name rounded, or whose rounded function leaves
// the rounding of a float step to the driver's compiler (unroundedArithmetic): a later rewrite cannot move a rounded
// row's numbers unseen. The row's rule was a test's reading of the manifest, which three landings from 2026-12-21 met
// only in the test stage (SQA-976); here the update that follows a kernel build refuses it, and a landing's rules stage.
func requireRounded(item *module, asset string, data []byte) error {
	for _, name := range item.RoundedFunctions {
		if !slices.Contains(item.Functions, name) {
			return fmt.Errorf("kernel manifest: %q names %q rounded and exports no such function", asset, name)
		}
	}
	for _, name := range item.Functions {
		words := strings.Split(name, "_")
		if (slices.Contains(words, "norm") || slices.Contains(words, "rms")) && !slices.Contains(item.RoundedFunctions, name) {
			return fmt.Errorf("kernel manifest: %q exports the normalization row %q and does not name it rounded: name the rounding of each float step it takes (kernels/cuda/rounding.cuh) and add it to roundedFunctions", asset, name)
		}
	}
	if unrounded := unroundedArithmetic(data, item.RoundedFunctions); len(unrounded) != 0 {
		return fmt.Errorf("kernel manifest: %q leaves the rounding of its rounded functions to the driver's compiler: %s",
			asset, strings.Join(unrounded, "; "))
	}
	return nil
}

// floatArithmetic are the PTX operations whose float results the driver's compiler may fuse, or for div.approx and
// div.full expand into a product it may fuse, when no rounding is named.
var floatArithmetic = []string{"add", "sub", "mul", "fma", "mad", "div"}

// floatTypes are the PTX float types an operation's last suffix names.
var floatTypes = []string{"f16", "f16x2", "bf16", "bf16x2", "f32", "f64"}

// roundings are the PTX rounding modifiers: an operation that names one is computed as written.
var roundings = []string{"rn", "rz", "rm", "rp"}

// unroundedArithmetic names each float add, subtract, multiply, fused multiply-add or division that names no rounding in
// the entries of compiled PTX named names. The driver compiles PTX when it loads it and may fuse such an operation with
// its neighbours as it chooses, by the shape of the code around it: once layer_norm_modulate_f32 held a row in registers
// (835d439d4), the driver fused the row mean into each centred value and Unlimited-OCR's projector read its exact
// suite's pages two tokens apart.
func unroundedArithmetic(data []byte, names []string) (unrounded []string) {
	entry := ""
	for line := range strings.Lines(string(data)) {
		if head, found := strings.CutPrefix(line, ".visible .entry "); found {
			name, _, _ := strings.Cut(head, "(")
			entry = ""
			if slices.Contains(names, name) {
				entry = name
			}
			continue
		}
		if entry == "" {
			continue
		}
		if strings.HasPrefix(line, "}") {
			entry = ""
			continue
		}
		fields := strings.Fields(line)
		if len(fields) != 0 && strings.HasPrefix(fields[0], "@") {
			fields = fields[1:]
		}
		if len(fields) == 0 {
			continue
		}
		suffixes := strings.Split(fields[0], ".")
		if !slices.Contains(floatArithmetic, suffixes[0]) || !slices.Contains(floatTypes, suffixes[len(suffixes)-1]) ||
			slices.ContainsFunc(suffixes[1:], func(suffix string) bool { return slices.Contains(roundings, suffix) }) {
			continue
		}
		unrounded = append(unrounded, entry+": "+strings.TrimSuffix(strings.Join(fields, " "), ";"))
	}
	return unrounded
}

// includedSources walks a kernel source's project includes, each relative to the file that names it, so a header compiled
// into a module is pinned without anyone listing it.
func includedSources(root, source string) ([]string, error) {
	seen := map[string]bool{}
	var walk func(file string) error
	walk = func(file string) error {
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(file)))
		if err != nil {
			return err
		}
		for _, name := range projectIncludes(data) {
			included := path.Join(path.Dir(file), name)
			if seen[included] {
				continue
			}
			seen[included] = true
			if err := walk(included); err != nil {
				return err
			}
		}
		return nil
	}
	if err := walk(source); err != nil {
		return nil, err
	}
	return slices.Sorted(maps.Keys(seen)), nil
}

// pinnedAs is the included files as dependencies, each keeping its pin until the update hashes it.
func pinnedAs(included []string, pinned []sourceDependency) []sourceDependency {
	dependencies := make([]sourceDependency, 0, len(included))
	for _, file := range included {
		at := slices.IndexFunc(pinned, func(dependency sourceDependency) bool { return dependency.Path == file })
		if at >= 0 {
			dependencies = append(dependencies, pinned[at])
		} else {
			dependencies = append(dependencies, sourceDependency{Path: file})
		}
	}
	return dependencies
}

// requirePinned refuses a module whose pins and includes differ: an unpinned header could change the compiled code with the
// manifest still reading current.
func requirePinned(item *module, included []string) error {
	pinned := make([]string, 0, len(item.SourceDependencies))
	for _, dependency := range item.SourceDependencies {
		pinned = append(pinned, dependency.Path)
	}
	slices.Sort(pinned)
	for _, file := range included {
		if !slices.Contains(pinned, file) {
			return fmt.Errorf("kernel manifest: %q includes %q, which the manifest does not pin; run kernel-manifest -update", item.Source, file)
		}
	}
	for _, file := range pinned {
		if !slices.Contains(included, file) {
			return fmt.Errorf("kernel manifest: %q pins %q, which it does not include; run kernel-manifest -update", item.Source, file)
		}
	}
	return nil
}

func verifyArgumentLayouts(item *module, got map[string][]string) error {
	want := make(map[string][]string, len(item.Functions))
	for _, layout := range item.ArgumentLayouts {
		for _, name := range layout.Functions {
			if _, duplicate := want[name]; duplicate {
				return fmt.Errorf("duplicate function %q", name)
			}
			want[name] = layout.Parameters
		}
	}
	if len(want) != len(item.Functions) {
		return fmt.Errorf("layouts cover %d of %d functions", len(want), len(item.Functions))
	}
	for _, name := range item.Functions {
		parameters, ok := want[name]
		if !ok {
			return fmt.Errorf("missing function %q", name)
		}
		actual, found := got[name]
		if !found {
			return fmt.Errorf("could not parse function %q", name)
		}
		if !slices.Equal(actual, parameters) {
			return fmt.Errorf("function %q parameters are %v, want %v", name, actual, parameters)
		}
	}
	return nil
}

func groupArgumentLayouts(functions []string, entries map[string][]string) []argumentLayout {
	result := make([]argumentLayout, 0)
	indexBySignature := map[string]int{}
	for _, name := range functions {
		parameters := entries[name]
		signature := strings.Join(parameters, "\x00")
		index, ok := indexBySignature[signature]
		if !ok {
			index = len(result)
			indexBySignature[signature] = index
			result = append(result, argumentLayout{Parameters: parameters})
		}
		result[index].Functions = append(result[index].Functions, name)
	}
	return result
}

func fileHash(root, name string) (string, error) {
	data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(name)))
	if err != nil {
		return "", err
	}
	data = bytes.ReplaceAll(data, []byte("\r\n"), []byte("\n"))
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}

func ptxEntries(data []byte) []string {
	var result []string
	for _, entry := range ptxEntryList(data) {
		result = append(result, entry.name)
	}
	slices.Sort(result)
	return result
}

func ptxEntryABIs(data []byte) map[string][]string {
	result := map[string][]string{}
	for _, entry := range ptxEntryList(data) {
		layout := []string{}
		for _, parameter := range entry.parameters {
			if declared := parameterLayout(parameter); declared != "" {
				layout = append(layout, declared)
			}
		}
		result[entry.name] = layout
	}
	return result
}
