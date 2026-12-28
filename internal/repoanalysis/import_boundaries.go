package repoanalysis

import (
	"maps"
	"slices"
	"strings"
)

// freeClosure holds the import closures of some packages free of others, under any build that takes a file.
//   - of = the packages whose closures are read, and free = the packages none of them may reach
//   - tests = the closure opens with what the package's own tests import too, as go test builds it
//   - cost = what a reach costs, said in the refusal
//   - each list names its packages by their import paths, with spaces between: a directory's name would read as a
//     read of every document beneath it (TrackedDocumentCensus)
type freeClosure struct {
	of, free string
	tests    bool
	cost     string
}

// freeClosures are the boundaries of the module's import graph. Each was a go list in a test of its own, which a change
// met only in the test stage: five refusals from 2026-12-16 to 2026-12-22 named a closure and no import (SQA-976).
// Read from the syntax the rules stage already holds (checkTestLayers), a broken one is refused there with its chain.
var freeClosures = []freeClosure{
	{of: "overgo/cmd/loop overgo/cmd/overgodb overgo/internal/scorecard",
		free: "overgo/internal/cuda/kernel overgo/internal/cuda/executor overgo/internal/inference overgo/internal/projector overgo/internal/speechrecognition overgo/internal/adaptertrain overgo/internal/optimizer",
		cost: "a change to live model code or an embedded kernel would rebuild a tool that only reads records"},
	{of: "overgo/internal/cuda/cublas overgo/internal/cuda/cudnn overgo/internal/cuda/kernel overgo/internal/cuda/device overgo/internal/cuda/testutil", tests: true,
		free: "overgo/internal/testevidence overgo/internal/runrecord overgo/internal/clioptions overgo/internal/sampling overgo/internal/latentvideo overgo/internal/model",
		cost: "a change to a run record, a sampler, a model or a command helper would run the kernel packages' cuda lane (SQA-588)"},
	{of: "overgo/internal/model overgo/internal/cuda/executor", tests: true,
		free: "overgo/internal/sampling",
		cost: "a sampler edit would run the executor's cuda lane (SQA-598)"},
	{of: "overgo/internal/cuda/cublas overgo/internal/devicemath overgo/internal/devicegrad overgo/internal/englishnorm overgo/internal/hfhub overgo/internal/hfrepo overgo/internal/hostmath overgo/internal/hostoptimizer overgo/internal/peft overgo/internal/protection overgo/internal/torchrng overgo/internal/workflowclock", tests: true,
		free: "overgo/internal/artifact overgo/internal/dataroot overgo/internal/testutil",
		cost: "a pure or kernel package's tests would read the data root and rerun with it (SQA-628)"},
	{of: "overgo/internal/clioptions overgo/cmd/plan overgo/cmd/cuda-info",
		free: "overgo/internal/inference",
		cost: "a generic command would build the model runtime"},
	{of: "overgo/internal/clioptions",
		free: "overgo/internal/cuda/driver",
		cost: "the generic command helpers would build the CUDA driver"},
	{of: "overgo/cmd/seam-align",
		free: "overgo/internal/landing overgo/internal/repoanalysis",
		cost: "a study would build the gate"},
}

// The boundaries no list of closures says.
//   - leafHelper may reach its own package and roundoffHome alone, so no test's checks import the module
//   - modelOpener must reach modelRuntime, the implementation the generic commands leave to it
const (
	leafHelper   = "overgo/internal/testcheck"
	modelOpener  = "overgo/internal/modelcli"
	modelRuntime = "overgo/internal/inference"
)

// importClosure is what a package reaches of the module through production imports, each reached package keyed to the
// one that first imports it, nearest first, and the package itself to "". With tests, its own tests' imports open the
// closure beside its production ones, and no other package's tests enter it.
func importClosure(packages map[string]*testedPackage, from string, tests bool) map[string]string {
	importedBy := map[string]string{from: ""}
	queue := []string{from}
	for at := 0; at < len(queue); at++ {
		tested := packages[queue[at]]
		if tested == nil {
			continue
		}
		kinds := []map[string]bool{tested.production}
		if tests && at == 0 {
			kinds = append(kinds, tested.internal, tested.external)
		}
		for _, kind := range kinds {
			for _, imported := range slices.Sorted(maps.Keys(kind)) {
				if _, reached := importedBy[imported]; !reached {
					importedBy[imported] = queue[at]
					queue = append(queue, imported)
				}
			}
		}
	}
	return importedBy
}

// importChain says how a closure reaches a package: each import from the closure's own package to it.
func importChain(importedBy map[string]string, reached string) string {
	var chain []string
	for at := reached; at != ""; at = importedBy[at] {
		chain = append(chain, strings.TrimPrefix(at, modulePrefix))
	}
	slices.Reverse(chain)
	return strings.Join(chain, " imports ")
}

// brokenBoundaries names each boundary of the module's import graph the packages break, one to a line and sorted, with
// the chain of imports that breaks it. A package the tree does not hold reaches nothing and breaks none.
func brokenBoundaries(packages map[string]*testedPackage) []string {
	var broken []string
	for _, boundary := range freeClosures {
		for from := range strings.FieldsSeq(boundary.of) {
			importedBy := importClosure(packages, from, boundary.tests)
			for free := range strings.FieldsSeq(boundary.free) {
				if _, reached := importedBy[free]; reached {
					broken = append(broken, importChain(importedBy, free)+": "+boundary.cost)
				}
			}
		}
	}
	// Only the three workspaces still wired directly into the server may
	// bring in CUDA. Remove those edges before walking, so an allowed path
	// never hides a second path through a different direct import.
	const server = "overgo/internal/server"
	if pkg := packages[server]; pkg != nil {
		remaining := maps.Clone(pkg.production)
		delete(remaining, "overgo/internal/modelbuilder")
		delete(remaining, "overgo/internal/speechrecognition")
		delete(remaining, "overgo/internal/trainingworkflow")
		graph := maps.Clone(packages)
		graph[server] = &testedPackage{production: remaining}
		parents := importClosure(graph, server, false)
		for reached := range parents {
			if strings.HasPrefix(reached, "overgo/internal/cuda/") {
				broken = append(broken, importChain(parents, reached)+": pass the device runtime to the server through its launcher")
			}
		}
	}
	leaf := importClosure(packages, leafHelper, false)
	for _, reached := range slices.Sorted(maps.Keys(leaf)) {
		if reached != leafHelper && reached != modulePrefix+roundoffHome {
			broken = append(broken, importChain(leaf, reached)+": every test's checks would import the module")
		}
	}
	if _, opens := importClosure(packages, modelOpener, false)[modelRuntime]; !opens && packages[modelOpener] != nil {
		broken = append(broken, importChain(map[string]string{modelOpener: ""}, modelOpener)+" no longer imports "+importChain(map[string]string{modelRuntime: ""}, modelRuntime)+": the model opener lost the runtime the generic commands leave to it")
	}
	slices.Sort(broken)
	return broken
}
