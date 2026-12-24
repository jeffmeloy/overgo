package repoanalysis

import (
	"encoding/json"
	"fmt"
	"go/ast"
	"go/types"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	"overgo/internal/testcheck"
)

// testRepeatMost is the most bodies of one skeleton one package's tests may hold: two copies stay readable beside each
// other, and a third is a body to fold into one the cases share. Packages are judged apart, since a helper two
// packages' tests share is a dependency between their lanes that a few repeated lines do not pay for.
const testRepeatMost = 2

// boundTests are the test files a claim of compatibility.json names as its
// evidence: each changes with a verification of its own, so a fold leaves it.
func boundTests(t *testing.T, root string) map[string]bool {
	t.Helper()
	bound := map[string]bool{}
	data := testcheck.Must(os.ReadFile(filepath.Join(root, "compatibility.json")))(t)
	var manifest struct {
		Claims []struct {
			Evidence []struct {
				Path string `json:"path"`
			} `json:"evidence"`
		} `json:"claims"`
	}
	testcheck.NoError(t, json.Unmarshal(data, &manifest))
	for _, claim := range manifest.Claims {
		for _, evidence := range claim.Evidence {
			bound[evidence.Path] = true
		}
	}
	return bound
}

// testBodies reads the function and closure bodies of repeatLeast nodes or more of the loaded module's test files by
// package and skeleton, each package's tests type-checked as its test binary builds them: the in-package tests with the package's
// files, the external tests against that build. It reads the tests that change freely: not those bound by a claim or
// a record (boundTests).
func testBodies(t *testing.T, load *moduleLoad) map[string][]bodySite {
	t.Helper()
	bound := boundTests(t, load.root)
	var guard sync.Mutex
	var group sync.WaitGroup
	skeletons := map[string][]bodySite{}
	failures := []error{}
	for importPath, checked := range load.module {
		group.Go(func() {
			testFiles, err := load.parse(checked.listed, checked.listed.TestGoFiles)
			external, externalErr := load.parse(checked.listed, checked.listed.XTestGoFiles)
			if err != nil || externalErr != nil {
				guard.Lock()
				failures = append(failures, err, externalErr)
				guard.Unlock()
				return
			}
			read := func(files []*ast.File, info *types.Info) {
				for _, file := range files {
					relative, _ := filepath.Rel(load.root, load.fset.Position(file.Pos()).Filename)
					relative = filepath.ToSlash(relative)
					if bound[relative] {
						continue
					}
					ast.Inspect(file, func(node ast.Node) bool {
						var body *ast.BlockStmt
						switch typed := node.(type) {
						case *ast.FuncDecl:
							body = typed.Body
						case *ast.FuncLit:
							body = typed.Body
						}
						if body == nil {
							return true
						}
						if skeleton, values, nodes := bodyShape(body, info); nodes >= repeatLeast {
							place := load.fset.Position(body.Pos())
							endPlace := load.fset.Position(body.End())
							relative, _ := filepath.Rel(load.root, place.Filename)
							relSlash := filepath.ToSlash(relative)
							guard.Lock()
							skeleton = filepath.ToSlash(filepath.Dir(relSlash)) + "\x00" + skeleton
							skeletons[skeleton] = append(skeletons[skeleton], bodySite{
								at: fmt.Sprintf("%s:%d", relSlash, place.Line), file: relSlash,
								startLine: place.Line, endLine: endPlace.Line, nodes: nodes, values: values,
							})
							guard.Unlock()
						}
						return true
					})
				}
			}
			built := checked.pkg
			if len(testFiles) != 0 {
				var info *types.Info
				built, info, _ = load.check(checked.listed, importPath, append(slices.Clone(checked.files), testFiles...), nil, nil)
				read(testFiles, info)
			}
			if len(external) != 0 {
				_, info, _ := load.check(checked.listed, importPath+"_test", external, built, nil)
				read(external, info)
			}
		})
	}
	group.Wait()
	for _, failure := range failures {
		testcheck.NoError(t, failure)
	}
	return skeletons
}
