package gosource

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
)

// Package is one package of a package graph as go list reports it: the fields the code identities, the cycle's
// trigger and the lanes' reach read of it.
type Package struct {
	ImportPath, Dir string
	// BuildID is the package's build identity, which a list with -export fills: its sources, cgo and embedded files
	// decide it.
	BuildID                                                      string
	Imports, Deps                                                []string
	GoFiles, CgoFiles, TestGoFiles, XTestGoFiles, IgnoredGoFiles []string
	EmbedPatterns, EmbedFiles                                    []string
	Module                                                       *struct{ Path, Version string }
	Error                                                        *struct{ Err string }
	DepsErrors                                                   []struct{ Err string }
}

// ListGraph is the package graph one go list of the checkout at root gives, in its order: the packages the arguments
// name and, with deps, every package they import, where a package or dependency that cannot load refuses the graph.
// Every code identity is a query over one: the inference surface's digest and its execution identities, the cycle's
// trigger and the lanes' reach (HostBuildClosure).
func ListGraph(ctx context.Context, root string, deps bool, arguments ...string) ([]Package, error) {
	return listGraphEnv(ctx, root, deps, nil, arguments...)
}

func listGraphEnv(ctx context.Context, root string, deps bool, env []string, arguments ...string) ([]Package, error) {
	flags := []string{"list", "-e", "-json"}
	if deps {
		flags = append(flags, "-deps")
	}
	output, err := goOutputEnv(ctx, root, env, append(flags, arguments...)...)
	if err != nil {
		return nil, err
	}
	var graph []Package
	decoder := json.NewDecoder(bytes.NewReader(output))
	for {
		var pkg Package
		if err := decoder.Decode(&pkg); errors.Is(err, io.EOF) {
			return graph, nil
		} else if err != nil {
			return nil, err
		}
		if deps && pkg.Error != nil {
			return nil, fmt.Errorf("dependency source selection: %s: %s", pkg.ImportPath, pkg.Error.Err)
		}
		if deps && len(pkg.DepsErrors) != 0 {
			return nil, fmt.Errorf("dependency source selection: %s: %s", pkg.ImportPath, pkg.DepsErrors[0].Err)
		}
		graph = append(graph, pkg)
	}
}

// BuildIdentity names what the binary of the packages patterns name at root is built from: every package it links and
// each one's build identity (its BuildID, which its sources, cgo and embedded files decide), read without the version
// control stamp a main package compiles in, which changes with every commit. Two checkouts whose binaries share it run
// the same code, whatever their commits (SQA-662: a main package's BuildID alone missed a dependency's function body).
func BuildIdentity(ctx context.Context, root string, patterns ...string) (string, error) {
	graph, err := ListGraph(ctx, root, true, append([]string{"-buildvcs=false", "-export"}, patterns...)...)
	if err != nil {
		return "", err
	}
	var built strings.Builder
	for _, pkg := range graph {
		fmt.Fprintf(&built, "%s %s\n", pkg.ImportPath, pkg.BuildID)
	}
	linked := sha256.Sum256([]byte(built.String()))
	return hex.EncodeToString(linked[:]), nil
}
