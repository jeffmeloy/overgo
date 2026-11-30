// api-manifest compiles commands, routes, document contracts, protocols and
// authority digests into docs/api_manifest.json. -check verifies its identity.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"overgo/internal/apimanifest"
	"overgo/internal/clioptions"
	"overgo/internal/commanddoc"
	"overgo/internal/gosource"
	"overgo/internal/gosyntax"
	"overgo/internal/server"
)

const manifestJSONPath = "docs/api_manifest.json"

// authorityFiles are the versioned documents that govern automation;
// each is named in the manifest with its content digest.
var authorityFiles = []struct{ name, path string }{
	{"build-retained", "build/RETAINED.json"},
	{"generation-sources", "internal/modelrecipe/generation_source_profiles.json"},
}

func main() {
	clioptions.MainNamed("api-manifest", run)
}

func run() error {
	update := flag.Bool("update", false, "write docs/api_manifest.json")
	check := flag.Bool("check", false, "verify the written manifest matches the source")
	flag.Parse()
	if *update == *check {
		return fmt.Errorf("api-manifest: exactly one of -update or -check")
	}
	manifest, err := compile(".")
	if err != nil {
		return err
	}
	content, err := manifest.Content()
	if err != nil {
		return err
	}
	if *check {
		previous, err := os.ReadFile(filepath.FromSlash(manifestJSONPath))
		if err != nil {
			return fmt.Errorf("api-manifest: %s is absent; regenerate with -update", manifestJSONPath)
		}
		parsed, err := apimanifest.Parse(previous)
		if err != nil {
			return err
		}
		if parsed.ID != manifest.ID {
			// Name what moved, not just that something did: the structured
			// diff turns a staleness refusal into an actionable review.
			changes, compareErr := apimanifest.Compare(parsed, manifest)
			if compareErr != nil {
				return fmt.Errorf("api-manifest: %s is stale and undiffable (%v); regenerate with -update",
					manifestJSONPath, compareErr)
			}
			for _, change := range changes {
				fmt.Printf("api-manifest: changed %s %s %s\n", change.Class, change.Kind, change.Key)
			}
			return fmt.Errorf("api-manifest: %s is stale (have %s want %s, %d change(s)); regenerate with -update",
				manifestJSONPath, parsed.ID, manifest.ID, len(changes))
		}
		fmt.Printf("api-manifest: current at %s\n", manifest.ID)
		return nil
	}
	written, err := writeChanged(filepath.FromSlash(manifestJSONPath), content.Data)
	if err != nil {
		return err
	}
	if !written {
		fmt.Printf("api-manifest: current at %s\n", manifest.ID)
		return nil
	}
	fmt.Printf("wrote %s (%s)\n", manifestJSONPath, manifest.ID)
	return nil
}

// writeChanged writes data to the file unless the file already holds it,
// and reports whether it wrote: rewriting the same bytes moves the file's
// time, and go test reruns every suite that reads it.
func writeChanged(file string, data []byte) (bool, error) {
	if previous, err := os.ReadFile(file); err == nil && bytes.Equal(previous, data) {
		return false, nil
	}
	return true, clioptions.WriteOutputFile(file, data)
}

// supportedContexts are the target platforms overgo commands build for,
// independent of the host OS that regenerates docs/api_manifest.json (SQA-541).
var supportedContexts = []apimanifest.BuildContext{
	{ID: "linux/amd64", GOOS: "linux", GOARCH: "amd64"},
	{ID: "windows/amd64", GOOS: "windows", GOARCH: "amd64"},
}

func compile(root string) (apimanifest.Manifest, error) {
	snapshot, err := gosyntax.DiscoverGo(root, "cmd", "internal")
	if err != nil {
		return apimanifest.Manifest{}, err
	}
	selections := make([]gosource.BuildSelection, 0, len(supportedContexts))
	contextIDs := make([]string, 0, len(supportedContexts))
	for _, target := range supportedContexts {
		selection, err := gosource.TargetBuildSelection(root, target.GOOS, target.GOARCH, "./cmd/...", "./internal/...")
		if err != nil {
			return apimanifest.Manifest{}, err
		}
		selections = append(selections, selection)
		contextIDs = append(contextIDs, target.ID)
	}
	declarations, err := apimanifest.DocumentDeclarations(snapshot, selections)
	if err != nil {
		return apimanifest.Manifest{}, err
	}
	documents := compileDocuments(declarations)
	binaries, err := commandBinaries(root, contextIDs)
	if err != nil {
		return apimanifest.Manifest{}, err
	}
	authorities, err := authorityDigests(root)
	if err != nil {
		return apimanifest.Manifest{}, err
	}
	var protocols []apimanifest.Protocol
	for _, document := range documents {
		if document.Schema == "overgo/agent-tool-manual/v1" {
			protocols = append(protocols, apimanifest.Protocol{
				Name: "agent-tool-manuals", Owner: document.Owner, Transport: "utcp-native",
				Contracts: []apimanifest.ContractRef{{Kind: document.Kind, MediaType: document.MediaType, Schema: document.Schema}},
			})
		}
	}
	return apimanifest.New(apimanifest.Manifest{
		Version:       1,
		Release:       "master",
		BuildContexts: slices.Clone(supportedContexts),
		Binaries:      binaries,
		Routes:        server.APIManifestRoutes(),
		Documents:     documents,
		Protocols:     protocols,
		Authorities:   authorities,
	})
}

// Project source declarations here; the manifest owner validates every contract.
func compileDocuments(declarations []apimanifest.DocumentDeclaration) []apimanifest.Document {
	documents := make([]apimanifest.Document, 0, len(declarations))
	for _, declaration := range declarations {
		documents = append(documents, apimanifest.Document{
			Name: declaration.Name, Owner: declaration.Owner, VersionOwner: declaration.VersionOwner,
			Source: declaration.Source, SourceIdentity: declaration.SourceIdentity,
			Kind: declaration.Kind, MediaType: declaration.MediaType, Schema: declaration.Schema,
			BuildContexts: slices.Clone(declaration.BuildContexts),
		})
	}
	return documents
}

// holdsGoSource reports whether a command directory holds Go source: one a
// fold emptied can keep a store's lock and log, and is no command.
func holdsGoSource(directory string) bool {
	entries, err := os.ReadDir(directory)
	if err != nil {
		return false
	}
	return slices.ContainsFunc(entries, func(entry os.DirEntry) bool {
		return !entry.IsDir() && strings.HasSuffix(entry.Name(), ".go")
	})
}

func commandBinaries(root string, contexts []string) ([]apimanifest.Binary, error) {
	entries, err := os.ReadDir(filepath.Join(root, "cmd"))
	if err != nil {
		return nil, err
	}
	// The declared commands project their single owner-declared help identity and
	// caller classification into the manifest; the rest are named until their
	// owner rolls them in.
	declared := commanddoc.Declared
	binaries := make([]apimanifest.Binary, 0, len(entries))
	for _, entry := range entries {
		if !entry.IsDir() || !holdsGoSource(filepath.Join(root, "cmd", entry.Name())) {
			continue
		}
		name := entry.Name()
		if descriptor, discovered := declared[name]; discovered {
			binary, err := apimanifest.ProjectCommandBinary(apimanifest.CommandDescriptor{
				Name: name, Package: "overgo/cmd/" + name, BuildContexts: slices.Clone(contexts),
				Purpose: descriptor.Command.Purpose, Audience: descriptor.Command.Audience,
				Classification: apimanifest.Classification(descriptor.Classification),
			})
			if err != nil {
				return nil, err
			}
			binaries = append(binaries, binary)
			continue
		}
		binaries = append(binaries, apimanifest.Binary{
			Name:          name,
			Package:       "overgo/cmd/" + name,
			BuildContexts: slices.Clone(contexts),
		})
	}
	sort.Slice(binaries, func(i, j int) bool { return binaries[i].Name < binaries[j].Name })
	return binaries, nil
}

func authorityDigests(root string) ([]apimanifest.Authority, error) {
	authorities := make([]apimanifest.Authority, 0, len(authorityFiles))
	for _, file := range authorityFiles {
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(file.path)))
		if err != nil {
			return nil, fmt.Errorf("api-manifest: authority %s: %w", file.name, err)
		}
		digest := sha256.Sum256(data)
		authorities = append(authorities, apimanifest.Authority{
			Name: file.name, Path: file.path, ContentID: hex.EncodeToString(digest[:]),
		})
	}
	return authorities, nil
}
