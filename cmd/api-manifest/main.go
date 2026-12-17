// api-manifest compiles commands, routes, document contracts, protocols and
// authority digests into docs/api_manifest.json. -check verifies its identity.
package main

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/apimanifest"
	"overgo/internal/clioptions"
	"overgo/internal/commanddoc"
	"overgo/internal/compatibility"
	"overgo/internal/gosource"
	"overgo/internal/gosyntax"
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
	claims := flag.Bool("claims", false, "also check or write the compatibility matrices")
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
	if *claims {
		if err := compatibility.Matrices(os.Stdout, ".", *update); err != nil {
			return err
		}
	}
	manifestPath := filepath.FromSlash(manifestJSONPath)
	if *check {
		previous, err := os.ReadFile(manifestPath)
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
			changes, err := apimanifest.Compare(parsed, manifest)
			if err != nil {
				return fmt.Errorf("api-manifest: %s is stale and undiffable (%v); regenerate with -update", manifestJSONPath, err)
			}
			for _, c := range changes {
				fmt.Printf("api-manifest: changed %s %s %s\n", c.Class, c.Kind, c.Key)
			}
			return fmt.Errorf("api-manifest: %s is stale (have %s want %s, %d change(s)); regenerate with -update",
				manifestJSONPath, parsed.ID, manifest.ID, len(changes))
		}
	} else if written, err := writeChanged(manifestPath, content.Data); err != nil {
		return err
	} else if written {
		fmt.Printf("wrote %s (%s)\n", manifestJSONPath, manifest.ID)
		return nil
	}
	fmt.Printf("api-manifest: current at %s\n", manifest.ID)
	return nil
}

// writeChanged writes data to the file unless the file already holds it,
// and reports whether it wrote: rewriting the same bytes moves the file's
// time, and go test reruns every suite that reads it.
func writeChanged(file string, data []byte) (bool, error) {
	switch previous, err := os.ReadFile(file); {
	case errors.Is(err, fs.ErrNotExist):
	case err != nil:
		return false, err
	case bytes.Equal(previous, data):
		return false, nil
	}
	return true, clioptions.WriteOutputFile(file, data)
}

// supportedContexts are the target platforms overgo commands build for,
// independent of the host OS that regenerates docs/api_manifest.json (SQA-541).
var supportedContexts = []apimanifest.BuildContext{
	{ID: "linux/amd64", GOOS: "linux", GOARCH: "amd64"},
}

func compile(root string) (apimanifest.Manifest, error) {
	snapshot, err := gosyntax.DiscoverGo(root, "cmd", "internal")
	if err != nil {
		return apimanifest.Manifest{}, err
	}
	selections := make([]gosource.BuildSelection, len(supportedContexts))
	contextIDs := make([]string, len(supportedContexts))
	for i, target := range supportedContexts {
		if selections[i], err = gosource.TargetBuildSelection(root, target.GOOS, target.GOARCH, "./cmd/...", "./internal/..."); err != nil {
			return apimanifest.Manifest{}, err
		}
		contextIDs[i] = target.ID
	}
	declarations, err := apimanifest.DocumentDeclarations(snapshot, selections)
	if err != nil {
		return apimanifest.Manifest{}, err
	}
	binaries, err := commandBinaries(root, contextIDs)
	if err != nil {
		return apimanifest.Manifest{}, err
	}
	authorities, err := authorityDigests(root)
	if err != nil {
		return apimanifest.Manifest{}, err
	}
	documents := compileDocuments(declarations)
	var protocols []apimanifest.Protocol
	for _, d := range documents {
		if d.Schema == "overgo/agent-tool-manual/v1" {
			protocols = append(protocols, apimanifest.Protocol{
				Name: "agent-tool-manuals", Owner: d.Owner, Transport: "utcp-native",
				Contracts: []apimanifest.ContractRef{{Kind: d.Kind, MediaType: d.MediaType, Schema: d.Schema}},
			})
		}
	}
	return apimanifest.New(apimanifest.Manifest{
		Version:       1,
		BuildContexts: slices.Clone(supportedContexts), Binaries: binaries,
		Routes: apimanifest.Routes(), Documents: documents,
		Protocols: protocols, Authorities: authorities,
	})
}

// Project source declarations here; the manifest owner validates every contract.
func compileDocuments(declarations []apimanifest.DocumentDeclaration) []apimanifest.Document {
	documents := make([]apimanifest.Document, len(declarations))
	for i, d := range declarations {
		documents[i] = apimanifest.Document{
			Name: d.Name, Owner: d.Owner, VersionOwner: d.VersionOwner,
			Source: d.Source, SourceIdentity: d.SourceIdentity,
			Kind: d.Kind, MediaType: d.MediaType, Schema: d.Schema,
			BuildContexts: slices.Clone(d.BuildContexts),
		}
	}
	return documents
}

func commandBinaries(root string, contexts []string) ([]apimanifest.Binary, error) {
	entries, err := os.ReadDir(filepath.Join(root, "cmd"))
	if err != nil {
		return nil, err
	}
	// The declared commands project their single owner-declared help identity and
	// caller classification into the manifest; the rest are named until their
	// owner rolls them in.
	var binaries []apimanifest.Binary
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		files, err := os.ReadDir(filepath.Join(root, "cmd", entry.Name()))
		if err != nil || !slices.ContainsFunc(files, func(f os.DirEntry) bool { return !f.IsDir() && strings.HasSuffix(f.Name(), ".go") }) {
			continue
		}
		name := entry.Name()
		binary := apimanifest.Binary{Name: name, Package: "overgo/cmd/" + name, BuildContexts: slices.Clone(contexts)}
		if d, ok := commanddoc.Declared()[name]; ok {
			if binary, err = apimanifest.ProjectCommandBinary(apimanifest.CommandDescriptor{
				Name: name, Package: binary.Package, BuildContexts: binary.BuildContexts,
				Purpose: d.Command.Purpose, Audience: d.Command.Audience,
				Classification: apimanifest.Classification(d.Classification),
			}); err != nil {
				return nil, err
			}
		}
		binaries = append(binaries, binary)
	}
	slices.SortFunc(binaries, func(a, b apimanifest.Binary) int { return cmp.Compare(a.Name, b.Name) })
	return binaries, nil
}

func authorityDigests(root string) ([]apimanifest.Authority, error) {
	authorities := make([]apimanifest.Authority, len(authorityFiles))
	for i, file := range authorityFiles {
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(file.path)))
		if err != nil {
			return nil, fmt.Errorf("api-manifest: authority %s: %w", file.name, err)
		}
		digest := sha256.Sum256(data)
		authorities[i] = apimanifest.Authority{Name: file.name, Path: file.path, ContentID: hex.EncodeToString(digest[:])}
	}
	return authorities, nil
}
