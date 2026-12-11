package apimanifest

import (
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/gosource"
	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

func TestDocumentDeclarationsResolvePackageConstantsAndContexts(t *testing.T) {
	root := t.TempDir()
	files := map[string]string{
		"internal/artifact/artifact.go": `package artifact
type Kind uint8
const (
	KindInvalid Kind = iota
	KindModel
	KindTensorSet
	KindTokenizer
	KindProjector
	KindAdapter
	KindDataset
	KindDatasetShard
	KindCheckpoint
	KindRecipe
	KindOutput
)
const JSONMediaType = "application/json"
type DocumentContract struct { Kind Kind; MediaType, Schema string }
type DocumentCodec[T any] struct { Contract DocumentContract }
func JSONDocumentCodec[T any](string, Kind, string, string, ...any) DocumentCodec[T] { return DocumentCodec[T]{} }
`,
		"internal/example/contracts.go": `package example
import (
	"sync"

	"overgo/internal/artifact"
)
const outputSchema = "overgo/example/" + "v1"
var outputContract = artifact.DocumentContract{
	Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: outputSchema,
}
var resultCodec = artifact.JSONDocumentCodec[struct{}](
	"result", artifact.KindOutput, artifact.JSONMediaType, "overgo/result/v1",
)
var directCodec = artifact.DocumentCodec[struct{}]{Contract: outputContract}
var lazyCodec = sync.OnceValue(func() artifact.DocumentCodec[struct{}] {
	return artifact.JSONDocumentCodec[struct{}]("lazy", artifact.KindOutput, artifact.JSONMediaType, "overgo/lazy/v1")
})
`,
	}
	var paths []string
	for name, content := range files {
		writeGeneratorFixture(t, root, name, content)
		paths = append(paths, name)
	}
	snapshot := testcheck.Must(gosyntax.LoadGo(root, paths))(t)
	selection := gosource.BuildSelection{
		Context: "linux/amd64", Root: root, Files: map[string]bool{}, Packages: map[string]string{},
	}
	for _, name := range paths {
		selection.Files[name] = true
		selection.Packages[name] = "overgo/" + name[:len(name)-len("/artifact.go")]
	}
	selection.Packages["internal/example/contracts.go"] = "overgo/internal/example"
	declarations := testcheck.Must(DocumentDeclarations(snapshot, []gosource.BuildSelection{selection}))(t)
	if len(declarations) != 3 {
		t.Fatalf("document declarations = %+v", declarations)
	}
	// A codec made at its first use (sync.OnceValue) is declared as one made as its package starts.
	if lazy := declarations[0]; lazy.Owner != "overgo/internal/example.lazyCodec" || lazy.Name != "lazy" || lazy.Schema != "overgo/lazy/v1" {
		t.Fatalf("lazy declaration = %+v", lazy)
	}
	first := declarations[1]
	if first.Kind != artifact.KindOutput || first.MediaType != artifact.JSONMediaType || first.Schema != outputSchemaFixture || len(first.BuildContexts) != 1 {
		t.Fatalf("first declaration = %+v", first)
	}
}

const outputSchemaFixture = "overgo/example/v1"

func TestDocumentDeclarationsRejectDynamicCodecContracts(t *testing.T) {
	root := t.TempDir()
	name := "internal/example/contracts.go"
	writeGeneratorFixture(t, root, name, `package example
import "overgo/internal/artifact"
func schema() string { return "overgo/example/v1" }
var codec = artifact.JSONDocumentCodec[struct{}]("result", artifact.KindOutput, artifact.JSONMediaType, schema())
`)
	snapshot := testcheck.Must(gosyntax.LoadGo(root, []string{name}))(t)
	selection := gosource.BuildSelection{
		Context: "linux/amd64", Files: map[string]bool{name: true},
		Packages: map[string]string{name: "overgo/internal/example"},
	}
	if _, err := DocumentDeclarations(snapshot, []gosource.BuildSelection{selection}); err == nil {
		t.Fatal("dynamic codec contract accepted")
	}
}

func writeGeneratorFixture(t *testing.T, root, name, content string) {
	t.Helper()
	testcheck.WriteTextFile(t, root, name, content, 0o600)
}
