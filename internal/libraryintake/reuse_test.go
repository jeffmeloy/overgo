package libraryintake

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/latentimage"
	"overgo/internal/mediacapability"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestDeterministicImportAcrossFamilies(t *testing.T) {
	t.Parallel()
	for _, family := range []string{"moss", "krea", "gguf"} {
		t.Run(family, func(t *testing.T) {
			t.Parallel()
			roots, store := overgodbtest.DataRoot(t)
			storeRoot := roots.Store
			var root string
			switch family {
			case "moss":
				extracted := testutil.ExtractTarGzip(t, testcheck.FixturePath(t, "fixtures/moss/generator-compact.tar.gz"), "150c4263057d72476ef4399a442c2b7dbadcb955670232fc2ea869c71f07c5db")
				root = filepath.Join(roots.Models, "moss")
				testcheck.NoError(t, os.CopyFS(root, os.DirFS(extracted)))
			case "krea":
				root = filepath.Join(roots.Models, "krea")
				testcheck.NoError(t, os.MkdirAll(root, 0o700))
				testutil.WriteImageInventoryFixture(t, root)
			case "gguf":
				src := testutil.HermeticLlamaGGUF(t, 16)
				root = filepath.Join(roots.Models, filepath.Base(src))
				testcheck.NoError(t, os.WriteFile(root, testcheck.Must(os.ReadFile(src))(t), 0o600))
			}
			inspection := testcheck.Must(modelintake.InspectImport(t.Context(), root, ""))(t)
			defer func() {
				if store != nil {
					store.Close()
				}
			}()
			if _, err := modelrecipetest.PublishArchitectureProfileCatalog(t.Context(), store); err != nil {
				t.Fatal(err)
			}
			if family == "krea" {
				data := testcheck.Must(os.ReadFile(filepath.Join(root, "tokenizer", "tokenizer_config.json")))(t)
				id := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, data))(t)
				prior := artifact.Content{Descriptor: artifact.Descriptor{ID: id, Size: uint64(len(data)), MediaType: artifact.JSONMediaType}, Data: data}
				if _, err := store.Commit(t.Context(), artifact.Batch{Key: "legacy-krea-config", Contents: []artifact.Content{prior}}); err != nil {
					t.Fatal(err)
				}
			}
			before, sequence := store.Head()
			ctx, cancel := context.WithCancel(t.Context())
			cancel()
			if _, err := Register(ctx, store, root, ""); !errors.Is(err, context.Canceled) {
				t.Fatal("cancelled import", err)
			}
			if after, next := store.Head(); after != before || next != sequence {
				t.Fatal("cancelled import published")
			}
			testcheck.NoError(t, modelintake.RegisterImport(t.Context(), store, inspection))
			receipt := testcheck.Must(Register(t.Context(), store, root, ""))(t)
			if receipt["model"] != inspection.Inventory.Manifest.ID {
				t.Fatalf("Library and inspection disagree: %v != %s", receipt["model"], inspection.Inventory.Manifest.ID)
			}
			id, ok := receipt["recipe"].(artifact.ID)
			if !ok {
				t.Fatal("missing recipe", receipt)
			}
			status, found, err := modelrecipe.Status(t.Context(), store, id)
			if err != nil || !found || status != recipe.StatusCandidate {
				t.Fatal("import granted activation or omitted candidate", status, err)
			}
			if family != "gguf" {
				profile := testcheck.Must(latentimage.ResolveProfile(root))(t)
				if (profile.Rotary != nil) != (family == "moss") {
					t.Fatal("image architectures conflated")
				}
				model, definition, err := mediacapability.Prepare(t.Context(), store, root, recipe.TaskImageGen, mediacapability.Catalog()[recipe.TaskImageGen])
				if err != nil || model != receipt["model"] || definition.ID != id {
					t.Fatal("shared preparation disagrees", err)
				}
				program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
				if _, err := modelrecipe.CompileCandidateExecution(t.Context(), store, program); err != nil {
					t.Fatal("candidate cannot bind execution", err)
				}
			}
			before, sequence = store.Head()
			testcheck.NoError(t, store.Close())
			store = nil
			store = testcheck.Must(overgodb.Create(storeRoot))(t)
			repeated, err := Register(t.Context(), store, root, "")
			if err != nil || repeated["model"] != receipt["model"] || repeated["recipe"] != id {
				t.Fatal("restart changed identity", repeated, err)
			}
			if after, next := store.Head(); after != before || next != sequence {
				t.Fatal("restart duplicated registration")
			}
			relocated := filepath.Join(roots.Models, "relocated-source")
			if family == "gguf" {
				data := testcheck.Must(os.ReadFile(root))(t)
				relocated += ".gguf"
				testcheck.NoError(t, os.WriteFile(relocated, data, 0600))
			} else if err := os.CopyFS(relocated, os.DirFS(root)); err != nil {
				t.Fatal(err)
			}
			moved := testcheck.Must(modelintake.InspectImport(t.Context(), relocated, ""))(t)
			if !bytes.Equal(moved.Content.Data, inspection.Content.Data) {
				t.Fatal("relocation changed canonical description")
			}
			repeated, err = Register(t.Context(), store, relocated, "")
			if err != nil || repeated["model"] != receipt["model"] || repeated["recipe"] != id {
				t.Fatal("relocation changed candidate", repeated, err)
			}
			before, sequence = store.Head()
			if _, err := Register(t.Context(), store, relocated, ""); err != nil {
				t.Fatal(err)
			}
			if after, next := store.Head(); after != before || next != sequence {
				t.Fatal("relocated retry changed journal")
			}
			weight := root
			if family != "gguf" {
				weight = filepath.Join(root, "vae", "diffusion_pytorch_model.safetensors")
			}
			original := testcheck.Must(os.ReadFile(weight))(t)
			testcheck.NoError(t, os.WriteFile(weight, []byte("corrupt"), 0600))
			if _, err := Register(t.Context(), store, root, ""); err == nil {
				t.Fatal("corrupt source registered")
			}
			if after, next := store.Head(); after != before || next != sequence {
				t.Fatal("corruption changed prior candidate")
			}
			testcheck.NoError(t, os.WriteFile(weight, original, 0600))
			if _, err := Register(t.Context(), store, root, ""); err != nil {
				t.Fatal("restored source cannot resume", err)
			}
			if after, next := store.Head(); after != before || next != sequence {
				t.Fatal("restored retry changed journal")
			}
		})
	}
}
