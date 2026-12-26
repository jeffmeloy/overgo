package modelartifact

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/gguf"
	"overgo/internal/hfrepo"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

const (
	fixtureTensorName = "weight"
	fixtureConfig     = `{"model_type":"fixture"}`
	fixtureTokenizer  = `{"version":"1.0"}`
)

func TestGGUFInventoryUsesPhysicalContent(t *testing.T) {
	path := filepath.Join(t.TempDir(), "fixture.gguf")
	file, err := os.Create(path)
	testcheck.NoError(t, err)
	err = gguf.Write(file, nil, []gguf.TensorData{{
		Name: fixtureTensorName, Shape: []uint64{1}, Type: gguf.DTypeF32,
		Data: bytes.NewReader(make([]byte, 4)),
	}}, gguf.WriteOptions{})
	closeErr := file.Close()
	testcheck.NoError(t, err)
	if closeErr != nil {
		t.Fatal(closeErr)
	}
	opened := testcheck.Must(gguf.Open(path))(t)
	defer opened.Close()
	inventory := testcheck.Must(FromGGUFContext(t.Context(), opened, artifact.KindModel))(t)
	if len(inventory.Components) != 1 || len(inventory.Manifest.Components) != 1 ||
		inventory.Manifest.Components[0].Role != artifact.ComponentWeights {
		t.Fatalf("inventory = %+v", inventory)
	}
	if inventory.Locations[0].Value != path {
		t.Fatalf("component location = %q, want %q", inventory.Locations[0].Value, path)
	}
	tensor, ok := inventory.TensorInventory.Tensor(fixtureTensorName)
	if !ok || tensor.Storage != "f32" || tensor.Bytes != 4 || !slices.Equal(tensor.Shape, []uint64{1}) {
		t.Fatalf("tensor fact = (%+v, %v)", tensor, ok)
	}
}

func TestHFInventoryIsRelocationStable(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	first := writeHFRepositoryIn(t, filepath.Join(roots.Models, "first"))
	second := writeHFRepositoryIn(t, filepath.Join(roots.Models, "second"))
	firstRepository := testcheck.Must(hfrepo.Open(first))(t)
	defer firstRepository.Close()
	secondRepository := testcheck.Must(hfrepo.Open(second))(t)
	defer secondRepository.Close()
	firstInventory := testcheck.Must(FromHFRepository(firstRepository))(t)
	secondInventory := testcheck.Must(FromHFRepository(secondRepository))(t)
	if firstInventory.Manifest.ID != secondInventory.Manifest.ID {
		t.Fatalf("relocated identities differ: %s != %s", firstInventory.Manifest.ID, secondInventory.Manifest.ID)
	}
	if firstInventory.TensorInventory.ID != secondInventory.TensorInventory.ID {
		t.Fatalf("relocated tensor inventories differ: %s != %s", firstInventory.TensorInventory.ID, secondInventory.TensorInventory.ID)
	}
	if len(firstInventory.Components) != 3 || len(firstInventory.Locations) != 4 {
		t.Fatalf("components/locations = %d/%d", len(firstInventory.Components), len(firstInventory.Locations))
	}
	batch := testcheck.Must(firstInventory.Batch("fixture/hf/import"))(t)
	if len(batch.Manifests) != 1 || len(batch.Contents) != 1 || len(batch.Lineage) != 1 ||
		len(batch.Locations) != len(firstInventory.Locations) {
		t.Fatalf("batch = %+v", batch)
	}
	if _, err := artifact.CommitBatch(t.Context(), store, batch); err != nil {
		t.Fatal(err)
	}
	loaded, ok, err := LoadTensorInventory(t.Context(), store, firstInventory.Manifest.ID)
	if err != nil || !ok || loaded.ID != firstInventory.TensorInventory.ID {
		t.Fatalf("stored tensor inventory = (%s, %v, %v)", loaded.ID, ok, err)
	}
}

func TestHFShardedInventoryUsesOrderedLogicalSlots(t *testing.T) {
	directory := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "config.json"), []byte(fixtureConfig), 0o600))
	shards := []string{"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
	writeSafetensor(t, filepath.Join(directory, shards[0]), "first")
	writeSafetensor(t, filepath.Join(directory, shards[1]), "second")
	index := testcheck.Must(json.Marshal(map[string]any{
		"weight_map": map[string]string{"first": shards[0], "second": shards[1]},
	}))(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "model.safetensors.index.json"), index, 0o600))
	repository := testcheck.Must(hfrepo.Open(directory))(t)
	defer repository.Close()
	inventory := testcheck.Must(FromHFRepository(repository))(t)
	var weights []artifact.Component
	for _, component := range inventory.Manifest.Components {
		if component.Role == artifact.ComponentWeightsShard {
			weights = append(weights, component)
		}
	}
	if len(weights) != len(shards) || weights[0].Name != "weights/00001" || weights[1].Name != "weights/00002" {
		t.Fatalf("weight components = %+v", weights)
	}
}

func writeHFRepositoryIn(t *testing.T, directory string) string {
	t.Helper()
	testcheck.NoError(t, os.MkdirAll(directory, 0o700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "config.json"), []byte(fixtureConfig), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "tokenizer.json"), []byte(fixtureTokenizer), 0o600))
	writeSafetensor(t, filepath.Join(directory, "model.safetensors"), fixtureTensorName)
	return directory
}

func writeSafetensor(t *testing.T, path, name string) {
	t.Helper()
	header := fmt.Sprintf(`{"%s":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}`, name)
	data := make([]byte, 8, 8+len(header)+1)
	binary.LittleEndian.PutUint64(data, uint64(len(header)))
	data = append(data, header...)
	data = append(data, 1)
	testcheck.NoError(t, os.WriteFile(path, data, 0o600))
}

// writeGGUFFixture writes a one-file model and returns its path.
func writeGGUFFixture(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "fixture.gguf")
	err := gguf.WriteFileExclusive(path, nil, []gguf.TensorData{{
		Name: fixtureTensorName, Shape: []uint64{1}, Type: gguf.DTypeF32,
		Data: bytes.NewReader(make([]byte, 4)),
	}}, gguf.WriteOptions{})
	testcheck.NoError(t, err)
	return path
}

// writeSplitGGUFFixture writes a model of four tensors as two split files and
// returns the path of the first.
func writeSplitGGUFFixture(t *testing.T) string {
	t.Helper()
	var whole bytes.Buffer
	var tensors []gguf.TensorData
	for index := range 4 {
		tensors = append(tensors, gguf.TensorData{
			Name: fmt.Sprintf("weight.%d", index), Shape: []uint64{4}, Type: gguf.DTypeF32,
			Data: bytes.NewReader(bytes.Repeat([]byte{byte(index + 1)}, 16)),
		})
	}
	testcheck.NoError(t, gguf.Write(&whole, nil, tensors, gguf.WriteOptions{}))
	source, err := gguf.Parse(bytes.NewReader(whole.Bytes()), uint64(whole.Len()), gguf.DefaultOptions())
	testcheck.NoError(t, err)
	prefix := filepath.Join(t.TempDir(), "split")
	name := func(index, count uint16) string { return fmt.Sprintf("%s-%05d-of-%05d.gguf", prefix, index+1, count) }
	err = source.WriteSplit(func(index, count uint16) (io.WriteCloser, error) {
		return os.Create(name(index, count))
	}, gguf.SplitOptions{MaxTensors: 2})
	testcheck.NoError(t, err)
	return name(0, 2)
}

// TestFromGGUFClaimedTakesFreshClaimsWithoutReadingTheFile holds the claimed
// inventory to the hashed one when the claim is true, and shows the bytes were
// not read by giving it a claim they do not carry: the identity follows the
// claim. A claim of the wrong size or the wrong kind is refused, and its
// shard hashed.
func TestFromGGUFClaimedTakesFreshClaimsWithoutReadingTheFile(t *testing.T) {
	for name, path := range map[string]string{"single": writeGGUFFixture(t), "split": writeSplitGGUFFixture(t)} {
		t.Run(name, func(t *testing.T) {
			file := testcheck.Must(gguf.Open(path))(t)
			defer file.Close()
			hashed := testcheck.Must(FromGGUFContext(t.Context(), file, artifact.KindModel))(t)
			truth := map[string]artifact.Descriptor{}
			for index, location := range hashed.Locations[:len(hashed.Components)] {
				truth[location.Value] = hashed.Components[index]
			}
			claimerFor := func(change func(path string, descriptor artifact.Descriptor) (artifact.Descriptor, bool)) Claimer {
				return func(path string) (artifact.ID, uint64, bool) {
					descriptor, claimed := change(path, truth[path])
					return descriptor.ID, descriptor.Size, claimed
				}
			}
			same := func(_ string, descriptor artifact.Descriptor) (artifact.Descriptor, bool) { return descriptor, true }

			inventory, read, err := FromGGUFClaimed(file, artifact.KindModel, claimerFor(same))
			testcheck.NoError(t, err)
			if read || inventory.Manifest.ID != hashed.Manifest.ID || !slices.Equal(inventory.Claims, hashed.Claims) ||
				!slices.Equal(inventory.Components, hashed.Components) || !slices.Equal(inventory.Locations, hashed.Locations) {
				t.Fatalf("claimed inventory differs from the hashed one: %+v vs %+v", inventory, hashed)
			}
			for index, component := range hashed.Components {
				if claim := inventory.Claims[index]; claim.ID != component.ID || claim.Size != component.Size {
					t.Fatalf("claim %d = %+v, want %+v", index, claim, component)
				}
			}

			invented, _ := artifact.IdentifyBytes(artifact.KindTensorSet, []byte("not these bytes"))
			followed, read, err := FromGGUFClaimed(file, artifact.KindModel, claimerFor(
				func(_ string, descriptor artifact.Descriptor) (artifact.Descriptor, bool) {
					descriptor.ID = invented
					return descriptor, true
				}))
			if err != nil || read || followed.Manifest.ID == hashed.Manifest.ID || followed.Claims[0].ID != invented {
				t.Fatalf("an invented claim was not followed: manifest %s, claims %v, err %v", followed.Manifest.ID, followed.Claims, err)
			}

			// A claim for the first shard only: the others are hashed, and every
			// shard's identity is returned with the version it was named under.
			partial, read, err := FromGGUFClaimed(file, artifact.KindModel, claimerFor(
				func(candidate string, descriptor artifact.Descriptor) (artifact.Descriptor, bool) {
					return descriptor, candidate == hashed.Locations[0].Value
				}))
			if err != nil || read != (len(hashed.Components) > 1) || partial.Manifest.ID != hashed.Manifest.ID || !slices.Equal(partial.Claims, hashed.Claims) {
				t.Fatalf("partial claim: claims %v, manifest %s, err %v", partial.Claims, partial.Manifest.ID, err)
			}

			model, _ := artifact.IdentifyBytes(artifact.KindModel, []byte("kind"))
			refused := map[string]Claimer{
				"nil claimer": nil,
				"unclaimed":   claimerFor(func(string, artifact.Descriptor) (artifact.Descriptor, bool) { return artifact.Descriptor{}, false }),
				"wrong size": claimerFor(func(_ string, descriptor artifact.Descriptor) (artifact.Descriptor, bool) {
					descriptor.Size++
					return descriptor, true
				}),
				"wrong kind": claimerFor(func(_ string, descriptor artifact.Descriptor) (artifact.Descriptor, bool) {
					descriptor.ID = model
					return descriptor, true
				}),
			}
			for label, claimer := range refused {
				inventory, read, err := FromGGUFClaimed(file, artifact.KindModel, claimer)
				if err != nil || !read || inventory.Manifest.ID != hashed.Manifest.ID {
					t.Fatalf("%s: hashed %t, manifest %s, err %v; want the hashed inventory", label, read, inventory.Manifest.ID, err)
				}
			}
		})
	}
}

// TestVerifyClaimsHashesOnlyMovedShards leaves a shard that stands at the
// version it was named under unread, and hashes one that moved: a shard linked
// to since holds its bytes, and one whose bytes changed is refused. A caller
// that has stopped stops the hash of a shard and of the inventory of its path.
func TestVerifyClaimsHashesOnlyMovedShards(t *testing.T) {
	path := writeSplitGGUFFixture(t)
	file := testcheck.Must(gguf.Open(path))(t)
	defer file.Close()
	was := testcheck.Must(FromGGUFContext(t.Context(), file, artifact.KindModel))(t)
	claims := was.Claims
	stopped, stop := context.WithCancel(t.Context())
	stop()
	// A stopped caller would hear of any read.
	testcheck.NoError(t, VerifyClaims(stopped, file, claims))
	if _, err := FromGGUFPath(stopped, path, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("inventoried the path for a stopped caller: %v", err)
	}
	second := file.SourcePaths()[1]
	testcheck.NoError(t, os.Link(second, second+".link"))
	if err := VerifyClaims(stopped, file, claims); !errors.Is(err, context.Canceled) {
		t.Fatalf("verified a moved shard for a stopped caller: %v", err)
	}
	testcheck.NoError(t, VerifyClaims(t.Context(), file, claims))
	data := testcheck.Must(os.ReadFile(second))(t)
	data[len(data)-1] ^= 1
	testcheck.NoError(t, os.WriteFile(second, data, 0o600))
	if err := VerifyClaims(t.Context(), file, claims); !errors.Is(err, artifact.ErrContentMismatch) {
		t.Fatalf("verified claims for a changed file: %v", err)
	}
	// The earlier inventory does not claim the bytes it never saw.
	if now := testcheck.Must(FromGGUFContext(t.Context(), file, artifact.KindModel, was.Claim))(t); now.Manifest.ID == was.Manifest.ID {
		t.Fatal("a changed file kept the identity of its earlier bytes")
	}
}
