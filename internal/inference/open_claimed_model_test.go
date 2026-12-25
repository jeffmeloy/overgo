//go:build modeltest

package inference

import (
	"crypto/sha256"
	"errors"
	"io"
	"maps"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/cuda/device"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/modeltest"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
)

// residentDigests opens the program and digests every tensor it holds on the
// device, by store; the runner is closed before it returns.
func residentDigests(t *testing.T, loaded modelrecipe.LoadedProgram) map[string][sha256.Size]byte {
	t.Helper()
	runner := testcheck.Must(OpenWithProgram(t.Context(), &loaded, OpenOptions{}))(t)
	defer runner.Close()
	digests := map[string][sha256.Size]byte{}
	for _, info := range runner.file.Tensors {
		value, found := heldForTest(runner).rawWeights.Lookup(info.Name)
		if !found {
			continue
		}
		data := make([]byte, value.Info.Size)
		err := heldForTest(runner).worker.Do(t.Context(), func(state *device.State) error {
			return state.Driver.MemcpyDtoH(data, value.Pointer)
		})
		testcheck.NoError(t, err)
		digests["raw "+info.Name] = sha256.Sum256(data)
	}
	for _, info := range runner.file.Tensors {
		value, found := heldForTest(runner).deviceWeights.Lookup(info.Name)
		if !found {
			continue
		}
		data := make([]byte, value.Size)
		err := heldForTest(runner).worker.Do(t.Context(), func(state *device.State) error {
			return state.Driver.MemcpyDtoH(data, value.Pointer)
		})
		testcheck.NoError(t, err)
		digests["f32 "+info.Name] = sha256.Sum256(data)
	}
	if len(digests) == 0 {
		t.Fatal("the runner holds no tensors on the device")
	}
	return digests
}

// TestOpenWithProgramClaimedLoadMatchesTheVerifiedLoad opens one real model
// twice, once resolved by hashing its file and once from its claimed identity
// proved by the load itself, and finds the same bytes resident. The same model
// with a byte changed after its claim is refused.
func TestOpenWithProgramClaimedLoadMatchesTheVerifiedLoad(t *testing.T) {
	// The smallest registered Qwen2 GGUF, copied first into the private root's models dir so the original is never written.
	original := modeltest.GGUF(t, "qwen2")
	roots, store := overgodbtest.DataRoot(t)
	path := filepath.Join(roots.Models, "model.gguf")
	source, err := os.Open(original)
	testcheck.NoError(t, err)
	copied := testcheck.Must(os.Create(path))(t)
	_, copyErr := io.Copy(copied, source)
	testcheck.NoError(t, errors.Join(copyErr, source.Close(), copied.Close()))

	err = servingtest.PublishActiveGGUFWithPolicy(
		t.Context(), store, path, recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyHybridNative,
	)
	testcheck.NoError(t, err)
	inventory := testcheck.Must(modelartifact.FromGGUFPath(t.Context(), path, nil))(t)
	remembered := modelartifact.Claimer(func(candidate string) (artifact.ID, uint64, bool) {
		for index, component := range inventory.Components {
			if inventory.Locations[index].Value == candidate {
				return component.ID, component.Size, true
			}
		}
		return artifact.ID{}, 0, false
	})

	verified := testcheck.Must(modelrecipe.ResolveActiveGGUF(t.Context(), store, path, nil))(t)
	want := residentDigests(t, verified)
	claimed := testcheck.Must(modelrecipe.ResolveClaimedGGUF(t.Context(), store, path, nil, remembered))(t)
	if got := residentDigests(t, claimed); !maps.Equal(got, want) {
		t.Fatalf("the claimed load holds %d tensors that differ from the verified load's %d", len(got), len(want))
	}

	claimed = testcheck.Must(modelrecipe.ResolveClaimedGGUF(t.Context(), store, path, nil, remembered))(t)
	file := testcheck.Must(os.OpenFile(path, os.O_RDWR, 0))(t)
	info := testcheck.Must(file.Stat())(t)
	last := make([]byte, 1)
	if _, err := file.ReadAt(last, info.Size()-1); err != nil {
		t.Fatal(err)
	}
	last[0] ^= 0x01
	if _, err := file.WriteAt(last, info.Size()-1); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, file.Close())
	runner, err := OpenWithProgram(t.Context(), &claimed, OpenOptions{})
	if runner != nil {
		_ = runner.Close()
	}
	if !errors.Is(err, artifact.ErrContentMismatch) || runner != nil {
		t.Fatalf("open of a model changed after its claim = %v, want a content mismatch and no runner", err)
	}
}
