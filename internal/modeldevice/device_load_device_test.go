//go:build cudatest

package modeldevice

import (
	"errors"
	"math/rand/v2"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// TestLoaderUploadsVerifiedBytesToTheDevice loads a fixture through the real
// driver with its claim, and finds on the device the bytes the file holds; the
// same file changed after its claim is refused, with the driver's own ledger
// back at what it was before the pass.
func TestLoaderUploadsVerifiedBytesToTheDevice(t *testing.T) {
	requireIntegration(t)
	random := rand.New(rand.NewPCG(31, 32))
	source := mixedFixture(t, random)
	claim := []artifact.ID{identity(t, source.data)}

	refused := newDeviceStores(t)
	baseline := refused.currentBytes(t)
	altered := fixture{data: slices.Clone(source.data), tensors: source.tensors, payloads: source.payloads}
	parsed := altered.parse(t)
	altered.data[len(altered.data)/2] ^= 0x20
	loader := NewLoader(parsed)
	altered.route(loader, refused.stores, parsed)
	if err := loader.Load(t.Context(), claim); !errors.Is(err, artifact.ErrContentMismatch) {
		t.Fatalf("load of changed bytes = %v, want a content mismatch", err)
	}
	if got := refused.currentBytes(t); got != baseline || refused.loaded() != 0 {
		t.Fatalf("after the refusal the ledger holds %d bytes (was %d) and %d tensors are stored", got, baseline, refused.loaded())
	}
	testcheck.NoError(t, refused.worker.Close())

	loaded := newDeviceStores(t)
	file := source.parse(t)
	loader = NewLoader(file)
	source.route(loader, loaded.stores, file)
	testcheck.NoError(t, loader.Load(t.Context(), claim))
	if routed := source.check(t, file, loaded.stores, loaded.download); routed != loaded.loaded() {
		t.Fatalf("stores hold %d tensors, want the %d routed", loaded.loaded(), routed)
	}
	testcheck.NoError(t, errors.Join(loaded.raw.Close(), loaded.f32.Close(), loaded.bf16.Close()))
	if got := loaded.currentBytes(t); got != 0 {
		t.Fatalf("after closing the stores the ledger holds %d bytes", got)
	}
}
