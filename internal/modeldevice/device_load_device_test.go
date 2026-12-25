//go:build cudatest

package modeldevice

import (
	"errors"
	"math/rand/v2"
	"testing"

	"overgo/internal/testcheck"
)

// TestLoaderUploadsFileBytesToTheDevice loads a fixture through the real
// driver and finds on the device the bytes the file holds.
func TestLoaderUploadsFileBytesToTheDevice(t *testing.T) {
	source := mixedFixture(t, rand.New(rand.NewPCG(31, 32)))
	loaded := newDeviceStores(t)
	file := source.parse(t)
	loader := NewLoader(file)
	source.route(loader, loaded.stores, file)
	testcheck.NoError(t, loader.Load(t.Context()))
	if routed := source.check(t, file, loaded.stores, loaded.download); routed != loaded.loaded() {
		t.Fatalf("stores hold %d tensors, want the %d routed", loaded.loaded(), routed)
	}
	testcheck.NoError(t, errors.Join(loaded.raw.Close(), loaded.f32.Close(), loaded.bf16.Close()))
	if got := loaded.currentBytes(t); got != 0 {
		t.Fatalf("after closing the stores the ledger holds %d bytes", got)
	}
}
