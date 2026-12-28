//go:build cudatest

package inference

import (
	"errors"
	"reflect"
	"testing"

	"overgo/internal/cuda/executor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

func TestSelectorKeepsWhatItsConfigNames(t *testing.T) {
	ctx := t.Context()
	cuda := testcheck.Must(executor.New(0))(t)
	defer cuda.Close()
	for _, stored := range []dtype.Type{dtype.F32, dtype.BF16} {
		t.Run(stored.String(), func(t *testing.T) {
			r, host := selectorFixture(t, stored)
			held := heldForTest(r)
			held.cuda = cuda
			selector := fixtureSelector(t, host)
			selected, _, err := r.SelectCache(ctx, host, selector)
			testcheck.NoError(t, err)
			checkSelectedCache(t, r, host, selected)
			device := testcheck.Must(held.uploadDeviceCache(ctx, host))(t)
			defer device.Release()
			device.Selected, device.Logits = 2, []float32{1, 2, 4}
			compacted, _, err := held.selectDeviceCache(ctx, device, selector)
			testcheck.NoError(t, err)
			defer compacted.Release()
			if compacted == device || compacted.Selected != device.Selected || !reflect.DeepEqual(compacted.Logits, device.Logits) {
				t.Fatal("selection lost the pending decode or reused the source cache")
			}
			if original := testcheck.Must(held.downloadDeviceCache(ctx, device))(t); !reflect.DeepEqual(host, original) {
				t.Fatal("selection changed the source device cache")
			}
			testcheck.NoError(t, device.Release())
			got := testcheck.Must(held.downloadDeviceCache(ctx, compacted))(t)
			checkSelectedCache(t, r, host, got)
			r.cellLayers = []bool{true}
			if _, _, err := held.selectDeviceCache(ctx, compacted, selector); !errors.Is(err, errQSAContextShift) {
				t.Fatalf("cell cache selection returned %v", err)
			}
		})
	}
}
