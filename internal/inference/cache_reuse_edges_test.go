package inference

import (
	"testing"

	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
)

// TestEffectiveCachePositionEdges pins the position semantics prompt reuse
// and context shifting share: a nil cache holds no position, a v1 in-memory
// cache with a zero position field is append-only and reads its token
// count, and an explicit position wins over the token count.
func TestEffectiveCachePositionEdges(t *testing.T) {
	if position := effectiveCachePosition(nil); position != 0 {
		t.Fatalf("nil cache position = %d, want 0", position)
	}
	appendOnly := &KVCache{Tokens: 7}
	if position := effectiveCachePosition(appendOnly); position != 7 {
		t.Fatalf("append-only position = %d, want token count 7", position)
	}
	shifted := &KVCache{Tokens: 7, Position: 12}
	if position := effectiveCachePosition(shifted); position != 12 {
		t.Fatalf("explicit position = %d, want 12", position)
	}
}

// TestStateValuesAreCheckedByTheReference holds the cache-state check to the reference's one check of a value's data
// against its shape (reference.BorrowedValue): a layer state whose data length disagrees with its shape is refused with
// the reference's own error, both counts named, and a consistent one is admitted.
func TestStateValuesAreCheckedByTheReference(t *testing.T) {
	shape := tensor.MustShape(2, 3)
	consistent := reference.Value{Shape: shape, Data: make([]float32, 6)}
	mismatched := reference.Value{Shape: shape, Data: make([]float32, 5)}
	_, want := reference.BorrowedValue(mismatched.Shape, mismatched.Data)
	if want == nil {
		t.Fatal("the reference admitted 5 values for a shape of 6")
	}
	state := func(value reference.Value) LayerState { return LayerState{Mode: model.CacheStateFixed, Value: value} }
	if err := validateLayerState("conv", state(consistent), 0); err != nil {
		t.Fatalf("a consistent layer state = %v, want it admitted", err)
	}
	if err := validateLayerState("conv", state(mismatched), 0); err == nil || err.Error() != want.Error() {
		t.Fatalf("a layer state of 5 values for a shape of 6 = %v, want the reference's %q", err, want)
	}
}

// TestOwnsDevicePromptCache pins device-cache ownership resolution: nil
// caches are never owned, a registered device cache is, and a foreign
// device cache is not -- the trim and shift paths rely on this to refuse
// operating on caches the runner does not hold.
func TestOwnsDevicePromptCache(t *testing.T) {
	runner := &Runner{}
	if heldForTest(runner).ownsDevicePromptCache(nil) {
		t.Fatal("nil device cache owned")
	}
	owned := &deviceKVCache{}
	heldForTest(runner).promptCaches = append(heldForTest(runner).promptCaches, &cachedPrompt{Device: owned})
	if !heldForTest(runner).ownsDevicePromptCache(owned) {
		t.Fatal("registered device cache not owned")
	}
	if heldForTest(runner).ownsDevicePromptCache(&deviceKVCache{}) {
		t.Fatal("foreign device cache owned")
	}
}
