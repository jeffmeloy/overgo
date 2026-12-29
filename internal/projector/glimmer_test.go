package projector

import (
	"image"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

func TestGlimmerImageGrids(t *testing.T) {
	// A three-patch window and a two-patch merge force some neighbours
	// to cross a window edge before the channel shuffle.
	grid := glimmerGrid(4, 6, 3)
	if !slices.Equal(grid.lengths, []int{9, 9, 3, 3}) ||
		!slices.Equal(grid.rasterToWindow, []int{0, 1, 2, 9, 10, 11, 3, 4, 5, 12, 13, 14, 6, 7, 8, 15, 16, 17, 18, 19, 20, 21, 22, 23}) {
		t.Fatalf("wrong window layout %+v", grid)
	}
	for i, j := range grid.rasterToWindow {
		if grid.x[j] != uint32(i%6+1) || grid.y[j] != uint32(i/6+1) {
			t.Errorf("wrong rotary coordinates at %d", i)
		}
	}
	s := glimmerVisionSpec{visionBackboneSpec: visionBackboneSpec{ImageSize: 16, PatchSize: 2}, Merge: 2}
	for size, want := range map[image.Point]image.Point{
		image.Pt(4, 4):   image.Pt(4, 4),
		image.Pt(1, 2):   image.Pt(4, 4),
		image.Pt(9, 9):   image.Pt(12, 12),
		image.Pt(32, 32): image.Pt(16, 16),
		image.Pt(36, 9):  image.Pt(32, 8),
	} {
		if got := testcheck.Must(s.raster(size))(t); got != want {
			t.Errorf("image %v got %v want %v", size, got, want)
		}
	}
	for _, size := range []image.Point{{}, image.Pt(1, 10000)} {
		if _, err := s.raster(size); err == nil {
			t.Errorf("accepted %v", size)
		}
	}
}
