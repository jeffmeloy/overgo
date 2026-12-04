package routedlm

import (
	"fmt"
	"testing"

	"overgo/internal/testcheck"
)

// Mirrors the adaptive sensenova_edit_test.go case shapes: a 3x2 image block
// (token width 3) embedded in text — the block shares one time index,
// rasterizes (H, W) row-major, and attends bidirectionally within itself
// while text stays causal.
func TestBlockPositionsAndCausalWindowsImageBlock(t *testing.T) {
	//                 text     image block (3x2)  text
	mask := []int{0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0}
	tokenWidth := 3
	positions := testcheck.Must(BlockPositions(mask, tokenWidth))(t)
	sourceRows := []int{3, 4, 5, 6, 7, 8}
	blockTime := positions[sourceRows[0]].Time
	if blockTime != 3 {
		t.Fatalf("block time %d, want 3", blockTime)
	}
	for index, row := range sourceRows {
		p := positions[row]
		if p.Branch != 1 || p.Time != blockTime || p.H != index/tokenWidth || p.W != index%tokenWidth {
			t.Fatalf("source row %d position %+v (index %d)", row, p, index)
		}
	}
	wantTextTimes := map[int]int{0: 0, 1: 1, 2: 2, 9: 4, 10: 5}
	for row, want := range wantTextTimes {
		p := positions[row]
		if p.Branch != 0 || p.Time != want || p.H != 0 || p.W != 0 {
			t.Fatalf("text row %d position %+v, want time %d", row, p, want)
		}
	}
	times := make([]int, len(positions))
	for row, p := range positions {
		times[row] = p.Time
	}
	ends := testcheck.Must(BlockCausalEnds(times))(t)
	// First source row sees through the last source row (adaptive assertion).
	if ends[sourceRows[0]] != int32(sourceRows[len(sourceRows)-1]) {
		t.Fatalf("block causal ends = %v", ends)
	}
	windows := testcheck.Must(BlockCausalWindows(positions))(t)
	wantEnds := []int32{0, 1, 2, 8, 8, 8, 8, 8, 8, 9, 10}
	for row, want := range wantEnds {
		if ends[row] != want {
			t.Fatalf("row %d end %d, want %d (ends %v)", row, ends[row], want, ends)
		}
		if windows[row] != [2]int{0, int(want) + 1} {
			t.Fatalf("row %d window %v, want [0,%d)", row, windows[row], want+1)
		}
	}
}

func TestBlockPositionsTwoBlocksAdvanceTime(t *testing.T) {
	mask := []int{0, 1, 1, 0, 1, 1}
	positions := testcheck.Must(BlockPositions(mask, 2))(t)
	wantTimes := []int{0, 1, 1, 2, 3, 3}
	for row, want := range wantTimes {
		if positions[row].Time != want {
			t.Fatalf("row %d time %d, want %d", row, positions[row].Time, want)
		}
	}
	if positions[4].H != 0 || positions[4].W != 0 || positions[5].W != 1 {
		t.Fatalf("second block restarts raster: %+v %+v", positions[4], positions[5])
	}
}

func TestBlockCausalEndsRejectsInvalidTimes(t *testing.T) {
	if _, err := BlockCausalEnds(nil); err == nil {
		t.Fatal("empty times accepted")
	}
	if _, err := BlockCausalEnds([]int{0, -1}); err == nil {
		t.Fatal("negative time accepted")
	}
	if _, err := BlockCausalEnds([]int{2, 2, 1}); err == nil {
		t.Fatal("decreasing times accepted")
	}
}

// SegmentWindows must reproduce segmentRange row-by-row (the rxbrain rule).
func TestSegmentWindowsMatchSegmentRange(t *testing.T) {
	mask := []int{1, 1, 0, 0, 1, 1, 1}
	segments := VisualSegments(mask)
	windows := SegmentWindows(segments, len(mask))
	for row := range len(mask) {
		start, end := segmentRange(segments, row, len(mask))
		if windows[row] != [2]int{start, end} {
			t.Fatalf("row %d window %v, want [%d,%d)", row, windows[row], start, end)
		}
	}
}

// BlockCausalEnds: nondecreasing semantic time indexes into the final
// visible row for each query. Attention may see every earlier row plus later
// rows in the same explicit time block. Ported verbatim from adaptive
// extmodel blockCausalEnds.
func BlockCausalEnds(timeIndexes []int) ([]int32, error) {
	if len(timeIndexes) == 0 {
		return nil, fmt.Errorf("block causal indexes are empty")
	}
	ends := make([]int32, len(timeIndexes))
	for start := 0; start < len(timeIndexes); {
		if timeIndexes[start] < 0 {
			return nil, fmt.Errorf("invalid block causal index at row %d", start)
		}
		end := start + 1
		for end < len(timeIndexes) && timeIndexes[end] == timeIndexes[start] {
			end++
		}
		if end < len(timeIndexes) && timeIndexes[end] < timeIndexes[start] {
			return nil, fmt.Errorf("block causal indexes decrease at row %d", end)
		}
		last := int32(end - 1)
		for row := start; row < end; row++ {
			ends[row] = last
		}
		start = end
	}
	return ends, nil
}

// BlockCausalWindows: per-row [start, end) attention windows from row
// positions — start is always 0 (full-prefix visibility) and end extends
// through the row's shared-time block, the blockCausalEnds semantics in the
// same window shape SegmentWindows produces.
func BlockCausalWindows(positions []RowPosition) ([][2]int, error) {
	times := make([]int, len(positions))
	for row, pos := range positions {
		times[row] = pos.Time
	}
	ends, err := BlockCausalEnds(times)
	if err != nil {
		return nil, err
	}
	windows := make([][2]int, len(ends))
	for row, end := range ends {
		windows[row] = [2]int{0, int(end) + 1}
	}
	return windows, nil
}
