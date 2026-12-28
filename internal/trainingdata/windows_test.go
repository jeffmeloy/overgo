package trainingdata

import (
	"math"
	"reflect"
	"testing"

	"overgo/internal/testcheck"
)

func TestTrainingWindowsAlignToRecordStarts(t *testing.T) {
	t.Parallel()
	docs := [][]int{{1, 2, 3}, {4, 5}, {6, 7, 8, 9, 10, 11, 12, 13}, {14, 15, 16, 17, 18, 19, 20}, {21, 22}}
	flags := [][]bool{{false, true, true}, {true, true}, make([]bool, 8), {false, false, false, false, false, false, true}, {false, true}}
	packed := testcheck.Must(PackConversations(docs, flags, 0, 7, 3, 0))(t)
	want := ConversationWindows{
		Tokens:    [][]int{{1, 2, 3, 0, 4, 5, 0}, {14, 15, 16, 17, 18, 19, 20}, {21, 22, 0}},
		Trained:   [][]bool{{false, true, true, false, false, true, true}, {false, false, false, false, false, false, true}, {false, true, false}},
		Positions: []uint64{2, 4, 5}, TooLong: 1, Records: 4, Used: 17, Targets: 6,
	}
	if !reflect.DeepEqual(packed, want) || !flags[1][0] {
		t.Fatalf("packed %+v, want %+v", packed, want)
	}
	for i, pos := range packed.Positions {
		tail := testcheck.Must(PackConversations(docs, flags, 0, 7, 3, pos))(t)
		for j, batch := range tail.Tokens {
			k := (i + 1 + j) % 3
			if !reflect.DeepEqual(batch, want.Tokens[k]) || !reflect.DeepEqual(tail.Trained[j], want.Trained[k]) || tail.Positions[j] != want.Positions[k]+uint64((i+1+j)/3*len(docs)) {
				t.Fatalf("resume from %d gave %+v", pos, tail)
			}
		}
	}
	for _, mask := range [][][]bool{nil, {{true}}, {{true, false, false}}} {
		if _, err := PackConversations(docs[:1], mask, 0, 7, 1, 0); err == nil {
			t.Fatal("invalid mask", mask)
		}
	}
	if _, err := PackConversations(docs[:1], flags[:1], 0, 2, 1, 0); err == nil {
		t.Fatal("all records overlong")
	}
	if _, err := PackConversations(docs[:1], flags[:1], 0, 7, 1, math.MaxUint64); err == nil {
		t.Fatal("position overflow")
	}
}
