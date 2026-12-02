package latentvideo

import (
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

func TestWanCameraMovesAndEmbeddingValidation(t *testing.T) {
	t.Parallel()
	moves := WanCameraMoves()
	want := []string{
		"Static", "Pan Up", "Pan Down", "Pan Left", "Pan Right",
		"Zoom In", "Zoom Out", "Anti Clockwise (ACW)", "ClockWise (CW)",
	}
	if !slices.Equal(moves, want) {
		t.Fatalf("WanCameraMoves() = %v, want %v", moves, want)
	}
	if _, err := WanCameraEmbedding("Barrel Roll", 64, 32, 5, 1.0); err == nil {
		t.Fatal("unknown camera move was accepted")
	}
	if _, err := WanCameraEmbedding("Zoom In", 64, 32, 6, 1.0); err == nil {
		t.Fatal("non-(4k+1) length was accepted")
	}
	if _, err := WanCameraEmbedding("Zoom In", 64, 32, 5, -1.0); err == nil {
		t.Fatal("negative speed was accepted")
	}
	zoom := testcheck.Must(WanCameraEmbedding("Zoom In", 64, 32, 9, 1.0))(t)
	pan := testcheck.Must(WanCameraEmbedding("Pan Right", 64, 32, 9, 1.0))(t)
	wantLen := 24 * 3 * 32 * 64
	if len(zoom) != wantLen || len(pan) != wantLen {
		t.Fatalf("embedding lengths = %d, %d; want %d", len(zoom), len(pan), wantLen)
	}
	var diffSq float64
	for i := range zoom {
		d := float64(zoom[i] - pan[i])
		diffSq += d * d
	}
	if diffSq == 0 {
		t.Fatal("Zoom In and Pan Right produced identical embeddings")
	}
}
