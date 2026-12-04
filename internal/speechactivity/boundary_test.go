package speechactivity

import (
	"context"
	"errors"
	"testing"
)

func TestOfflineShortSignalClipsExtension(t *testing.T) {
	config := OfflineConfig{Smoothing: 1, Threshold: .5, MaxSpeech: 4, ExtendSpeech: 100}
	got, err := OfflineDecisions(t.Context(), []float32{1}, config, 2)
	if err != nil || len(got) != 1 || !got[0] {
		t.Fatalf("short signal extension=%v: %v", got, err)
	}
	if _, err := OfflineDecisions(t.Context(), []float32{1}, config, 1); err == nil {
		t.Fatal("accepted insufficient decision budget")
	}
	ctx, cancel := context.WithCancelCause(t.Context())
	cancel(context.Canceled)
	if _, err := OfflineDecisions(ctx, []float32{1}, config, 2); !errors.Is(err, context.Canceled) {
		t.Fatal("ignored cancellation")
	}
}
