package modelartifact

import (
	"context"
	"errors"
	"io"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/gguf"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type inventoryCancelContext struct {
	context.Context
	checks int
	cancel context.CancelFunc
}

func (c *inventoryCancelContext) Err() error {
	c.checks++
	if c.checks == 3 {
		c.cancel()
	}
	return c.Context.Err()
}

func TestPipelineInventoryCancellationDuringHashing(t *testing.T) {
	for _, format := range []string{"pipeline", "gguf"} {
		t.Run(format, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			observed := &inventoryCancelContext{Context: ctx, cancel: cancel}
			var inventory Inventory
			var err error
			if format == "pipeline" {
				inventory, err = FromHFPathContext(observed, pipelineFixture(t), nil)
			} else {
				file, openErr := gguf.Open(testutil.QuantizedDenseGGUF(t, 1))
				if openErr != nil {
					t.Fatal(openErr)
				}
				defer file.Close()
				inventory, err = FromGGUFContext(observed, file, artifact.KindModel)
			}
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("hash cancellation = %v after %d checks", err, observed.checks)
			}
			if inventory.Manifest.ID.String() != "" {
				t.Fatal("cancelled inventory returned a publishable model")
			}
		})
	}
}

func TestInventorySourceVerification(t *testing.T) {
	inventory := testcheck.Must(FromHFPath(pipelineFixture(t)))(t)
	testcheck.NoError(t, inventory.VerifySources(t.Context()))
	if err := inventory.VerifySources(nil); err == nil {
		t.Fatal("nil verification context accepted")
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	observed := &inventoryCancelContext{Context: ctx, cancel: cancel}
	if err := inventory.VerifySources(observed); !errors.Is(err, context.Canceled) {
		t.Fatalf("verification did not cancel during hashing: %v", err)
	}
	missing := inventory
	missing.Components = inventory.Components[1:]
	if err := missing.VerifySources(t.Context()); err == nil {
		t.Fatal("missing component descriptor accepted")
	}
}

// hashReadProbe records the size of the first read a hash asks for and ends the content there.
type hashReadProbe struct{ size int }

// Read records how many bytes the hash asked for and reports the end of the content.
func (p *hashReadProbe) Read(data []byte) (int, error) {
	p.size = len(data)
	return 0, io.EOF
}

// cancellingPayload fills reads with zeros; once given its caller's cancel, it stops the caller on every read and counts
// the reads made.
type cancellingPayload struct {
	reads  int
	cancel context.CancelFunc
}

// ReadAt fills data with zeros and, once the payload holds a cancel, counts the read and cancels the caller's context.
func (p *cancellingPayload) ReadAt(data []byte, _ int64) (int, error) {
	if p.cancel != nil {
		p.reads++
		p.cancel()
	}
	clear(data)
	return len(data), nil
}

// TestALoadStopsWhenItsCallerDoes holds the hash of a directory's view to its caller's context: a caller that stops
// during the first hash read gets its cancellation back, no more payload is read, and no identity is returned.
func TestALoadStopsWhenItsCallerDoes(t *testing.T) {
	probe := &hashReadProbe{}
	_, _, err := artifact.Identify(artifact.KindFile, probe)
	testcheck.NoError(t, err)
	payload := &cancellingPayload{}
	file := testcheck.Must(gguf.View([]gguf.Metadata{gguf.StringMetadata("general.architecture", "fixture")},
		[]gguf.ViewTensor{{Name: "weights", Shape: []uint64{uint64(probe.size)}, Type: gguf.DTypeI8, Payload: payload}},
		gguf.WriteOptions{}, t.TempDir()))(t)
	defer file.Close()
	// Parsing the view reads its first bytes; the caller's context is armed only after that.
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	payload.cancel = cancel
	inventory, err := FromGGUFContext(ctx, file, artifact.KindModel)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("the view's inventory after its caller stopped = %v, want context.Canceled", err)
	}
	if payload.reads != 1 {
		t.Fatalf("the view's payload was read %d times, want only the read during which its caller stopped", payload.reads)
	}
	if inventory.Manifest.ID.Valid() {
		t.Fatalf("a stopped inventory returned the manifest %s", inventory.Manifest.ID)
	}
}
