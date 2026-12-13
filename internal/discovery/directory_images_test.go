package discovery

import (
	"errors"
	"io"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/gemma4convert/gemma4test"
	"overgo/internal/hfconvert"
	"overgo/internal/testcheck"
)

// TestADirectoryHoldsEveryImageItServes holds a published checkpoint's directory to holding each image it serves, the
// projector a Gemma 4 checkpoint carries among them, as convert-gemma4 -mmproj would write it. Read as
// the language model alone, gemma-4-12B-it's directory held no projector, so its active projection recipe read as having
// no bytes on disk, and the projector served nowhere (2026-12-09).
func TestADirectoryHoldsEveryImageItServes(t *testing.T) {
	t.Parallel()
	directory := gemma4test.PublishedCheckpoint(t)
	file := testcheck.Must(hfconvert.OpenProjectorDirectory(directory))(t)
	shard := file.Shards()[0]
	id, size, err := artifact.Identify(artifact.KindTensorSet, io.NewSectionReader(shard.Source, 0, int64(shard.Size)))
	testcheck.NoError(t, errors.Join(err, file.Close()))
	if !testcheck.Must(holds(directory, artifact.Descriptor{ID: id, Size: size}, map[string]fileIdentity{}, NewMemo()))(t) {
		t.Fatal("the published directory does not hold the projector it serves; its language model view is TestADirectoryModelIsItsViewsIdentity's")
	}
}
