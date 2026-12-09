package server

import (
	"os"
	"testing"

	"overgo/internal/overgodbtest"
)

// TestMain runs the page's untagged tests on a data root of the package's own (overgodbtest.MainDataRoot): the video
// page's tests find FFmpeg through the data root's record of its runtimes, which the live root holds.
func TestMain(m *testing.M) {
	os.Exit(overgodbtest.MainDataRoot(m))
}
