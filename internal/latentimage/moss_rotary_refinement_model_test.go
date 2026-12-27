//go:build modeltest

package latentimage

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/processmeasure"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// Share only verified file versions between independent checkpoint tests.
// Each test still records each input and checks its own expected digest.
var mossCheckpointFiles = discovery.NewMemo()

func timeMOSSCheck(t *testing.T) context.Context {
	t.Helper()
	watch := processmeasure.NewStopwatch()
	ctx, stages := processmeasure.WithDeviceStages(t.Context(), driver.StagePeakBytes, driver.ResetStagePeakBytes)
	done := processmeasure.Stage(ctx, t.Name())
	held := driver.ProcessCurrentBytes()
	t.Cleanup(func() {
		done()
		wall := time.Duration(testcheck.Must(watch.Elapsed())(t))
		var ledger bytes.Buffer
		testcheck.Must(stages.Report(&ledger, wall))(t)
		var peak uint64
		for _, part := range testcheck.Must(stages.Parts())(t) {
			peak = max(peak, part.PeakDeviceBytes)
		}
		t.Logf("wall %v, peak device bytes %d\n%s", wall, peak, ledger.String())
		if left := driver.ProcessCurrentBytes(); left > held {
			t.Errorf("MOSS left %d device bytes after close, held %d before load", left, held)
		}
	})
	return ctx
}

func TestMOSSRotaryRefinementCheckpoint(t *testing.T) {
	verifyMOSSModelStage(t, "refinement")
}

func TestMOSSRotaryJointCheckpoint(t *testing.T) {
	verifyMOSSModelStage(t, "joint")
}

func TestMOSSRotaryDenoiserCheckpoint(t *testing.T) {
	verifyMOSSModelStage(t, "denoiser")
}

func TestMOSSDecoderCheckpoint(t *testing.T) {
	verifyMOSSModelStage(t, "decoder")
}

// TestMOSSGenerationCheckpoint holds whole generations to the pinned upstream source.
func TestMOSSGenerationCheckpoint(t *testing.T) {
	verifyMOSSModelStage(t, "generation")
}

// TestMOSSEncoderCheckpoint holds the native encoder to the pinned diffusers source
// on the real checkpoint.
func TestMOSSEncoderCheckpoint(t *testing.T) {
	timeMOSSCheck(t)
	encoderGoldenCheck(t, testutil.ModelArtifactDir(t, "MOSS-Image-SFT-797fa8e678b4f"), "encoder-model.safetensors", "2b1ef4be74a3a16ca30e95d9fff674301f8a1273ec2ce38a9b34f90553cf4f63", 64, 96, 32)
}

func verifyMOSSModelStage(t *testing.T, stage string) {
	t.Helper()
	ctx := timeMOSSCheck(t)
	modelRoot := testutil.ModelArtifactDir(t, "MOSS-Image-SFT-797fa8e678b4f")
	// The frozen reference the checkpoint's goldens were drawn from stands beside the store, as every reference does.
	referenceRoot := testcheck.Must(dataroot.Resolve())(t).References("moss-image", "goldens-797fa8e678b4f")
	if _, err := os.Stat(referenceRoot); err != nil {
		t.Fatalf("MOSS frozen reference base is absent at %s: %v", referenceRoot, err)
	}
	var report bytes.Buffer
	err := verifyMOSSTransformer(ctx, modelRoot, referenceRoot, filepath.Join("..", "..", "fixtures", "moss"), stage, &report, func(kind artifact.Kind, path string) (artifact.ID, error) {
		id, _, err := mossCheckpointFiles.Identify(ctx, dataroot.ReadPath(path), kind)
		return id, err
	})
	t.Log(report.String())
	testcheck.NoError(t, err)
	t.Logf("%s checked %d reference rows", stage, bytes.Count(report.Bytes(), []byte("\n")))
}
