//go:build modeltest

package main

import (
	"context"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// calibrationLevel is the one-sided tail at which the model tests that still read a difference against a level, the
// negative prompt's, the second judge's and the super-resolution's, hold it, declared before any run. The judge's own
// calibration holds none: each of its readings is a cell of the judge's row (-build-judge-calibration).
const calibrationLevel = 0.05

// calibration is the judge opened over the outputs written under a root, its answers kept in a store of the test's
// own.
type calibration struct {
	session *projectionSession
	answers *overgodb.Store
}

// openCalibration opens Qwen3.8-27B with its projector over the outputs under root, with the models and recipes the
// data root's store holds, and its answers kept apart: their records name the judge's definition, recipes and model as
// their parents, which the store of the test's own holds as bare authorities.
func openCalibration(t *testing.T, ctx context.Context, roots dataroot.Roots, root string) calibration {
	t.Helper()
	judge := filepath.Join(roots.ResolveModelPath("Qwen3.8-27B-UD-Q6_K"), "Qwen3.8-27B-UD-Q6_K.gguf")
	return openJudge(t, ctx, roots, root, judge, filepath.Join(filepath.Dir(judge), "mmproj-BF16.gguf"))
}

// openJudge opens the model at path with the projector at projector as a judge over the outputs under root, as
// openCalibration opens Qwen3.8-27B.
func openJudge(t *testing.T, ctx context.Context, roots dataroot.Roots, root, path, projector string) calibration {
	t.Helper()
	store := testcheck.Must(overgodb.OpenReadOnly(roots.Store))(t)
	answers := overgodbtest.Open(t, t.TempDir())
	session := testcheck.Must(openProjectionInto(ctx, store, answers, manifest{Repository: roots.Store, CodeCommit: runrecord.RunningCommit()},
		modelRequest{Path: path, Projector: projector, MediaRoot: root}))(t)
	t.Cleanup(func() { testcheck.NoError(t, session.Close()) })
	authorities := session.campaign.Authorities()
	judged := testcheck.Must(projectionIdentity(ctx, store, projectionRuntime{runner: session.runner}))(t)
	var parents []artifact.Descriptor
	for _, id := range []artifact.ID{authorities.ModelDefinition, authorities.RuntimeRecipe, session.model, judged.Model, judged.Recipe, judged.Projection} {
		if id.Valid() && !slices.ContainsFunc(parents, func(held artifact.Descriptor) bool { return held.ID == id }) {
			parents = append(parents, artifact.Descriptor{ID: id})
		}
	}
	testcheck.Must(answers.Commit(ctx, artifact.Batch{Key: "judge-calibration/authorities", Artifacts: parents}))(t)
	return calibration{session: session, answers: answers}
}

// unchangedCalibration writes under root the first count outputs of a suite the judge is calibrated on, as they are,
// and returns the suite that asks its own questions of them (writeOutputVersions).
func unchangedCalibration(t *testing.T, ctx context.Context, ffmpeg string, roots dataroot.Roots, calibration evaluation.JudgeCalibration, root string, count int) evaluation.GeneratedAnswerSuite {
	t.Helper()
	var source evaluation.GeneratedAnswerSuite
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(roots.Datasets, calibration.Suite), &source))
	return testcheck.Must(writeOutputVersions(ctx, ffmpeg, source, filepath.Join(roots.Datasets, calibration.Media), root, count, nil))(t).suite("", nil, nil)
}
