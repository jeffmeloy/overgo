//go:build modeltest

package main

import (
	"fmt"
	"image/png"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modeltest"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/rae"
	"overgo/internal/recipecontract"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/trainingdata/trainingdatatest"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
)

// installedBridgedPair is the installed bridged pair's directory and count
// clips copied beside a manifest that names them, or a skip that says which
// of the pair, FFmpeg and the clips this machine lacks.
func installedBridgedPair(t *testing.T, liveRoots, testRoots dataroot.Roots, count int) (pair, manifest string) {
	t.Helper()
	livePair := liveRoots.ResolveModelPath("webssl-dino-to-rae-bridge")
	resolved, held, err := rae.ResolveBridgedPair(livePair)
	if err != nil || !held {
		t.Fatal("no bridged pair with its encoder and collection is at " + livePair)
	}
	if _, err := media.ResolveFFmpeg(""); err != nil {
		t.Fatal("no FFmpeg to cut training frames with")
	}
	clips, err := filepath.Glob(filepath.Join(liveRoots.Datasets, "VidGen", "*.mp4"))
	if err != nil || len(clips) < count {
		t.Fatal("no clips to train on under " + filepath.Join(liveRoots.Datasets, "VidGen"))
	}
	trainingdatatest.Licensed(t, liveRoots.Dataset("VidGen", "README.md"), "apache-2.0")
	pair = overgodbtest.StageModel(t, testRoots, livePair)
	overgodbtest.StageModel(t, testRoots, resolved.SourceEncoder)
	overgodbtest.StageModel(t, testRoots, resolved.CollectionDirectory)
	for _, procFile := range rae.ProcessorFiles(resolved.CollectionDirectory) {
		overgodbtest.StageModel(t, testRoots, filepath.Dir(procFile))
	}
	work := testRoots.Datasets
	var names strings.Builder
	for index := range count {
		name := fmt.Sprintf("clip-%02d.mp4", index)
		source := testcheck.Must(os.Open(clips[index]))(t)
		target := testcheck.Must(os.Create(filepath.Join(work, name)))(t)
		_, copyErr := io.Copy(target, source)
		testcheck.NoError(t, firstError(copyErr, source.Close(), target.Close()))
		names.WriteString(name + "\n")
	}
	manifest = filepath.Join(work, "frames.txt")
	testcheck.NoError(t, os.WriteFile(manifest, []byte(names.String()), 0o600))
	return pair, manifest
}

// firstError is the first failure among errs.
func firstError(errs ...error) error {
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}

// recordedCheckpoint loads the checkpoint a run published at out and holds
// the store to recording it.
func recordedBridgeCheckpoint(t *testing.T, storePath, out string) trainingprogram.Checkpoint {
	t.Helper()
	checkpoint := testcheck.Must(trainingprogram.LoadCheckpoint(out))(t)
	store := testcheck.Must(overgodb.Create(storePath))(t)
	defer store.Close()
	if _, recorded, err := store.Artifact(t.Context(), checkpoint.ID()); err != nil || !recorded {
		t.Fatalf("checkpoint %s recorded %t (%v), want the trained bridge recorded", checkpoint.ID(), recorded, err)
	}
	weights := testcheck.Must(safetensors.OpenFile(filepath.Join(out, trainingprogram.CheckpointWeights)))(t)
	defer weights.Close()
	if len(weights.Tensors) != 2 || checkpoint.ParameterCount != 768*1025 {
		t.Fatalf("the checkpoint holds %d tensors and %d parameters, want the bridge's weights and offsets", len(weights.Tensors), checkpoint.ParameterCount)
	}
	return checkpoint
}

// TestCodecRouteTrainsADecoderOrNamesTheMissingOperator answers, by running
// the route, which installed autoencoder the existing backward operators
// reach. The representation autoencoder's decoder has a backward pass, so
// the bridge that feeds it takes one Muon step on two real frames, the loss
// on them falls, and the step is published as a checkpoint the store
// records. The Wan autoencoder's decoder has none, and is refused by the name
// of its first operation.
func TestCodecRouteTrainsADecoderOrNamesTheMissingOperator(t *testing.T) {
	t.Run("the Wan autoencoder is refused by its first operation", func(t *testing.T) {
		wan := modeltest.Directory(t, "Wan2.1-T2V-1.3B")
		operations, err := latentvideo.AutoencoderDecoderOperations(wan)
		if err != nil || len(operations) == 0 {
			t.Fatalf("the Wan autoencoder's decoder names %d operations: %v", len(operations), err)
		}
		roots, created := overgodbtest.DataRoot(t)
		testcheck.NoError(t, created.Close())
		t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
		err = runRoute(t.Context(), []string{"codec", "-frames", filepath.Join(roots.Datasets, "frames.txt"), "-batch", "2", "-steps", "1",
			"-cache", filepath.Join(roots.Checkpoints, "cache"), "-out", filepath.Join(roots.Checkpoints, "out"), "-pair", wan})
		if err == nil || !strings.Contains(err.Error(), "first operation, "+operations[0]+",") || !strings.Contains(err.Error(), "backward pass") {
			t.Fatalf("the Wan autoencoder was not refused by its first operation, %s: %v", operations[0], err)
		}
		t.Log(err)
	})
	t.Run("the bridge of the representation autoencoder takes a step", func(t *testing.T) {
		liveRoots := testcheck.Must(dataroot.Resolve())(t)
		roots, created := overgodbtest.ScratchDataRoot(t, filepath.Dir(liveRoots.Store))
		pair, manifest := installedBridgedPair(t, liveRoots, roots, 2)
		corpus := testcheck.Must(readClipCorpus(manifest))(t)
		version := testcheck.Must(artifact.IdentifyBytes(artifact.KindDataset, corpus.identity))(t)
		testcheck.NoError(t, created.Close())
		t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
		out := filepath.Join(roots.Checkpoints, "out")
		testcheck.NoError(t, runRoute(t.Context(), []string{"codec", "-frames", manifest, "-batch", "2", "-steps", "1",
			"-cache", filepath.Join(roots.Checkpoints, "cache"), "-out", out, "-pair", pair}))
		if checkpoint := recordedBridgeCheckpoint(t, roots.Store, out); checkpoint.Optimizer.Step != 1 || checkpoint.Dataset != version {
			t.Fatalf("checkpoint at step %d on %s, want one step on %s", checkpoint.Optimizer.Step, checkpoint.Dataset, version)
		}
	})
}

// TestCodecRouteJudgesATrainedBridgeOnHeldOutFrames runs the codec route on
// the installed bridged pair from clips to a verdict. It cuts twelve clips'
// first frames into pictures of the pair's size, which register as a dataset
// split under a picture objective; the route then takes one Muon step on the
// training pictures and publishes a held-out verdict that scores the
// installed bridge and the trained one, on pictures neither was trained on
// here, by the peak signal-to-noise ratio of what the frozen decoder draws.
// A proof of the recipe that run trained under then trains a step again with
// no cache: it keeps no file of its checkpoint and no token, and adds no
// verdict.
func TestCodecRouteJudgesATrainedBridgeOnHeldOutFrames(t *testing.T) {
	liveRoots := testcheck.Must(dataroot.Resolve())(t)
	roots, store := overgodbtest.ScratchDataRoot(t, filepath.Dir(liveRoots.Store))
	const frames = 12 // Six independent clips on the held-out side of the equal split.
	pair, manifest := installedBridgedPair(t, liveRoots, roots, frames)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	ctx := t.Context()
	pictures := filepath.Join(roots.Datasets, "pictures")
	testcheck.NoError(t, runRoute(ctx, []string{"codec", "-pair", pair, "-frames", manifest, "-cut", pictures}))
	cut, err := filepath.Glob(filepath.Join(pictures, "*"+codecPictureExtension))
	if err != nil || len(cut) != frames {
		t.Fatalf("cut %d pictures (%v), want one for each of the %d clips", len(cut), err, frames)
	}
	for _, name := range cut {
		file := testcheck.Must(os.Open(name))(t)
		shape, decodeErr := png.DecodeConfig(file)
		if err := firstError(decodeErr, file.Close()); err != nil || shape.Width != shape.Height || shape.Width == 0 {
			t.Fatalf("%s is %d by %d (%v), want a square picture", name, shape.Width, shape.Height, err)
		}
	}
	storePath, out := roots.Store, filepath.Join(roots.Checkpoints, "out")
	cache := filepath.Join(roots.Checkpoints, "cache")
	source, training := registerSplit(t, ctx, store, "frames", pictures, frames, nil)
	registerObjective(t, ctx, store, roots.Models, pictureObjectiveAlias, trainingprogram.ObjectiveSpec{
		Name: "frames", Kind: trainingprogram.ObjectiveImageLatent,
		Signature: recipecontract.ModalitySignature{Inputs: []recipecontract.Modality{recipecontract.ModalityImage}, Outputs: []recipecontract.Modality{recipecontract.ModalityImage}},
		Dataset:   source, Split: training, Metric: trainingprogram.MetricImagePSNRUnit,
	})
	testcheck.NoError(t, store.Close())
	testcheck.NoError(t, runRoute(ctx, []string{"codec", "-pair", pair, "-objective", pictureObjectiveAlias, "-batch", "2", "-steps", "1",
		"-cache", cache, "-out", out}))
	checkpoint := recordedBridgeCheckpoint(t, storePath, out)
	store = overgodbtest.Open(t, storePath)
	verdicts := 0
	metric := string(trainingprogram.MetricImagePSNRUnit)
	err = evaluation.VisitHeldoutVerdicts(ctx, store, func(_ artifact.ID, base, trained evaluation.EvalSummary) error {
		verdicts++
		installed, adapted := base.Metrics[metric], trained.Metrics[metric]
		t.Logf("held-out pictures: the installed bridge %.3f dB, the bridge after one step %.3f dB", installed, adapted)
		// The installed pair draws real frames between a flat picture's ratio and a pixel codec's.
		if math.IsNaN(installed) || installed < 10 || installed > 30 || math.IsNaN(adapted) || adapted == installed {
			t.Errorf("the verdict reads %v dB for the installed bridge and %v dB for the trained one", installed, adapted)
		}
		return nil
	}, nil)
	if err != nil || verdicts != 1 || checkpoint.Optimizer.Step != 1 || checkpoint.Dataset != source || checkpoint.Split != training {
		t.Fatalf("read %d verdicts (%v) at step %d on %s/%s, want one verdict of one step on %s/%s", verdicts, err, checkpoint.Optimizer.Step, checkpoint.Dataset, checkpoint.Split, source, training)
	}

	// A proof re-verifies the recipe the judged run trained under by a
	// training run alone, as the measurement run starts it: with no cache, it
	// reads the encoder's tokens for the pictures its step takes, keeps none,
	// keeps no file of the checkpoint it trains, whose identity is all its
	// claim reads, and leaves the one verdict as it was.
	resolved, _, err := rae.ResolveBridgedPair(pair)
	testcheck.NoError(t, err)
	recipeID := testcheck.Must(trainingworkflow.BootstrapObjectiveRecipe(ctx, store, resolved.Bridge, pictureObjectiveAlias))(t)
	kept := func() int {
		var files int
		testcheck.NoError(t, filepath.WalkDir(cache, func(path string, entry fs.DirEntry, err error) error {
			if path == cache && os.IsNotExist(err) {
				return nil
			}
			if err == nil && !entry.IsDir() {
				files++
			}
			return err
		}))
		return files
	}
	before, proofOut := kept(), filepath.Join(roots.Checkpoints, "proof")
	testcheck.NoError(t, runRoute(ctx, []string{"codec", "-pair", pair, "-objective", pictureObjectiveAlias, "-proof", "-recipe", recipeID.String(),
		"-batch", "2", "-steps", "1", "-out", proofOut}))
	if _, err := os.Stat(proofOut); !os.IsNotExist(err) {
		t.Fatalf("the proof left its output at %s (%v), want no file of its checkpoint kept", proofOut, err)
	}
	// The route wrote through a handle of its own; this one reads what it left.
	testcheck.NoError(t, store.Refresh(ctx))
	verdicts = 0
	err = evaluation.VisitHeldoutVerdicts(ctx, store, func(artifact.ID, evaluation.EvalSummary, evaluation.EvalSummary) error {
		verdicts++
		return nil
	}, nil)
	if err != nil || verdicts != 1 || kept() != before {
		t.Fatalf("after a proof the store holds %d verdicts (%v) and the cache holds %d files where it held %d: want the one verdict and no token kept",
			verdicts, err, kept(), before)
	}
}
