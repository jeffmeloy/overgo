//go:build modeltest

package main

import (
	"bytes"
	"fmt"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

// The pictures a judge beside a resident video model is asked about: residencyFrames frames of residencyClips VidGen
// captions the Wan student draws at its suite's size, 81 frames at 832 x 480, each asked whether it is sharp, 12
// questions in all.
const (
	residencyClips  = 2
	residencySeed   = 29
	residencyWidth  = 832
	residencyHeight = 480
	residencyCommit = "judge-residency"
)

var residencyFrames = []int{10, 20, 30, 40, 50, 60}

// drawResidencyPictures has the Wan student draw residencyClips VidGen captions in this process into directory, holds
// each clip to the MP4 a person's request is given and the judge's runtime reads, and writes residencyFrames frames of
// each under root as pictures, with the suite that asks the judge of each whether it is sharp. The student's sessions
// stay resident in the process that draws.
func drawResidencyPictures(t *testing.T, roots dataroot.Roots, root, directory string) evaluation.GeneratedAnswerSuite {
	t.Helper()
	ctx := t.Context()
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	items := testcheck.Must(evaluation.PickVideoCaptions(filepath.Join(roots.Datasets, "VidGen", "VidGen_1M_video_caption.json"), residencyClips, residencySeed))(t)
	prompts := make([]renderPrompt, len(items))
	for index, item := range items {
		prompts[index] = renderPrompt{ID: item.ID, Prompt: item.Caption}
	}
	settings := map[string]float64{"width": residencyWidth, "height": residencyHeight, "frames": motionFrames}
	// The student draws into a store of the test's own in which it is activated from its own files, verified on a request
	// that states only a caption: it had drawn into the live store (store-pins/render-request).
	studentRoots, student := activated.Root(t)
	request := testcheck.Must(capabilityruntime.RequestContent(string(recipe.TaskVideoGen), map[string]any{"prompt": ""}))(t)
	testcheck.Must(artifact.Publish(ctx, student, artifact.Batch{Key: "judge-residency/request", Contents: []artifact.Content{request}}))(t)
	activated.Capability(t, student, roots.ResolveModelPath("Self-Forcing"), recipe.TaskVideoGen, request.Descriptor.ID)
	testcheck.NoError(t, student.Close())
	keys := testcheck.Must(renderMedia(ctx, studentRoots.Store, roots.ResolveModelPath("Self-Forcing"), recipe.TaskVideoGen, directory, prompts, settings, renderArm{}, residencyCommit))(t)
	var manifest renderManifest
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(directory, renderManifestFile), &manifest))
	// Each clip is an MP4 named by the digest of its bytes and written by FFmpeg through libx264, the format a person's
	// request is given, and the judge's runtime binds it as it binds any rendered clip (verifyRendered) and reads it
	// through FFmpeg, named by its bytes (videoDecode), its frames at the clip's size: TestARenderedClipIsAnMP4TheJudgeReads
	// had drawn two more clips into the live store to hold this (store-pins/reasons-first).
	if manifest.clipFormat() != "mp4" {
		t.Fatalf("the render's manifest names clips written as %q", manifest.clipFormat())
	}
	tool := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, ffmpeg))(t)
	rendered := overgodbtest.OpenReadOnly(t, studentRoots.Store)
	suite := evaluation.GeneratedAnswerSuite{Kind: "generated-answer", Schema: "overgo/judge-residency/v1", Source: "judge-speed/residency",
		Transforms: []string{"trim-space", "lowercase"}}
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "frames"), renderDirectoryMode))
	for _, item := range items {
		held := testcheck.Must(verifyRendered(ctx, rendered, directory, manifest.Model, manifest.Recipe, keys[item.ID]))(t)
		path := filepath.Join(directory, held.File)
		data := testcheck.Must(os.ReadFile(path))(t)
		named := testcheck.Must(artifact.IdentifyBytes(artifact.KindOutput, data))(t).DigestHex() + drawnExtensions[media.MP4MediaType]
		if held.File != named || !media.OpensAsMP4(data) || held.Encoding.Tool != tool || !strings.Contains(strings.Join(held.Encoding.Args, " "), "libx264") {
			t.Fatalf("%s drew %s (%d bytes, written by %+v), want an MP4 named %s written by FFmpeg %s", item.ID, held.File, len(data), held.Encoding, named, tool)
		}
		decode := testcheck.Must(videoDecode(path, "", motionFrameRate, motionFrames))(t)
		frames := testcheck.Must(media.DecodeVideoFile(ctx, path, ffmpeg, decode.FPS, decode.Frames))(t)
		if decode.Format != "ffmpeg" || decode.Tool != tool || len(frames) != motionFrames || frames[0].Bounds().Dx() != residencyWidth || frames[0].Bounds().Dy() != residencyHeight {
			t.Fatalf("the judge reads %s as %+v: %d frames of %v, want FFmpeg %s and %d frames of %dx%d", held.File, decode, len(frames), frames[0].Bounds(), tool, motionFrames, residencyWidth, residencyHeight)
		}
		for _, at := range residencyFrames {
			var encoded bytes.Buffer
			testcheck.NoError(t, png.Encode(&encoded, frames[at]))
			name := fmt.Sprintf("frames/%s-%d.png", item.ID, at)
			testcheck.NoError(t, os.WriteFile(filepath.Join(root, name), encoded.Bytes(), renderFileMode))
			suite.Cases = append(suite.Cases, evaluation.GeneratedAnswerCase{
				Name:      fmt.Sprintf("%s/%d", item.ID, at),
				Prompt:    "<overgo-media kind=image name=" + name + ">\n" + fidelityQuestions[0] + "\nA. yes\nB. no\nAnswer with the letter only.",
				MaxTokens: 1, Answers: []string{"A"}, Choices: []string{"A", "B"}, Group: item.ID,
			})
		}
	}
	return suite
}

// TestAJudgeBesideAResidentVideoModelAnswersEveryQuestion has Qwen3.8-27B judge 12 pictures in this process after the
// Wan student has drawn them here, whose sessions stay resident for the process's life, as a server holding both
// does: the judge opens beside the resident student and answers every question, and how long a question took and
// where the judge's weights were placed are said. On 2026-11-09 the judge took about 20 s a picture beside the student
// and about 2 s alone; how fast it answers beside a resident model is the scorecard's to measure, not a level a test
// holds (TestNoTestAssertsACalibratedNumber).
func TestAJudgeBesideAResidentVideoModelAnswersEveryQuestion(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	root := t.TempDir()
	started := time.Now()
	suite := drawResidencyPictures(t, roots, root, filepath.Join(t.TempDir(), "drawn"))
	t.Logf("the student drew its clips in this process in %s", time.Since(started).Round(time.Second))
	judge := openCalibration(t, t.Context(), roots, root)
	started = time.Now()
	judge.judged(t, t.Context(), suite)
	t.Logf("beside the student the judge took %.2f s a question, its weights %s", time.Since(started).Seconds()/float64(len(suite.Cases)), judge.runner(t).RealizedResidency())
}
