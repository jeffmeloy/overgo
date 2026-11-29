//go:build modeltest && (windows || linux)

package latentimage

import (
	"context"
	"encoding/base64"
	"os"
	"slices"
	"testing"
	"time"

	cudatest "overgo/internal/cuda/testutil"
	"overgo/internal/landing"
	"overgo/internal/processmeasure"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/workflowclock"
)

// workflowSection is one of the MOSS Ultra workflow's sections as the workflow orders them: its recordings' folder name
// and how its request is asked.
type workflowSection struct {
	slug    string
	request func(t *testing.T, recording comfySection) Request
}

// workflowTextToImage is the text to image section as the workflow saves it, on its empty prompt, recorded at 1024 x
// 576 (pass-1, pass-2): its prompts as its preview nodes show them, its sampler and its sharpening (textSection). The
// golden floor holds the section on a real prompt instead (moss-real-prompt).
func workflowTextToImage(t *testing.T, recording comfySection) Request {
	t.Helper()
	if recording.Set["670.megapixels"] != 0.5625 {
		t.Fatalf("the recording set %v; want the canvas at 1024 x 576", recording.Set)
	}
	return textSection(t, recording, "598", "436", "592", "599")
}

// workflowImageToImage is the image to image section as the workflow saves it, at its denoise of 1 from the recorder's
// picture at 1024 x 576 (pass-1, pass-2): it starts from the noise alone, at sigma 1, the same run as text to image.
func workflowImageToImage(t *testing.T, recording comfySection) Request {
	t.Helper()
	if recording.Set["428.image"] != "overgo-recorder-input.png" || recording.Set["680.megapixels"] != 0.5625 {
		t.Fatalf("the recording set %v; want the recorder's picture at 1024 x 576", recording.Set)
	}
	request := textSection(t, recording, "506", "585", "586", "603")
	request.Image, request.Denoise = base64.StdEncoding.EncodeToString(ultraPictureBytes(t)), recording.inputs("506")["denoise"].(float64)
	return request
}

// workflowSections are the MOSS Ultra workflow's six sections in its own order, its groups' order in workflow.json, each
// asked as ComfyUI's run asked it (moss-workflow-clock): text to image and image to image as the workflow saves them
// (workflowTextToImage, workflowImageToImage), the Turbo sections drawn from a picture as the Turbo floors ask them
// (turboCases), text to image Turbo through its LoRA loader 341, and depth control from its picture, its map estimated
// as the request is drawn, as ComfyUI's depth control run estimated it (612:438 not cached).
func workflowSections(t *testing.T) []workflowSection {
	t.Helper()
	named := func(cases []goldenCase, name string) func(*testing.T, comfySection) Request {
		at := slices.IndexFunc(cases, func(golden goldenCase) bool { return golden.name == name })
		if at < 0 {
			t.Fatalf("no case is named %q", name)
		}
		return cases[at].request
	}
	return []workflowSection{
		{"text-to-image", workflowTextToImage},
		{"image-to-image", workflowImageToImage},
		{"depth-control", depthControlRequest},
		{"text-to-image-turbo", func(t *testing.T, recording comfySection) Request {
			return turboSection(t, recording, "331", "27", "325", "336", "341")
		}},
		{"image-to-image-turbo", named(turboCases, "image to image Turbo")},
		{"depth-control-turbo", named(turboCases, "depth control Turbo")},
	}
}

// TestTheUltraWorkflowIsTimedInItsOrder reads the MOSS Ultra workflow's whole time on overgo against ComfyUI's
// through internal/workflowclock (moss-workflow-time, moss-workflow-clock, media-common/clock).
func TestTheUltraWorkflowIsTimedInItsOrder(t *testing.T) {
	cudatest.Require(t)
	path, repository := os.Getenv(workflowclock.RecordEnv), testutil.RepoRoot(t)
	ctx := t.Context()
	root := ultraModelRoot(t)
	ultraDepth(t, root)
	profile := testcheck.Must(ResolveProfile(root))(t)
	sections := workflowSections(t)
	var generator *Generator
	defer func() {
		if generator != nil {
			closeReporting(t, context.WithoutCancel(ctx), generator)
		}
	}()
	const purpose = "the workflow's timing (moss-workflow-clock)"
	turns := func(work func() error) error {
		return landing.HoldTestTurnEach(purpose, func(inner func() error) error { return landing.HoldLaneTurn(purpose, inner) }, []func() error{work})
	}
	timing, waited, err := workflowclock.MeasureAndAppend(ctx, repository, path, quietmachine.Name, os.Stderr, turns, []string{"pass-1", "pass-2"}, func(recorded string) ([]workflowclock.SectionSpec, error) {
		specs := make([]workflowclock.SectionSpec, 0, len(sections))
		for _, section := range sections {
			recording := readComfySection(t, recorded, section.slug)
			request := section.request(t, recording)
			if section.slug == "depth-control" && (request.Control == nil || request.Control.Picture == "" || request.Control.Map != "") {
				t.Fatal("depth control is asked with a map made before it; want it from its picture, as ComfyUI's run asked it")
			}
			recordedWall := time.Duration(recording.Milliseconds) * time.Millisecond
			specs = append(specs, workflowclock.SectionSpec{
				Name: section.slug,
				Run: func(staged context.Context) (workflowclock.SectionResult, error) {
					loading := processmeasure.Stage(staged, "load")
					if generator == nil || generator.Reset(staged, request) != nil {
						if generator != nil {
							closeReporting(t, context.WithoutCancel(ctx), generator)
						}
						generator = testcheck.Must(LoadGenerator(staged, root, profile, request))(t)
					}
					loading()
					preparing := processmeasure.Stage(staged, "prepare")
					session := testcheck.Must(generator.prepare(staged, request))(t)
					preparing()
					before := testcheck.Must(generator.rotary.runtime.Stats(ctx))(t).Execution.HostToDeviceBytes
					sampling, sampleClock := processmeasure.Stage(staged, "sampling"), processmeasure.NewStopwatch()
					testcheck.Must(generator.integrate(staged, session))(t)
					sampled := time.Duration(testcheck.Must(sampleClock.Elapsed())(t))
					sampling()
					copied := testcheck.Must(generator.rotary.runtime.Stats(ctx))(t).Execution.HostToDeviceBytes - before
					decoding := processmeasure.Stage(staged, "decode")
					picture := testcheck.Must(generator.decode(staged, session))(t)
					decoding()
					if len(picture.Data) == 0 {
						t.Fatalf("%s (%s) drew no picture", section.slug, recorded)
					}
					passes := generator.request.Steps
					if generator.rotary.guidance != 1 {
						passes *= 2
					}
					return workflowclock.SectionResult{Sampling: sampled, Passes: passes, PlacedBytes: copied, ComfyWall: recordedWall}, nil
				},
			})
		}
		return specs, nil
	})
	testcheck.NoError(t, err)
	for run, times := range timing.Runs {
		for _, sec := range times.Sections {
			t.Logf("run %d, %s: %dms (sampling %dms, %d passes), ComfyUI's %s %dms", run+1, sec.Section, sec.Milliseconds, sec.SamplingMs, sec.Passes, times.Recorded, sec.ComfyMs)
		}
		t.Logf("run %d: the workflow's six sections took %dms on overgo, ComfyUI's %s %dms", run+1, times.Milliseconds, times.Recorded, times.ComfyMs)
	}
	if path != "" {
		t.Logf("the timing waited %v and appended %s to %s", waited.Round(time.Millisecond), timing.Commit, path)
	}
}
