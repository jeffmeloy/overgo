//go:build modeltest

package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/capabilityruntime"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/heldfile"
	"overgo/internal/inference"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/modeltest"
	"overgo/internal/overgodbtest"
	"overgo/internal/processmeasure"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// Keep the 4B chat model resident. Repeat one INT8 portrait draw with
// the same speech after eviction and again with the transformer resident.
// Start a competing chat at the first visible picture, while the next
// two chunks still have to run. This measures delivery, not display FPS.
func TestAvatarSchedulingTradeoff(t *testing.T) {
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	root := roots.References("bookstudio")
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "avatar-ines")
	pic, wave := filepath.Join(dir, "ines.png"), filepath.Join(dir, "late.wav")
	pinShotFixtures(t, map[string]string{
		pic:  "a74bff24309f00c882a955ed30f34f4ea2b985988fc4dbf4dfb9cb9224ae6b4c",
		wave: "3f761f5546c5a1b1782374ecda1f6e27b3c7e78eab8fb4d7ed0ce53280e0481c",
	})
	data := testcheck.Must(os.ReadFile(wave))(t)
	line, _, err := media.DecodeAudio(ctx, data, 4*uint64(len(data)))
	testcheck.NoError(t, err)
	r := media.AvatarRequest{Width: 288, Height: 384, Seed: 42, DrivingAudio: line,
		Portrait: testcheck.Must(png.Decode(bytes.NewReader(testcheck.Must(os.ReadFile(pic))(t))))(t),
		Prompt:   "A steady frontal close-up of the woman in <Picture 1>. Static camera.",
		Motion:   "She speaks clearly to camera, pausing silently with her lips closed. Her head remains still."}
	renderer := latentvideo.RealitaRenderer()
	private, _ := overgodbtest.DataRoot(t)
	runner := testcheck.Must(modelcli.OpenRunner(ctx, private.Store, modeltest.Directory(t, "Qwen3.5-4B-f16.gguf"), inference.OpenOptions{DeviceOrdinal: device.DefaultOrdinal()}))(t)
	defer func() { testcheck.NoError(t, runner.Close()) }()
	prompt := testcheck.Must(runner.FormatChatWithOptions([]modelapi.ChatMessage{{Role: "user", Content: "Describe the view from the pier in two sentences."}}, modelapi.ChatFormatOptions{AddGenerationPrompt: true}))(t)
	ids := testcheck.Must(runner.TokenizeText(prompt, true, true))(t)
	type reply struct {
		first, total time.Duration
		tokens       []tokenizer.TokenID
		err          error
	}
	chat := func() (a reply) {
		start := time.Now()
		a.tokens, _, a.err = runner.Generate(ctx, prompt, modelapi.GenerateOptions{PromptTokenIDs: ids, MaxNewTokens: 32, DeviceGreedy: true, PlainDecode: true, OnToken: func(modelapi.TokenEvent) error {
			if a.first == 0 {
				a.first = time.Since(start)
			}
			return nil
		}})
		a.total = time.Since(start)
		return a
	}
	alone := chat()
	testcheck.NoError(t, alone.err)
	if alone.first == 0 {
		t.Fatal("chat emitted no token")
	}
	t.Logf("chat alone first %s total %s", alone.first, alone.total)
	release := testcheck.Must(heldfile.Session.Own(root))(t)
	defer func() { testcheck.NoError(t, release()) }()
	evict := func() int { return testcheck.Must(capabilityruntime.ReleaseIdleSessions(ctx))(t) }
	defer evict()
	var expected [][sha256.Size]byte
	var reloaded uint64
	baseline := driver.ProcessCurrentBytes()
	failed := errors.New("sink failed")
	for _, arm := range []string{"cold", "reload", "resident", "interrupt", "restart", "failed"} {
		if arm == "reload" && evict() == 0 {
			t.Fatal("no transformer evicted")
		}
		r.DrivingAudio = line
		if arm == "interrupt" {
			// Leave at least one chunk outstanding and vary the next grid.
			r.DrivingAudio.Samples = line.Samples[:3*len(line.Samples)/4]
		}
		plan := testcheck.Must(renderer.Plan(r))(t)
		turn, stages := processmeasure.WithDeviceStages(ctx, driver.StagePeakBytes, driver.ResetStagePeakBytes)
		turn, cancel := context.WithCancel(turn)
		answer := make(chan reply, 1)
		var frames [][sha256.Size]byte
		rgb := make([]byte, 3*r.Width*r.Height)
		up, down := driver.ProcessTransferBytes()
		start := time.Now()
		var first, stopped time.Duration
		err := renderer.Stream(turn, root, r, func(f media.AvatarFrame) error {
			if f.Index != len(frames) || f.SampleStart != plan.SampleAt(f.Index) || f.SampleEnd != plan.SampleAt(f.Index+1) || len(f.RGB) != len(rgb) {
				return fmt.Errorf("wrong playback clock or extent on frame %d", len(frames))
			}
			for i, v := range f.RGB {
				if !(v >= -1 && v <= 1) {
					return fmt.Errorf("invalid pixel on frame %d", f.Index)
				}
				rgb[i] = media.SignedUnitF32ToU8(v)
			}
			digest := sha256.Sum256(rgb)
			if slices.Contains(frames, digest) {
				return fmt.Errorf("duplicate frame %d", f.Index)
			}
			frames = append(frames, digest)
			if f.Index == 0 {
				first = time.Since(start)
				parts, err := stages.Parts()
				if err != nil {
					return err
				}
				// Seven latents unlock the first window during chunk two.
				// A cancelled draw must discard the first two chunks' KV.
				if !slices.ContainsFunc(parts, func(p processmeasure.Part) bool {
					return p.Name == "Realita sample" && p.Times == 2
				}) {
					return fmt.Errorf("first picture did not follow the second chunk: %+v", parts)
				}
				if arm == "failed" {
					return failed
				}
				if arm == "interrupt" {
					stopped = first
					cancel()
				} else {
					go func() { answer <- chat() }()
				}
			}
			return nil
		})
		wall := time.Since(start)
		cancel()
		if arm == "failed" {
			if !errors.Is(err, failed) || len(frames) != 1 || evict() != 0 || driver.ProcessCurrentBytes() != baseline {
				t.Fatalf("failed sink left device state after %d frames, error %v, bytes %d vs %d", len(frames), err, driver.ProcessCurrentBytes(), baseline)
			}
			continue
		}
		if first > 0 && arm != "interrupt" {
			a := <-answer
			testcheck.NoError(t, a.err)
			if a.first == 0 || !slices.Equal(alone.tokens, a.tokens) {
				t.Fatal("chat reply changed during playback")
			}
			t.Logf("%s chat first %s total %s", arm, a.first, a.total)
		}
		sent, received := driver.ProcessTransferBytes()
		t.Logf("%s first %s total %s frames %d uploaded %d downloaded %d stages %+v", arm, first, wall, len(frames), sent-up, received-down, testcheck.Must(stages.Parts())(t))
		if arm == "interrupt" {
			if !errors.Is(err, context.Canceled) || len(frames) != 1 {
				t.Fatalf("interrupted after %d pictures: %v", len(frames), err)
			}
			t.Logf("cancel to release %s", wall-stopped)
			continue
		}
		testcheck.NoError(t, err)
		if len(frames) != 56 || plan.Samples != len(line.Samples) {
			t.Fatalf("incomplete playback %d frames in %s", len(frames), wall)
		}
		if arm == "cold" {
			expected = frames
			t.Logf("displayed frame sequence %x", sha256.Sum256([]byte(fmt.Sprint(frames))))
		} else if !slices.Equal(expected, frames) {
			t.Fatalf("%s changed displayed pixels", arm)
		}
		if arm == "reload" {
			reloaded = sent - up
		}
		if arm == "restart" && (evict() == 0 || driver.ProcessCurrentBytes() != baseline) {
			t.Fatalf("eviction after restart left %d bytes vs %d", driver.ProcessCurrentBytes(), baseline)
		}
		if (arm == "resident" || arm == "restart") && sent-up >= reloaded {
			t.Fatalf("%s upload %d >= reloaded %d", arm, sent-up, reloaded)
		}
	}
}
