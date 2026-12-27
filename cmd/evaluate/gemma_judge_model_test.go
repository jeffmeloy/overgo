//go:build modeltest

package main

import (
	"image"
	"image/color"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/modelapi"
	"overgo/internal/processmeasure"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// judgeSpeedQuestions is how many of the calibration pictures' questions gemma is asked.
const judgeSpeedQuestions = 24

// gemmaHostProbabilities are gemma-4-12B-it's probabilities of the right answer to the judgeSpeedQuestions questions as
// the host-built prompt path read them on 2026-11-10, before its picture prompts were read on the card; the card's
// reading holds each within gemmaProbabilityTolerance.
var gemmaHostProbabilities = map[string]float64{
	"unchanged/tifa-v1.0/image-questions/partiprompt_686/0": 1.0000, "unchanged/tifa-v1.0/image-questions/partiprompt_686/1": 1.0000,
	"unchanged/tifa-v1.0/image-questions/partiprompt_686/2": 0.0042, "unchanged/tifa-v1.0/image-questions/partiprompt_686/3": 0.9928,
	"unchanged/tifa-v1.0/image-questions/partiprompt_686/4": 0.0000, "unchanged/tifa-v1.0/image-questions/partiprompt_686/5": 0.0077,
	"unchanged/tifa-v1.0/image-questions/partiprompt_1003/0": 1.0000, "unchanged/tifa-v1.0/image-questions/partiprompt_1003/1": 0.9999,
	"unchanged/tifa-v1.0/image-questions/partiprompt_1003/2": 0.9996, "unchanged/tifa-v1.0/image-questions/partiprompt_1003/3": 0.9997,
	"unchanged/tifa-v1.0/image-questions/partiprompt_1003/4": 1.0000, "unchanged/tifa-v1.0/image-questions/coco_376292/0": 1.0000,
	"unchanged/tifa-v1.0/image-questions/coco_376292/1": 1.0000, "unchanged/tifa-v1.0/image-questions/coco_376292/2": 1.0000,
	"unchanged/tifa-v1.0/image-questions/coco_376292/3": 1.0000, "unchanged/tifa-v1.0/image-questions/coco_376292/4": 1.0000,
	"unchanged/tifa-v1.0/image-questions/coco_376292/5": 1.0000, "unchanged/tifa-v1.0/image-questions/coco_376292/6": 1.0000,
	"unchanged/tifa-v1.0/image-questions/partiprompt_993/0": 0.0032, "unchanged/tifa-v1.0/image-questions/partiprompt_993/1": 1.0000,
	"unchanged/tifa-v1.0/image-questions/partiprompt_993/2": 1.0000, "unchanged/tifa-v1.0/image-questions/coco_657311/0": 1.0000,
	"unchanged/tifa-v1.0/image-questions/coco_657311/1": 0.9999, "unchanged/tifa-v1.0/image-questions/coco_657311/2": 1.0000,
}

// gemmaProbabilityTolerance is how far the card's reading of a question's probability may stand from the host's.
const gemmaProbabilityTolerance = 0.02

// TestGemmaTwelveReadsPicturesAsTheHostPathDid has gemma-4-12B-it judge judgeSpeedQuestions questions about the
// calibration suite's Krea pictures, each a choice whose probability is read, and holds its probability of each right
// answer, its picture prompts read on the card, to the host-built path's (gemmaHostProbabilities). It says where its
// time went: the picture read and decoded, the projector's encode, the prompt read, the answer written, and a text
// prompt as long. On 2026-11-10 gemma took 0.517 s a question to Qwen3.8-27B's 0.333 s, 501 ms of it in a prompt read
// on the host-built path where its text prompts take 78 ms. Which judge is faster is the scorecard's to measure, each
// judge's calibration a cell of its row (-build-judge-calibration), not a level a test holds, so Qwen is not opened
// here (TestNoTestAssertsACalibratedNumber).
func TestGemmaTwelveReadsPicturesAsTheHostPathDid(t *testing.T) {
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	root := t.TempDir()
	suite := withLetteredChoices(unchangedCalibration(t, ctx, ffmpeg, roots, evaluation.JudgeCalibrations[0], root, judgeSpeedQuestions))
	suite.Cases = suite.Cases[:min(len(suite.Cases), judgeSpeedQuestions)]
	gemma := roots.ResolveModelPath("gemma-4-12B-it")
	opened := openJudge(t, ctx, gemma, root, gemma, gemma)
	staged, stages := processmeasure.WithStages(ctx)
	started := time.Now()
	answers := opened.judged(t, staged, suite)
	took := time.Since(started).Seconds() / float64(len(suite.Cases))
	tokens := 0
	for _, testCase := range suite.Cases {
		tokens += answers[testCase.Name].prompt
		if host, pinned := gemmaHostProbabilities[testCase.Name]; !pinned || math.Abs(answers[testCase.Name].probability-host) > gemmaProbabilityTolerance {
			t.Errorf("gemma's probability of the right answer to %s is %.4f, the host path's %.4f (pinned %t)", testCase.Name, answers[testCase.Name].probability, host, pinned)
		}
	}
	parts := testcheck.Must(stages.Parts())(t)
	var said []string
	var prompt time.Duration
	for _, part := range parts {
		if part.Name == "prompt" {
			prompt = part.Wall
		}
		if part.Wall >= time.Millisecond {
			said = append(said, part.Name+" "+(part.Wall/time.Duration(len(suite.Cases))).Round(time.Millisecond).String())
		}
	}
	t.Logf("gemma-4-12B-it: %.3f s a question over %d questions, %d prompt tokens a question read at %.0f tok/s; a question's %s", took,
		len(suite.Cases), tokens/len(suite.Cases), float64(tokens)/prompt.Seconds(), strings.Join(said, ", "))
	// The judge reads a prompt of text alone as long as a question, so the picture's own cost is told from the model's.
	text := strings.Repeat("The picture shows a quiet street at dusk. ", tokens/len(suite.Cases)/9)
	var read time.Duration
	var textTokens int
	for range 4 {
		began := time.Now()
		_, _, err := opened.runner(t).Generate(ctx, text, modelapi.GenerateOptions{MaxNewTokens: 1,
			OnPromptEvaluated: func(evaluated modelapi.PromptEvaluation) {
				read, textTokens = read+time.Since(began), evaluated.Tokens
			}})
		testcheck.NoError(t, err)
	}
	t.Logf("gemma-4-12B-it: a text prompt of %d tokens read in %s", textTokens, (read / 4).Round(time.Millisecond))
}

// Rebuild every prompt through the real tower, including the repeats. Only
// the language model's prefill can be credited as a cache hit.
func TestProjectedTurnAgainstCold(t *testing.T) {
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	gemma := roots.ResolveModelPath("gemma-4-E4B-it")
	converted := filepath.Join(roots.Checkpoints, "overgo-hfconvert")
	opened := openJudge(t, ctx, gemma, t.TempDir(), filepath.Join(converted, "gemma-4-E4B-it-bf16.gguf"), filepath.Join(converted, "gemma-4-E4B-it-mmproj-bf16.gguf"))
	m := testcheck.Must(opened.session.projected.answering())(t).(projectedModel)
	picture := image.NewRGBA(image.Rect(0, 0, 64, 64))
	for y := range picture.Rect.Dy() {
		for x := range picture.Rect.Dx() {
			picture.SetRGBA(x, y, color.RGBA{R: uint8(x * 4), G: uint8(y * 4), A: 255})
		}
	}
	samples := make([]float32, 16000)
	samples[len(samples)/2] = 1
	for _, kind := range []string{"image", "clip", "audio"} {
		t.Run(kind, func(t *testing.T) {
			run := func(question string, keep bool, want int) ([]tokenizer.TokenID, int, int) {
				t.Helper()
				start := time.Now()
				var built modelapi.MultimodalPrompt
				var err error
				switch kind {
				case "image":
					built, err = m.vision.BuildImagePrompt(ctx, m.runner, picture, "", question, false)
				case "clip":
					built, err = m.vision.BuildVideoPrompt(ctx, m.runner, []image.Image{picture, image.NewRGBA(picture.Rect)}, "", question, 1, false)
				case "audio":
					built, err = m.vision.BuildAudioPrompt(ctx, m.runner, samples, "", question)
				}
				testcheck.NoError(t, err)
				tower := time.Since(start)
				ids, inputs, err := modelapi.CompileProjectedInputs(built, m.runner.Spec().EmbeddingLength)
				testcheck.NoError(t, err)
				end := 0
				for _, row := range inputs.EmbeddingOverrides {
					end = max(end, int(row.TokenIndex)+1)
				}
				for _, block := range inputs.BidirectionalAttentionBlocks {
					end = max(end, int(block.End))
				}
				if end == 0 || end >= len(ids) {
					t.Fatalf("missing media or suffix at %d/%d", end, len(ids))
				}
				var prefill modelapi.PromptEvaluation
				var decode time.Time
				out, _, err := m.runner.Generate(ctx, "", modelapi.GenerateOptions{PromptTokenIDs: ids, ProjectedInputs: &inputs,
					Sampler: testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t), MaxNewTokens: 4, CachePrompt: keep, DeviceGreedy: true,
					OnPromptEvaluated: func(p modelapi.PromptEvaluation) { prefill = p; decode = time.Now() },
				})
				testcheck.NoError(t, err)
				t.Logf("tower %v, prefill %v (%d/%d rows read), decode %v", tower, prefill.Duration, len(ids)-prefill.Cached, len(ids), time.Since(decode))
				if prefill.Tokens != len(ids) || prefill.Cached != want || len(out) <= len(ids) {
					t.Fatalf("prompt %+v, want %d cached and a continuation", prefill, want)
				}
				return out[len(ids):], len(ids), end
			}
			const first = "Describe this briefly."
			cold, total, end := run(first, false, 0)
			for _, want := range []int{0, total} {
				got, _, _ := run(first, true, want)
				if !slices.Equal(got, cold) {
					t.Fatalf("repeat %v, cold %v", got, cold)
				}
			}
			const changed = "What is happening here?"
			cold, _, _ = run(changed, false, 0)
			got, _, _ := run(changed, true, end)
			if !slices.Equal(got, cold) {
				t.Fatalf("changed suffix %v, cold %v", got, cold)
			}
		})
	}
}
