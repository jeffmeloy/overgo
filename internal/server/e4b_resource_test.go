//go:build modeltest

package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/device"
	"overgo/internal/dataroot"
	"overgo/internal/devicestats"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/projector"
	"overgo/internal/runrecord"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// e4bServingTrace serves through the runner, keeping the prompt tokens of the request it last generated for, and
// observes the device before generating, once the prompt is evaluated, and at each token.
type e4bServingTrace struct {
	*inference.Runner
	ids            []tokenizer.TokenID
	beforeGenerate func(context.Context) error
	afterPrompt    func(context.Context) error
	observationErr error
	onToken        func(modelapi.TokenEvent) error
	generationErr  error
}

func (r *e4bServingTrace) Generate(ctx context.Context, prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	r.ids = slices.Clone(options.PromptTokenIDs)
	if r.ids == nil {
		var err error
		r.ids, err = r.TokenizeText(prompt, true, options.ParseSpecial)
		if err != nil {
			return nil, "", err
		}
	}
	if r.beforeGenerate != nil {
		if err := r.beforeGenerate(ctx); err != nil {
			return nil, "", err
		}
	}
	if r.afterPrompt != nil {
		callback := options.OnPromptEvaluated
		options.OnPromptEvaluated = func(event modelapi.PromptEvaluation) {
			r.observationErr = r.afterPrompt(ctx)
			if callback != nil {
				callback(event)
			}
		}
	}
	if r.onToken != nil {
		callback := options.OnToken
		options.OnToken = func(event modelapi.TokenEvent) error {
			if err := r.onToken(event); err != nil {
				return err
			}
			if callback != nil {
				return callback(event)
			}
			return nil
		}
	}
	ids, text, err := r.Runner.Generate(ctx, prompt, options)
	r.generationErr = err
	return ids, text, err
}

// TestE4BMediaResourceRecovery exercises real request preparation, projection,
// interrupted generation and complete native-matching recovery. The first full
// six-mode cycle sets the retention ceiling; neither subsequent cycles nor
// reloads may grow it. The separate 32768-token text guard remains required.
func TestE4BMediaResourceRecovery(t *testing.T) {
	t.Parallel()
	roots := testcheck.Must(dataroot.Resolve())(t)
	ctx := t.Context()
	// E4B and its projector, read by name, activated in a store of the test's own with the model config E4B's checkpoint
	// declares; the cases are the chat ones of E4B's committed protocol input (recipe verify -protocol): the live store
	// had located the model, its projector and the LibriSpeech row the cases were drawn from and held the activation, and
	// a switch had published this run's proof into it (store-pins/producers).
	converted := filepath.Join(roots.Checkpoints, dataroot.ConversionDirectory)
	paths := []string{filepath.Join(converted, "gemma-4-E4B-it-bf16.gguf"), filepath.Join(converted, "gemma-4-E4B-it-mmproj-bf16.gguf")}
	activatedRoots, store := activated.Root(t)
	activation := activated.Inference(t, store, paths[0], paths[1], filepath.Join(roots.Models, "gemma-4-E4B-it"))
	input := testcheck.Must(evaluation.ParseProtocolInput(testcheck.Must(artifact.ReadContentFile(testcheck.FixturePath(t, "fixtures/e4b_protocol/cases.json")))(t)))(t)
	input = testcheck.Must(input.Resolve(func(name string) ([]byte, error) { return artifact.ReadContentFile(testcheck.FixturePath(t, name)) }))(t)
	var cases []evaluation.ProtocolCase
	for _, test := range input.Cases {
		if test.Route == "/v1/chat/completions" {
			cases = append(cases, test)
		}
	}
	observer := testcheck.Must(device.New(0))(t)
	defer func() {
		if err := observer.Close(); err != nil {
			t.Error(err)
		}
	}()
	freeDevice := func() uint64 {
		t.Helper()
		var free uint64
		testcheck.NoError(t, observer.Do(ctx, func(state *device.State) error {
			var err error
			free, _, err = state.Driver.MemInfo()
			return err
		}))
		return free
	}
	var ceiling devicestats.MemoryStats
	for reload := range 3 {
		t.Run(fmt.Sprintf("reload-%d", reload), func(t *testing.T) {
			runner := testcheck.Must(modelcli.OpenRunner(ctx, activatedRoots.Store, paths[0], inference.OpenOptions{}))(t)
			defer func() {
				if err := runner.Close(); err != nil {
					t.Error(err)
				}
			}()
			projection := testcheck.Must(projector.OpenSession(ctx, paths[1], projector.OpenOptions{CUDA: true, MediaPreprocess: activation.Projection.Processor}))(t)
			defer func() {
				if err := projection.Close(); err != nil {
					t.Error(err)
				}
			}()
			trace := &e4bServingTrace{Runner: runner}
			handler := testcheck.Must(New(Config{RuntimePolicy: runner.RuntimePolicy(), MaxConcurrent: 1, MaxTokens: 128, ImageProjector: projection, AudioProjector: projection, VideoFPS: input.Video.FPS, VideoMaxFrames: input.Video.MaxFrames}, trace))(t)
			defer func() {
				if err := handler.Close(); err != nil {
					t.Error(err)
				}
			}()
			memory := func() (devicestats.MemoryStats, devicestats.MemoryStats) {
				t.Helper()
				language := testcheck.Must(runner.DeviceMemoryStats(ctx))(t)
				media := testcheck.Must(projection.DeviceMemoryStats(ctx, false))(t)
				return language, media
			}
			var projectionPeak uint64
			var phaseSample runrecord.ServingHardwareSample
			var requestStarted time.Time
			trace.beforeGenerate = func(callCtx context.Context) error {
				language, err := runner.DeviceMemoryStats(callCtx)
				if err != nil {
					return err
				}
				media, err := projection.DeviceMemoryStats(callCtx, false)
				if err != nil {
					return err
				}
				// Projection finishes before language execution; language live bytes
				// remain fixed throughout this phase. This is not a sum of two peaks.
				projectionPeak = language.CurrentBytes + media.PeakBytes
				return nil
			}
			trace.afterPrompt = func(callCtx context.Context) error {
				language, err := runner.DeviceMemoryStats(callCtx)
				if err != nil {
					return err
				}
				media, err := projection.DeviceMemoryStats(callCtx, false)
				if err != nil {
					return err
				}
				phaseSample = runrecord.ServingHardwareSample{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: uint64(time.Since(requestStarted)), DeviceCurrentBytes: language.CurrentBytes + media.CurrentBytes, DevicePeakBytes: max(projectionPeak, language.PeakBytes+media.CurrentBytes), DeviceAllocations: language.Allocations + media.Allocations}
				return nil
			}
			request := func(test evaluation.ProtocolCase, interrupt string) {
				t.Helper()
				if _, err := projection.DeviceMemoryStats(ctx, true); err != nil {
					t.Fatal(err)
				}
				projectionPeak, trace.generationErr, trace.ids, trace.observationErr = 0, nil, nil, nil
				phaseSample = runrecord.ServingHardwareSample{}
				callCtx, stop := context.WithCancelCause(ctx)
				defer stop(context.Canceled)
				injected := errors.New("injected E4B media consumer failure")
				callbacks := 0
				trace.onToken = nil
				if interrupt != "" {
					trace.onToken = func(modelapi.TokenEvent) error {
						callbacks++
						if interrupt == "cancel" {
							stop(context.Canceled)
							return nil
						}
						return injected
					}
				}
				response := httptest.NewRecorder()
				started := time.Now()
				requestStarted = started
				handler.ServeHTTP(response, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(test.Body)).WithContext(callCtx))
				if trace.observationErr != nil || phaseSample.Stage != runrecord.ServingHardwarePrefill {
					t.Fatalf("missing prefill observation: %v", trace.observationErr)
				}
				if !slices.Equal(trace.ids, test.PromptIDs) {
					t.Fatalf("%s prompt differs from native oracle", test.Name)
				}
				if interrupt != "" {
					want := injected
					if interrupt == "cancel" {
						want = context.Canceled
					}
					if callbacks == 0 || !errors.Is(trace.generationErr, want) {
						t.Fatalf("%s %s did not interrupt actual generation: callbacks=%d err=%v", test.Name, interrupt, callbacks, trace.generationErr)
					}
				} else {
					var result struct {
						Choices []struct {
							Message      struct{ Content string }
							FinishReason string `json:"finish_reason"`
						}
					}
					testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
					if response.Code != http.StatusOK || len(result.Choices) != 1 || result.Choices[0].FinishReason != "stop" || !test.Answers(result.Choices[0].Message.Content) {
						t.Fatalf("%s recovery differs from complete native output: HTTP %d %s", test.Name, response.Code, response.Body.String())
					}
				}
				language, media := memory()
				peak := max(projectionPeak, language.PeakBytes+media.CurrentBytes)
				if projectionPeak == 0 || peak < language.CurrentBytes+media.CurrentBytes {
					t.Fatal("missing or inconsistent device peak")
				}
				t.Logf("mode=%s interrupt=%q wall=%s peak=%d retained=%d allocations=%d", test.Name, interrupt, time.Since(started), peak, language.CurrentBytes+media.CurrentBytes, language.Allocations+media.Allocations)
			}
			for cycle := range 3 {
				for _, test := range cases {
					request(test, "")
					request(test, "cancel")
					request(test, "")
					request(test, "consumer")
					request(test, "")
				}
				language, media := memory()
				retained := devicestats.MemoryStats{CurrentBytes: language.CurrentBytes + media.CurrentBytes, Allocations: language.Allocations + media.Allocations}
				if reload == 0 && cycle == 0 {
					ceiling = retained
				}
				if retained.CurrentBytes > ceiling.CurrentBytes || retained.Allocations > ceiling.Allocations {
					t.Fatalf("six-mode retention grew: baseline=%+v current=%+v", ceiling, retained)
				}
				t.Logf("reload=%d cycle=%d complete six-mode retention=%d allocations=%d", reload, cycle, retained.CurrentBytes, retained.Allocations)
			}
			language, media := memory()
			owned := language.CurrentBytes + media.CurrentBytes
			before := freeDevice()
			testcheck.NoError(t, errors.Join(handler.Close(), projection.Close(), runner.Close()))
			after := freeDevice()
			if after < before || after-before < owned {
				t.Fatalf("close failed to release allocations: free %d -> %d owned=%d", before, after, owned)
			}
			if _, err := projection.DeviceMemoryStats(ctx, false); err == nil {
				t.Fatal("closed projector accepted device observation")
			}
			if _, _, err := runner.Generate(ctx, "closed", modelapi.GenerateOptions{MaxNewTokens: 1}); err == nil {
				t.Fatal("closed runner accepted generation")
			}
			t.Logf("reload=%d released=%d owned=%d", reload, after-before, owned)
		})
		if t.Failed() {
			return
		}
	}
	t.Log("6 modes x 3 reloads x 3 cycles: 162 complete native-matching generations, 54 cancellations, 54 consumer errors; projector and language allocation windows, stable retention and verified release; producer check only, no corpus-quality or promotion credit")
}
