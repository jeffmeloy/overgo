//go:build modeltest

package inference

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/modelapi"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// windowExperts leaves each expert where it lies. A zero mask asks the
// captured window to compute even the mapped experts on the card, just
// like a one-shot lookup. All later windows use the ordinary owner.
type windowExperts struct {
	executor.ExpertBanks
	mask   driver.DevicePtr
	groups int
}

func (w *windowExperts) ExpertsOnHost(state *device.State, nodes []*tensor.Tensor) (driver.DevicePtr, error) {
	flags, err := w.ExpertBanks.ExpertsOnHost(state, nodes)
	w.groups++
	if w.mask != 0 {
		return w.mask, err
	}
	return flags, err
}

// replayFirstWindowFeedback holds the first window's
// expert products fixed when comparing lookup and feedback. A separate
// control repeats feedback with the normal split between CPU and GPU.
func replayFirstWindowFeedback(t *testing.T, r *Runner) {
	t.Helper()
	ctx := t.Context()
	if !r.windowsPlainDecode() {
		t.Fatal("the plain decode no longer uses verify windows")
	}
	text := testcheck.Must(r.FormatChatWithOptions([]modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: "Explain how a refrigerator keeps food cold."}}, modelapi.ChatFormatOptions{AddGenerationPrompt: true}))(t)
	prompt := testcheck.Must(r.promptTokenIDs(text, modelapi.GenerateOptions{}))(t)
	h := testcheck.Must(r.lockOpen())(t)
	defer r.mu.Unlock()
	_, err := releasePromptCaches(ctx, h.detachPromptCaches())
	testcheck.NoError(t, err)
	plan := testcheck.Must(r.decodeStepPlan(true, 0))(t)
	plan.rows = true
	buffer := testcheck.Must(h.cuda.AllocateFixedDeviceBuffer(ctx, f32Bytes+uint64(r.spec.ExpertCount)))(t)
	defer func() { testcheck.NoError(t, buffer.Release(ctx)) }()
	pick := testcheck.Must(buffer.Value(tensor.MustShape(1)))(t)
	mask := pick.Pointer + f32Bytes
	testcheck.NoError(t, h.cuda.WriteDeviceBytes(ctx, []executor.DeviceBytes{{Pointer: mask, Data: make([]byte, r.spec.ExpertCount)}}))

	const outputs = 49
	type continuation struct {
		rows   [outputs][]float32
		tokens [outputs]tokenizer.TokenID
	}
	var control, mixed continuation
	var placed []bool
	run := func(name string, feedback, split bool, record *continuation) {
		t.Helper()
		past, _, err := h.readDevicePromptLocked(ctx, plan, prompt, 0, outputs, nil, nil, false)
		testcheck.NoError(t, err)
		testcheck.NoError(t, h.cuda.ReleasePromptMemory(ctx))
		live := testcheck.Must(h.liveDeviceCache(ctx, past))(t)
		defer func() { testcheck.NoError(t, live.Release(ctx)) }()
		if live == past || past.Selection.Pointer == 0 || live.Selection.Pointer != 0 {
			t.Fatal("expected a prompt pick and a fresh lookup window")
		}
		if feedback {
			live.Selection = pick
			testcheck.NoError(t, h.cuda.CopyDeviceRanges(ctx, []executor.DeviceRangeCopy{{Source: past.Selection.Pointer, Target: pick.Pointer, Bytes: f32Bytes}}))
		}
		testcheck.NoError(t, past.Release(ctx))
		if placed == nil {
			placed = strataPlacement(r)
			if !slices.Contains(placed, true) || !slices.Contains(placed, false) {
				t.Fatal("expected mixed expert placement")
			}
		}
		if !slices.Equal(placed, strataPlacement(r)) {
			t.Fatalf("%s moved experts at prompt read", name)
		}
		firstRow, firstPick := -1, -1
		var maxChange float64
		before := testcheck.Must(h.worker.ExecutionStats())(t)
		for step := range outputs {
			if step > 0 {
				if step > 1 {
					testcheck.NoError(t, h.forcePick(ctx, live, control.tokens[step-1]))
				}
				previous := live
				next := func() *deviceKVCache {
					if step == 1 && feedback {
						owner := &windowExperts{ExpertBanks: h.rawWeights}
						if !split {
							owner.mask = mask
						}
						testcheck.NoError(t, h.cuda.SetExpertBanks(owner))
						defer func() {
							testcheck.NoError(t, h.cuda.SetExpertBanks(h.rawWeights))
							if owner.groups == 0 {
								t.Error("first window never bound expert flags")
							}
						}()
					}
					return testcheck.Must(h.forwardDeviceWindowLocked(ctx, plan, []tokenizer.TokenID{control.tokens[step-1]}, previous))(t)
				}()
				live = next
				testcheck.NoError(t, previous.Release(ctx))
			}
			if len(live.Logits) != int(r.spec.VocabularySize) || live.Selected != greedyTokenID(live.Logits) {
				t.Fatalf("%s step %d: incomplete logits or wrong pick", name, step)
			}
			want := &control
			if split && step > 0 {
				want = &mixed
			}
			if record != nil {
				record.rows[step], record.tokens[step] = slices.Clone(live.Logits), live.Selected
			}
			if live.Selected != control.tokens[step] && firstPick < 0 {
				firstPick = step
			}
			for token, x := range live.Logits {
				a := control.rows[step][token]
				if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) || math.Float32bits(x) != math.Float32bits(want.rows[step][token]) {
					t.Fatalf("%s step %d logit %d: got %g want %g", name, step, token, x, want.rows[step][token])
				}
				if math.Float32bits(a) != math.Float32bits(x) && firstRow < 0 {
					firstRow = step
				}
				maxChange = max(maxChange, math.Abs(float64(x)-float64(a)))
			}
		}
		after := testcheck.Must(h.worker.ExecutionStats())(t)
		graphs := after.GraphLaunches - before.GraphLaunches
		t.Logf("%s: graphs %d kernels %d first changed row %d pick %d max change %g", name, graphs, after.KernelLaunches-before.KernelLaunches, firstRow, firstPick, maxChange)
		wantGraphs := uint64(outputs - 2)
		if feedback {
			wantGraphs++
		}
		if !slices.Equal(placed, strataPlacement(r)) || graphs != wantGraphs {
			t.Errorf("%s changed placement or did not exercise the requested graph path", name)
		}
	}
	run("lookup", false, false, &control)
	run("mixed", true, true, &mixed)
	run("feedback", true, false, nil)
	run("mixed repeat", true, true, nil)
	run("lookup repeat", false, false, nil)
}
