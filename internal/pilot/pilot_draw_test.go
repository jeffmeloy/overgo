package pilot

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestPilotDrawsPairDevelopmentArmsAndResume exercises exact native parity,
// a cancelled panel, a failed draw and resume with no second execution.
func TestPilotDrawsPairDevelopmentArmsAndResume(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	q, r := pilotFixture(t)
	c := SliceCase{Name: "c", Prompt: "blue cube", Seed: 2}
	id := testcheck.Must(artifact.JSONID(artifact.KindEvidence, c))(t)
	r.Development[0].Case = id
	q.slice.Declaration.Families[2].Cases[0] = id
	store, env := pilotStore(t, &q, r)
	captured := testcheck.Must(q.CapturePilots(ctx, store, planTestCommit, env, pilotOffset(0), pilotOffset(10)))(t)
	pool := testcheck.Must(q.SolvePilot(ctx, store, planTestCommit, captured))(t)
	check := func(int, []int, []float32) error { return nil }
	projection := testcheck.Must(q.ConditionPilots(ctx, store, planTestCommit, pool.Input, check))(t)
	if _, err := q.openDraws(ctx, store, pool.Input, check); err == nil {
		t.Fatal("accepted fit as projection")
	}
	panel := testcheck.Must(q.openDraws(ctx, store, projection.Input, check))(t)
	input := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "pilot-fixture-input.v1"), map[string]any{"prompt": c.Prompt, "seed": 1, "width": 32}))(t)
	raw, _, _, err := media.EncodeUnitRGBPNG([]float32{0, 1, 0}, 1, 1)
	testcheck.NoError(t, err)
	image := testcheck.Must((artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: media.PNGMediaType, Schema: "test/png"}).ContentBytes(raw))(t)
	testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "native-witness", Contents: []artifact.Content{input, image}}))(t)
	m := evaluation.MediaInput{Content: image.Descriptor.ID, Request: input.Descriptor.ID}
	judged := []evaluation.MediaInput{m, m}
	requests := testcheck.Must(panel.requestsForDraws(ctx, store, []SliceCase{c}, judged))(t)
	c.Seed++
	if _, err := panel.requestsForDraws(ctx, store, []SliceCase{c}, judged); err == nil {
		t.Fatal("changed seed accepted")
	}
	sub, cancel := context.WithCancel(ctx)
	defer cancel()
	calls := 0
	draw := func(_ context.Context, p PilotPicture) (artifact.Content, uint64, time.Duration, error) {
		calls++
		wantSeed := 2
		if p.Index == 1 {
			wantSeed = 1
		}
		var req map[string]any
		testcheck.NoError(t, json.Unmarshal(p.Request, &req))
		if req["prompt"] != "blue cube" || req["seed"] != float64(wantSeed) || req["width"] != float64(32) || p.Total != 1+len(pool.Pool) {
			t.Fatal("input drift", req, p)
		}
		if p.Index <= 2 && (!slices.Equal(p.Positive.Hidden, []float32{-1, 13, -2}) || !slices.Equal(p.Negative.Hidden, []float32{-1, 10, -2})) {
			t.Fatal("changed native or swapped conditioning")
		}
		switch p.Index {
		case 2:
			cancel()
		case 3:
			return artifact.Content{}, 2, time.Nanosecond, errors.New("fixture failed")
		}
		return image, 2, time.Nanosecond, nil
	}
	bad := slices.Clone(requests)
	gpu := env
	gpu.Backend = "cuda"
	gpu = testcheck.Must(runrecord.NewEnvironment(gpu))(t)
	if _, err := panel.render(ctx, store, planTestCommit, gpu, requests, draw); err == nil || calls != 0 {
		t.Fatal("spent a draw without identifying the decoder library", calls, err)
	}
	bad[0].witness = testutil.ArtifactID(t, artifact.KindOutput, "wrong")
	if _, err := panel.render(ctx, store, planTestCommit, env, bad, draw); err == nil || calls != 1 {
		t.Fatal("spent search after a parity miss", calls, err)
	}
	partial, err := panel.render(sub, store, planTestCommit, env, requests, draw)
	if !errors.Is(err, context.Canceled) || calls != 2 || len(partial.Draws) != 1 {
		t.Fatal("lost prefix", partial, calls, err)
	}
	result := testcheck.Must(panel.render(ctx, store, planTestCommit, env, requests, draw))(t)
	if result.Witness != partial.Witness || result.Draws[0] != partial.Draws[0] || result.Witness.Request == result.Draws[0].Request || len(result.Draws) != len(pool.Pool) || calls != 1+len(panel.branches) {
		t.Fatalf("incomplete or repeated panel %+v, %d executions for %d branches", result, calls, len(panel.branches))
	}
	for i, d := range result.Draws {
		if d.Arm != pool.Pool[i].Name || d.Case != id || d.Seed != 2 || d.Request != result.Draws[0].Request || d.Device != time.Nanosecond || d.Peak != 2 {
			t.Fatal("unpaired draw", d)
		}
		run := testcheck.Must(runrecord.RequireExactRun(ctx, store, d.Run))(t)
		if !slices.Contains(run.Inputs, projection.Arms[i].Rows) || !slices.Contains(run.Inputs, panel.stage) {
			t.Fatal("missing projection dependencies")
		}
		if i == 1 && (d.Failure != "fixture failed" || d.Image.Valid() || run.Outcome != runrecord.OutcomeFailed) {
			t.Fatal("failure dropped", d)
		}
	}
	limitedPanel := panel
	limitedPanel.budget = time.Nanosecond
	limited, err := limitedPanel.render(ctx, store, planTestCommit, env, requests, draw)
	if err == nil || !strings.Contains(err.Error(), "budget") || len(limited.Draws) != 1 || limited.Draws[0] != result.Draws[0] {
		t.Fatalf("cached first attempt did not consume the one-draw budget: %+v %v", limited, err)
	}
	again := testcheck.Must(panel.render(ctx, store, planTestCommit, env, requests, draw))(t)
	if calls != 1+len(panel.branches) || !reflect.DeepEqual(again, result) {
		t.Fatal("replay changed costs or repeated work", calls)
	}
	testcheck.NoError(t, panel.confirmDraws(ctx, store, requests, result))
	again.Draws[0].Device++
	if err := panel.confirmDraws(ctx, store, requests, again); err == nil {
		t.Fatal("judge accepted a changed draw cost")
	}
	prior := testcheck.Must(panel.earlierFailures(ctx, store, result))(t)
	if len(prior) != 0 {
		t.Fatal("a failure inside the panel was counted twice")
	}
	earlier := testcheck.Must(panel.earlierFailures(ctx, store, partial))(t)
	if len(earlier) != 1 || earlier[result.Draws[1].Run.String()].Failure != "fixture failed" {
		t.Fatal("lost failure charge outside the current attempt", earlier)
	}
	t.Run("lost publication", func(t *testing.T) {
		// A new build completes its witness, then loses the first search
		// image after admission. Only that position may be closed.
		build := strings.Repeat("a", 40)
		d := result.Draws[0]
		source := drawSource{panel.stage, projection.Arms[0].Rows, d.Case, d.Request, build, env.ID}
		op := testcheck.Must(artifact.JSONContent(drawInput, source))(t)
		stage := testcheck.Must(runrecord.PublishStageReceipt(ctx, store, runrecord.StageReceipt{Recipe: panel.recipe, Operation: op.Descriptor.ID, Node: drawNode, State: runrecord.StageRunning, Attempt: 1}, []artifact.Content{op}, nil))(t)
		calls := 0
		render := func(_ context.Context, p PilotPicture) (artifact.Content, uint64, time.Duration, error) {
			calls++
			if p.Index == 2 {
				t.Fatal("redrew the lost position")
			}
			return image, 2, time.Nanosecond, nil
		}
		partial, stopped := panel.render(ctx, store, build, env, requests, render)
		if stopped == nil || calls != 1 {
			t.Fatal("missed interruption", stopped)
		}
		log := fmt.Sprintf("pilot image 2/%d, device 1.25s, peak 1024 bytes, error <nil>\n%s: %s: read 0 of 248 bytes\n", len(pool.Pool)+1, overgodb.ErrStaleContent, stage.ID)
		for _, bad := range []string{log + "continued\n", strings.Replace(log, "1.25s", "-1s", 1), strings.Replace(log, "1024", "0", 1)} {
			if _, err := lostDraw(bad); err == nil {
				t.Fatal("accepted a partial or invalid log")
			}
		}
		p := testcheck.Must(lostDraw(log))(t)
		bad := p
		bad.index++
		if _, err := bad.closeLost(ctx, store, stage, source, partial, stopped); err == nil {
			t.Fatal("closed a different position")
		}
		lost := testcheck.Must(p.closeLost(ctx, store, stage, source, partial, stopped))(t)
		finished := testcheck.Must(panel.render(ctx, store, build, env, requests, render))(t)
		again := testcheck.Must(p.closeLost(ctx, store, stage, source, finished, nil))(t)
		if lost != again || finished.Draws[0] != lost || lost.Image.Valid() || !strings.Contains(lost.Failure, "lower bounds") || lost.Device != 1250*time.Millisecond || lost.Peak != 1024 || lost.Wall != lost.Device || lost.CPU != 0 {
			t.Fatal("lost expense or changed outcome", lost, again)
		}
	})
}
