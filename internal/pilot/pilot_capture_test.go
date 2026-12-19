package pilot

import (
	"context"
	"errors"
	"fmt"
	"math"
	"reflect"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestPilotCaptureResumesTheMissingTower checks the complete receipt lifecycle without a GPU.
func TestPilotCaptureResumesTheMissingTower(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	env := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: "fixture", OS: "fixture", Arch: "fixture", Device: "fixture", Backend: "fixture", Driver: "fixture"}))(t)
	testcheck.NoError(t, env.Publish(ctx, store, "pilot-test"))
	q := QualifiedRelease{baseline: testutil.ArtifactID(t, artifact.KindProfile, "baseline"), donorWidth: 1, nativeWidth: 2}
	d := &q.slice.Declaration
	d.Kernels = testutil.ArtifactID(t, artifact.KindFile, "kernels")
	d.Control.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "donor")
	d.Native.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "native")
	pair := func(id int, content bool) pilotPair {
		return pilotPair{Donor: pilotSequence{[]int{id}, []int{1}}, Native: pilotSequence{[]int{id + 10}, []int{1}}, TokenAlignment: composition.TokenAlignment{Pairs: [][2]int{{0, 0}}, Content: []bool{content}}}
	}
	r := pilotRequests{Baseline: q.baseline, Negative: pair(1, false), Fit: []pilotPair{pair(2, true)}, Development: []pilotPair{pair(3, true)}}
	input := testcheck.Must(artifact.JSONContent(requestContract, r))(t)
	q.requests = input.Descriptor.ID
	testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "test/pilot", Contents: []artifact.Content{input}, Artifacts: []artifact.Descriptor{{ID: d.Control.Recipe}, {ID: d.Native.Recipe}}}))(t)
	const build = "0123456789abcdef0123456789abcdef01234567"
	encode := func(width int, rows [][]float32) captureEncoder {
		return func(_ context.Context, seq [][]int) ([][]float32, uint64, time.Duration, error) {
			base := (width - 1) * 10
			if !reflect.DeepEqual(seq, [][]int{{base + 1}, {base + 2}, {base + 3}}) {
				t.Fatalf("wrong requests %v", seq)
			}
			return rows, 1, time.Nanosecond, nil
		}
	}
	donor := encode(1, [][]float32{{1}, {2}, {3}})
	for i, rows := range [][][]float32{nil, {{1, 2}, {3}, {5, 6}}, {{1, 2}, {3, 4}, {5, float32(math.Inf(1))}}} {
		costs, err := q.CapturePilots(ctx, store, build, env, donor, encode(2, rows))
		if err == nil || len(costs) != 2 || !costs[1].Stage.Valid() || costs[0].Reused != (i > 0) {
			t.Fatalf("invalid capture %d: %+v %v", i, costs, err)
		}
		donor = nil
	}
	got := testcheck.Must(q.CapturePilots(ctx, store, build, env, nil, encode(2, [][]float32{{1, 2}, {3, 4}, {5, 6}})))(t)
	if !got[0].Reused || got[1].Reused || got[1].Attempts != 4 || got[0].Attempts != 1 || got[1].FitPositions != 1 || got[1].Positions != 3 {
		t.Fatalf("lost roles or failed attempt: %+v", got)
	}
	got[1].Reused = true
	replay := testcheck.Must(q.CapturePilots(ctx, store, build, env, nil, nil))(t)
	if !reflect.DeepEqual(replay, got) {
		t.Fatalf("changed on replay: %+v %+v", got, replay)
	}
	p := drawPanel{pool: PilotSolve{Captures: replay, Wall: time.Second}, report: PilotConditioning{Wall: time.Second}}
	total := testcheck.Must(p.preparation(ctx, store))(t)
	if total.Failures != 3 || total.Device != 5*time.Nanosecond || total.Wall <= 2*time.Second || total.Peak != 1 {
		t.Fatal("lost a failed capture charge", total)
	}
	p.pool.Captures[1].Attempts--
	if _, err := p.preparation(ctx, store); err == nil {
		t.Fatal("accepted a truncated attempt count")
	}
	if _, err := q.CapturePilots(ctx, store, "1123456789abcdef0123456789abcdef01234567", env, nil, nil); err == nil {
		t.Fatal("reused captures under another build")
	}
	q.baseline = testutil.ArtifactID(t, artifact.KindProfile, "stale")
	if _, err := q.CapturePilots(ctx, store, build, env, nil, nil); err == nil {
		t.Fatal("reused captures for a changed baseline")
	}
}

// TestPilotCaptureBindsRowsToFrozenRequests checks a processor reusing its token and byte buffers.
func TestPilotCaptureBindsRowsToFrozenRequests(t *testing.T) {
	t.Parallel()
	ids, ends := []int{4, 5}, []int{1, 2}
	processor := pilotEncoder(func(string) (string, []int, []int, error) { return "ok", ids, ends, nil })
	_, seq, err := processor.read("ok")
	testcheck.NoError(t, err)
	ids[0], ends[0] = 9, 2
	if seq.IDs[0] != 4 || seq.Ends[0] != 1 {
		t.Fatal("later tokenization changed the rows of a frozen request")
	}
}

// CapturePilots runs the smaller donor first and preserves both roles and the negative control.
func (q QualifiedRelease) CapturePilots(ctx context.Context, store artifact.Repository, build string, env runrecord.Environment, donor, native captureEncoder) ([]PilotCapture, error) {
	requests, err := artifact.RequireJSON[pilotRequests](ctx, store, requestContract, q.requests)
	if err != nil || requests.Baseline != q.baseline || !q.baseline.Valid() || build == "" || env.ValidateIdentity() != nil {
		return nil, errors.Join(err, errors.New("evaluation: unbound conditioning requests"))
	}
	d := q.slice.Declaration
	source := captureSource{Requests: q.requests, Kernels: d.Kernels, Environment: env.ID, Build: build}
	var captures []PilotCapture
	for _, side := range []struct {
		recipe artifact.ID
		width  int
		run    captureEncoder
	}{{d.Control.Recipe, q.donorWidth, donor}, {d.Native.Recipe, q.nativeWidth, native}} {
		source.Recipe, source.Width = side.recipe, side.width
		seq, fit := requests.sequences(side.recipe == d.Control.Recipe)
		cost, err := source.capture(ctx, store, env, seq, fit, side.run)
		captures = append(captures, cost)
		if err != nil {
			return captures, fmt.Errorf("evaluation: capture %s stage %s: %w", side.recipe, cost.Stage, err)
		}
	}
	return captures, nil
}
