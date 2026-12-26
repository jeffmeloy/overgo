package latentimage

import (
	"context"
	"errors"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/device/hostworker"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// hostPrograms are count programs compiled over one small graph, as a session's sampling holds them.
func hostPrograms(t *testing.T, count int) []*graphruntime.ResidentProgram {
	t.Helper()
	builder := tensor.NewBuilder()
	input := builder.Input("input", dtype.F32, tensor.MustShape(2))
	output := builder.Scale(input, 2)
	testcheck.NoError(t, builder.Err())
	programs := make([]*graphruntime.ResidentProgram, count)
	for index := range programs {
		programs[index] = &graphruntime.ResidentProgram{IndexedGraph: testcheck.Must(executor.CompileIndexed(output))(t)}
	}
	return programs
}

// held counts the programs that still hold their graph, which a release lets go.
func held(programs []*graphruntime.ResidentProgram) int {
	count := 0
	for _, program := range programs {
		if program.Graph != nil {
			count++
		}
	}
	return count
}

// TestCancelledImageCleanupReturnsToBaseline gives an image session's programs and worker back, on a worker that
// holds no card (hostworker): a rotary sampling's hand-over releases the programs the last sampling left, and a
// pipeline's close releases its session and stops its worker (SQA-782). A hand-over whose release is refused keeps the last sampling's programs for the sampling's exit to
// release, where clearing them first had lost them.
func TestCancelledImageCleanupReturnsToBaseline(t *testing.T) {
	t.Run("cancel before opening a session", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		if _, err := NewResidentImagePipeline(ctx, nil, nil, nil, nil, media.SinusoidalProgram{}, "", 0); !errors.Is(err, context.Canceled) {
			t.Fatalf("pipeline ignored cancellation: %v", err)
		}
	})
	for _, tc := range []struct {
		name    string
		refused bool
	}{{"hand-over", false}, {"refused hand-over", true}} {
		t.Run(tc.name, func(t *testing.T) {
			worker := hostworker.New()
			session := graphruntime.NewResidentSessionOn(worker, nil)
			defer func() { testcheck.NoError(t, session.Close()) }()
			programs := hostPrograms(t, 2)
			previous := append([]*graphruntime.ResidentProgram(nil), programs...)
			want := 0
			if tc.refused {
				testcheck.NoError(t, worker.Close())
				want = len(programs)
			}
			err := handOver(session, &previous)
			if (err != nil) != tc.refused || len(previous) != want || held(programs) != want {
				t.Fatalf("hand-over returned %v with %d outstanding and %d held, want %d", err, len(previous), held(programs), want)
			}
		})
	}
	t.Run("owned encoder", func(t *testing.T) {
		worker := hostworker.New()
		encoder := new(PictureEncoder)
		encoder.session, encoder.owned = graphruntime.NewResidentSessionOn(worker, nil), true
		for range 2 {
			testcheck.NoError(t, encoder.Close())
		}
		if err := worker.Do(t.Context(), func(*device.State) error { return nil }); err == nil {
			t.Fatal("the encoder kept its own worker running")
		}
	})
	t.Run("pipeline close", func(t *testing.T) {
		worker := hostworker.New()
		pipeline := &ResidentImagePipeline{runtime: graphruntime.NewResidentSessionOn(worker, nil)}
		sections := newPictureSections("", 1, 1, pipeline.runtime)
		program := hostPrograms(t, 1)[0]
		sections.encoder = &PictureEncoder{program: program}
		sections.encoder.session = pipeline.runtime
		for range 2 {
			testcheck.NoError(t, sections.close())
			testcheck.NoError(t, worker.Do(t.Context(), func(*device.State) error { return nil }))
		}
		if program.Graph != nil {
			t.Fatal("borrowed encoder retained its graph")
		}
		for range 2 {
			testcheck.NoError(t, pipeline.Close())
		}
		if err := worker.Do(t.Context(), func(*device.State) error { return nil }); err == nil {
			t.Fatal("the pipeline's worker still runs after its close")
		}
		if pipeline.runtime != nil {
			t.Fatal("the pipeline holds its session after its close")
		}
	})
}
