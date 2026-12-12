package latentimage

import (
	"context"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/device/hostworker"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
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

// TestCancelledImageCleanupReturnsToBaseline gives an image session's programs and worker back under a cancelled
// request, on a worker that holds no card (hostworker): a rotary sampling's hand-over releases the programs the
// last sampling left, and a pipeline's close releases its session and stops its worker, each as an uncancelled one
// would (SQA-782). A hand-over whose release is refused keeps the last sampling's programs for the sampling's exit to
// release, where clearing them first had lost them.
func TestCancelledImageCleanupReturnsToBaseline(t *testing.T) {
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	t.Run("hand-over", func(t *testing.T) {
		worker := hostworker.New()
		session := graphruntime.NewResidentSessionOn(worker, nil)
		defer func() { testcheck.NoError(t, session.Close(t.Context())) }()
		programs := hostPrograms(t, 2)
		previous := append([]*graphruntime.ResidentProgram(nil), programs...)
		testcheck.NoError(t, handOver(canceled, session, &previous))
		if len(previous) != 0 || held(programs) != 0 {
			t.Fatalf("a cancelled hand-over left %d programs to release and %d holding their graphs; want none", len(previous), held(programs))
		}
	})
	t.Run("refused hand-over", func(t *testing.T) {
		worker := hostworker.New()
		session := graphruntime.NewResidentSessionOn(worker, nil)
		testcheck.NoError(t, worker.Close())
		programs := hostPrograms(t, 2)
		previous := append([]*graphruntime.ResidentProgram(nil), programs...)
		if err := handOver(t.Context(), session, &previous); err == nil {
			t.Fatal("a hand-over on a stopped worker succeeded")
		}
		if len(previous) != len(programs) || held(programs) != len(programs) {
			t.Fatalf("a refused hand-over left %d of %d programs to release; want all kept for the sampling's exit", len(previous), len(programs))
		}
	})
	t.Run("pipeline close", func(t *testing.T) {
		worker := hostworker.New()
		pipeline := &ResidentImagePipeline{runtime: graphruntime.NewResidentSessionOn(worker, nil)}
		testcheck.NoError(t, pipeline.Close(canceled))
		if err := worker.Do(t.Context(), func(*device.State) error { return nil }); err == nil {
			t.Fatal("the pipeline's worker still runs after a cancelled close")
		}
		if pipeline.runtime != nil {
			t.Fatal("the pipeline holds its session after a cancelled close")
		}
	})
}
