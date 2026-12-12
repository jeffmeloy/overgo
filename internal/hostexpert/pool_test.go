package hostexpert

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
)

// TestPoolRunsWithoutItsWorkers holds a pool's caller to never waiting for a worker to be scheduled: a pool whose
// workers never run still runs every task of a run, spinning or not, with its first failure, and starts and stops
// spinning, all on the caller alone. A pool whose caller waits for its workers never returns here.
func TestPoolRunsWithoutItsWorkers(t *testing.T) {
	const workers, tasks = 4, 10
	p := &Pool{workers: workers, batches: make(chan *batch, poolWakeups*workers)}
	for _, spin := range []bool{false, true, true, false} {
		p.Spin(spin)
		var ran atomic.Int64
		failure := errors.New("task 3")
		err := p.run(tasks, func(task int) error {
			ran.Add(1)
			if task == 3 {
				return failure
			}
			return nil
		})
		if !errors.Is(err, failure) || ran.Load() != tasks {
			t.Fatalf("a run without its workers ran %d of %d tasks and answered %v", ran.Load(), tasks, err)
		}
	}
	p.Spin(false)
}

// TestSuccessfulBatchTasksAllocateNothingAndKeepFirstError holds a pool's successful runs to no allocation after the
// first, waiting and spinning: a bare batch of tasks, a layer and a window's activations. A run made a batch, its
// layer's phases closures and the variables they shared, and every task an error on the heap, failing or not: 63
// allocations a decode token's layer. A run still answers its first failure, a run after a failed one none, and two
// pools run side by side answer each its own.
func TestSuccessfulBatchTasksAllocateNothingAndKeepFirstError(t *testing.T) {
	pool := NewPool(4)
	defer pool.Close()
	experts := testExperts(t, testFormats[0], []int{1, 2})
	values, blocks := make([][]float32, splitParts), make([][]byte, splitParts)
	for row := range values {
		values[row], blocks[row] = make([]float32, testHidden), make([]byte, Q8KBytes(testHidden))
	}
	succeed := func(int) error { return nil }
	var failure error
	runs := []struct {
		name string
		run  func()
	}{
		{"a batch", func() { failure = pool.run(tokensPerKernel*pool.workers, succeed) }},
		{"a layer", func() { failure = pool.Layer(experts, testFormats[0], testHidden, testIntermediate, silu) }},
		{"a window's activations", func() { failure = pool.QuantizeQ8K(values, blocks) }},
	}
	for _, spin := range []bool{false, true} {
		pool.Spin(spin)
		for _, run := range runs {
			if allocations := testing.AllocsPerRun(tokensPerKernel, run.run); allocations != 0 {
				t.Errorf("%s, spinning %v: %v allocations a run", run.name, spin, allocations)
			}
			if failure != nil {
				t.Fatalf("%s, spinning %v: %v", run.name, spin, failure)
			}
		}
	}
	pool.Spin(false)

	const tasks = 10
	alone := &Pool{workers: 4, batches: make(chan *batch, poolWakeups*4)}
	first, second := errors.New("task 3"), errors.New("task 7")
	err := alone.run(tasks, func(task int) error {
		switch task {
		case 3:
			return first
		case 7:
			return second
		}
		return nil
	})
	if !errors.Is(err, first) {
		t.Fatalf("tasks 3 and 7 failed in turn and the run answered %v", err)
	}
	if err := alone.run(tasks, succeed); err != nil {
		t.Fatalf("a run after a failed one answered %v", err)
	}

	var sides sync.WaitGroup
	for side := range splitParts {
		sides.Go(func() {
			pool := NewPool(4)
			defer pool.Close()
			for failing := range tasks {
				err := fmt.Errorf("side %d, task %d", side, failing)
				if answer := pool.run(tasks, func(task int) error {
					if task == failing {
						return err
					}
					return nil
				}); !errors.Is(answer, err) {
					t.Errorf("side %d: task %d failed and the run answered %v", side, failing, answer)
				}
				if answer := pool.run(tasks, succeed); answer != nil {
					t.Errorf("side %d: a run after task %d failed answered %v", side, failing, answer)
				}
			}
		})
	}
	sides.Wait()
}
