//go:build cudatest

package device

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

const contextAdmissionProbeEnvironment = "OVERGO_TEST_CONTEXT_ADMISSION"

// contextAdmissionDeath is the status a consumer told to die exits with, its context open and its bytes held: no test
// process ends with it otherwise (a failed test binary exits 1, a panicking one 2).
const contextAdmissionDeath = 3

// TestCUDAContextSharedAdmission holds the card's turn as a landing holds it for its lanes (card-handover/lane-turn), and
// runs CUDA processes that ride on its place: two hold contexts side by side, each allocating, executing and counting
// its own bytes alone; one's death leaves the other working; the card refuses what it cannot hold; and a third admits,
// checks and closes beside the second. How a process queues for a turn another holds is processcontrol's own test
// (TestOneCardTurnQueuesEveryUser), on a turn of its own, since a lane's tests ride on the turn its landing holds.
func TestCUDAContextSharedAdmission(t *testing.T) {
	if role := os.Getenv(contextAdmissionProbeEnvironment); role != "" {
		runContextAdmissionConsumer(t, role)
		return
	}
	release := testcheck.Must(processcontrol.TakeTurn(testcheck.Must(driver.CardTurnOf(0))(t), "TestCUDAContextSharedAdmission", os.Stderr))(t)
	t.Cleanup(func() { testcheck.NoError(t, release()) })
	// Each consumer is this binary again, started through processcontrol, so a covered run names it and reads what it
	// executed; its input and output are pipes of its own, whose ends this process holds.
	start := func(role string) (*processcontrol.Supervised, io.WriteCloser, *bufio.Reader) {
		t.Helper()
		childInput, input, inputErr := os.Pipe()
		output, childOutput, outputErr := os.Pipe()
		testcheck.NoError(t, errors.Join(inputErr, outputErr))
		command := testcheck.Must(processcontrol.Start(t.Context(), processcontrol.Command{
			Path: os.Args[0], Args: []string{"-test.run=^TestCUDAContextSharedAdmission$", "-test.timeout=0"},
			Env: append(os.Environ(), contextAdmissionProbeEnvironment+"="+role), Stdin: childInput, Stdout: childOutput, Stderr: os.Stderr,
		}))(t)
		testcheck.NoError(t, childInput.Close())
		go func() { <-command.Done(); _ = childOutput.Close() }()
		t.Cleanup(func() {
			_ = input.Close()
			_ = command.Terminate()
			_, _ = command.Wait(context.Background())
			_ = output.Close()
		})
		return command, input, bufio.NewReader(output)
	}
	ended := func(command *processcontrol.Supervised) {
		t.Helper()
		if receipt, err := command.Wait(t.Context()); err != nil || receipt.ExitCode != 0 {
			t.Fatalf("CUDA process ended %d: %v", receipt.ExitCode, err)
		}
	}
	expect := func(output *bufio.Reader, want string) {
		t.Helper()
		line, err := output.ReadString('\n')
		if err != nil || strings.TrimSpace(line) != want {
			t.Fatalf("CUDA process: got %q, want %q: %v", line, want, err)
		}
	}
	probe := func(role string) {
		t.Helper()
		command, input, output := start(role)
		expect(output, "verified")
		_ = input.Close()
		if _, err := io.Copy(io.Discard, output); err != nil {
			t.Fatal(err)
		}
		ended(command)
	}
	one, inputOne, outputOne := start("shared")
	expect(outputOne, "admitted")
	// A second context is admitted beside the first, both riding on this test's turn.
	two, inputTwo, outputTwo := start("shared")
	expect(outputTwo, "admitted")
	if _, err := io.WriteString(inputOne, "check\n"); err != nil {
		t.Fatal(err)
	}
	expect(outputOne, "checked")
	// The first's death leaves the second working: told to die, it exits where it stands, its context open and its
	// bytes held. It ends by its own hand because a covered test binary writes its counters only as it exits, and one
	// that is killed leaves none, so its test's executed record would never be complete.
	if _, err := io.WriteString(inputOne, "die\n"); err != nil {
		t.Fatal(err)
	}
	if receipt, err := one.Wait(t.Context()); err != nil || receipt.ExitCode != contextAdmissionDeath {
		t.Fatalf("CUDA consumer death was not injected: it ended %d: %v", receipt.ExitCode, err)
	}
	_ = inputOne.Close()
	if _, err := io.WriteString(inputTwo, "check\n"); err != nil {
		t.Fatal(err)
	}
	expect(outputTwo, "checked")
	if _, err := io.WriteString(inputTwo, "release\n"); err != nil {
		t.Fatal(err)
	}
	expect(outputTwo, "released")
	probe("shared-probe")
	_ = inputTwo.Close()
	if _, err := io.Copy(io.Discard, outputTwo); err != nil {
		t.Fatal(err)
	}
	ended(two)
	t.Log("CUDA contexts riding on one card turn allocate and execute side by side; one's death leaves the other working; physical capacity refusal; process-local byte accounting; context closure and readmission")
}

func runContextAdmissionConsumer(t *testing.T, role string) {
	t.Helper()
	worker, err := New(0)
	testcheck.NoError(t, err)
	defer worker.Close()
	values := []float32{3.5, 3.5}
	var pointer driver.DevicePtr
	err = worker.Do(t.Context(), func(state *State) error {
		var err error
		pointer, err = state.Driver.MemAlloc(uint64(len(driver.Bytes(values))))
		if err != nil {
			return err
		}
		_, total, err := state.Driver.MemInfo()
		if err != nil {
			return err
		}
		oversized, err := state.Driver.MemAlloc(total + 1)
		if oversized != 0 {
			_ = state.Driver.MemFree(oversized)
		}
		if !driver.IsOutOfMemory(err) || oversized != 0 {
			return fmt.Errorf("physical capacity refusal: pointer=%d error=%v", oversized, err)
		}
		return nil
	})
	testcheck.NoError(t, err)
	check := func() {
		t.Helper()
		err := worker.Do(t.Context(), func(state *State) error {
			if err := state.Driver.MemsetD32Async(pointer, math.Float32bits(values[0]), uint64(len(values)), state.Stream); err != nil {
				return err
			}
			if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
				return err
			}
			actual := make([]float32, len(values))
			if err := state.Driver.MemcpyDtoH(driver.Bytes(actual), pointer); err != nil {
				return err
			}
			for i := range values {
				if actual[i] != values[i] {
					return fmt.Errorf("CUDA value %d: %g != %g", i, actual[i], values[i])
				}
			}
			stats := state.Driver.MemoryStats()
			bytes := uint64(len(driver.Bytes(values)))
			if stats.CurrentBytes != bytes || stats.PeakBytes != bytes {
				return fmt.Errorf("another process changed local allocation accounting: %+v", stats)
			}
			return nil
		})
		testcheck.NoError(t, err)
	}
	check()
	if role == "shared-probe" {
		testcheck.NoError(t, worker.Do(t.Context(), func(state *State) error { return state.Driver.MemFree(pointer) }))
		testcheck.NoError(t, worker.Close())
		fmt.Println("verified")
		return
	}
	fmt.Println("admitted")
	input := bufio.NewScanner(os.Stdin)
	for input.Scan() {
		switch input.Text() {
		case "check":
			check()
			fmt.Println("checked")
		case "die":
			os.Exit(contextAdmissionDeath)
		case "release":
			testcheck.NoError(t, worker.Do(t.Context(), func(state *State) error { return state.Driver.MemFree(pointer) }))
			testcheck.NoError(t, worker.Close())
			fmt.Println("released")
		default:
			t.Fatalf("unknown CUDA probe control %q", input.Text())
		}
	}
	testcheck.NoError(t, input.Err())
}
