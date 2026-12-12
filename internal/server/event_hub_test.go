package server

import (
	"context"
	"sync/atomic"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestEventHubFansOutOnce holds the workbench's events to one fan-out: the
// operation manager notifies one hub, every stream sees each transition in
// order through to the last, the sessions those transitions changed are
// computed at most once per transition whatever the number of streams and
// reach every stream after the last one, and a stream a queue behind is told
// to resync instead of silently losing a transition.
func TestEventHubFansOutOnce(t *testing.T) {
	t.Parallel()
	hub := newEventHub()
	defer hub.close()
	var sessions atomic.Int64
	hub.pump(func() runtimeSessionsResponse { sessions.Add(1); return runtimeSessionsResponse{} })
	manager := testcheck.Must(operation.NewManager(8))(t)
	defer manager.Close()
	var last atomic.Uint64
	manager.Notify(func(event operation.Event) { last.Store(event.Sequence); hub.observeOperation(event) })
	const streams = 3
	queues := make([]<-chan hubEvent, streams)
	for index := range queues {
		subscriber, unsubscribe, err := hub.subscribe(64)
		testcheck.NoError(t, err)
		events := subscriber.events
		defer unsubscribe()
		queues[index] = events
	}
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "event hub recipe")
	runID := testutil.ArtifactID(t, artifact.KindRun, "event hub run")
	id := testcheck.Must(manager.Submit(t.Context(), operation.Request{Task: recipe.TaskGeneration, Recipe: recipeID},
		func(_ context.Context, reporter operation.Reporter) (operation.Completion, error) {
			reporter.Metric(operation.Metric{Name: "loss", Value: 1})
			reporter.Publishing()
			return operation.Completion{Run: runID}, nil
		}))(t)
	if _, err := manager.Wait(t.Context(), id); err != nil {
		t.Fatal(err)
	}
	// Status takes the manager's lock, so the run's last transition has been published.
	if status, _ := manager.Status(id); status.State != operation.StateCompleted {
		t.Fatalf("operation ended %s", status.State)
	}
	final := last.Load()
	next := func(index int, events <-chan hubEvent) hubEvent {
		t.Helper()
		select {
		case event := <-events:
			return event
		case <-t.Context().Done():
			t.Fatalf("stream %d: %v", index, t.Context().Err())
			return hubEvent{}
		}
	}
	for index, events := range queues {
		// Each stream is told that the store gained the records a settled
		// run writes; a settled state's later transitions may tell it again.
		var sequence uint64
		records := 0
		for sequence != final {
			event := next(index, events)
			switch event.name {
			case "runtime.sessions":
			case hubRecordsChanged:
				records++
			case "operation":
				transition := event.value.(operation.Event)
				if transition.Sequence != sequence+1 {
					t.Fatalf("stream %d: transition %d after %d", index, transition.Sequence, sequence)
				}
				sequence = transition.Sequence
			default:
				t.Fatalf("stream %d: unexpected %q", index, event.name)
			}
		}
		// After the last transition each stream is told that records changed and is sent a sessions snapshot, in
		// whichever order the hub's two publishers leave them: the pump sent its snapshot between a transition and the
		// notice of its records about one run in a hundred, and this test, which stopped at the first snapshot, then
		// said the stream was never told (43 of 4000 runs at 21fbd5e1e, 2026-11-25).
		for snapshots := 0; snapshots == 0 || records == 0; {
			switch event := next(index, events); event.name {
			case "runtime.sessions":
				snapshots++
			case hubRecordsChanged:
				records++
			default:
				t.Fatalf("stream %d: %q after the last transition", index, event.name)
			}
		}
	}
	if computed := sessions.Load(); computed < 1 || computed > int64(final) {
		t.Errorf("%d transitions to %d streams computed %d sessions snapshots", final, streams, computed)
	}

	// A stream that stops reading holds one resync, not a stale backlog. It is read on a hub of its own that nothing
	// else publishes to: on the hub above, a sessions snapshot the pump still owed the run took a place in the queue
	// about one run in two thousand, the queue overflowed one publication early, and the last publication stood
	// behind the resync, which this test called a backlog (2 of 4000 runs at 21fbd5e1e, 2026-11-25).
	still := newEventHub()
	defer still.close()
	subscriber, unsubscribe, err := still.subscribe(64)
	testcheck.NoError(t, err)
	slow := subscriber.events
	defer unsubscribe()
	for range cap(slow) + 1 {
		still.publish("hub.downloads", []downloadJob{})
	}
	if event := <-slow; len(slow) != 0 || event.name != hubResync {
		t.Fatalf("an overflowed stream holds %q and %d more", event.name, len(slow))
	}
}
