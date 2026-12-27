package capabilityruntime

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/devicestats"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// countedModel counts the Closes of the models its counter is shared by.
type countedModel struct{ closed *atomic.Int32 }

func (m countedModel) Close() error {
	m.closed.Add(1)
	return nil
}

// TestIdleSessionsGiveTheirMemoryBack holds what a model about to open asks of the process's media sessions
// (judge-speed/media-residency): every session no lease holds is closed and counted an eviction, one in use is left
// as it is, a released session loads again on its next request, and a closed director is no longer asked. It does
// not run in parallel, since the release reaches every director of the process.
func TestIdleSessionsGiveTheirMemoryBack(t *testing.T) {
	ctx := t.Context()
	director := testcheck.Must(NewComponentSessionDirector[countedModel]("test", "host", 2))(t)
	component := func(label string) modelrecipe.ComponentSession {
		return modelrecipe.ComponentSession{
			Identity: testutil.ArtifactID(t, artifact.KindProfile, label+"-resources"),
			Node:     "stage", Module: "test.stage",
			Model: testutil.ArtifactID(t, artifact.KindModel, label), Session: recipe.SessionCapacity,
		}
	}
	var closed atomic.Int32
	loads := 0
	load := func(context.Context) (countedModel, error) {
		loads++
		return countedModel{&closed}, nil
	}
	idle := testcheck.Must(director.LeaseComponent(ctx, component("idle"), load))(t)
	testcheck.NoError(t, idle.Release())
	busy := testcheck.Must(director.LeaseComponent(ctx, component("busy"), load))(t)
	released := testcheck.Must(ReleaseIdleSessions(ctx))(t)
	if snapshot := director.Snapshot(); released < 1 || closed.Load() != 1 || snapshot.Evictions != 1 || snapshot.Retiring != 0 {
		t.Fatalf("the release closed %d sessions in all, %d of this director's, with %+v; want the idle one closed and counted an eviction, the one in use left", released, closed.Load(), snapshot)
	}
	again := testcheck.Must(director.LeaseComponent(ctx, component("idle"), load))(t)
	if loads != 3 {
		t.Fatalf("the released session's next request made %d loads in all, want it loaded again, the third", loads)
	}
	testcheck.NoError(t, again.Release())
	testcheck.NoError(t, busy.Release())
	testcheck.NoError(t, director.Close())
	idleSessions.Lock()
	_, held := idleSessions.directors[director]
	idleSessions.Unlock()
	if held {
		t.Fatal("a closed director is still asked to release its sessions")
	}
}

// Like TestIdleSessionsGiveTheirMemoryBack, this uses the process registry.
func TestIdleSessionsMakeRoomInUseOrder(t *testing.T) {
	ctx := t.Context()
	const card = "test:0"
	director := func(name, device string) *ModelSessionDirector[struct{}, countedModel, struct{}] {
		d := testcheck.Must(NewComponentSessionDirector[countedModel](name, device, 3))(t)
		t.Cleanup(func() { testcheck.NoError(t, d.Close()) })
		return d
	}
	first, second, other := director("a", card), director("b", card), director("c", "test:1")
	var closed [5]atomic.Int32
	borrow := func(d *ModelSessionDirector[struct{}, countedModel, struct{}], i int) *SessionLease[countedModel] {
		label := string(rune('a' + i))
		component := modelrecipe.ComponentSession{
			Identity: testutil.ArtifactID(t, artifact.KindProfile, label+"-resources"), Model: testutil.ArtifactID(t, artifact.KindModel, label), Session: recipe.SessionCapacity,
		}
		return testcheck.Must(d.LeaseComponent(ctx, component, func(context.Context) (countedModel, error) {
			return countedModel{&closed[i]}, nil
		}))(t)
	}
	busy := borrow(first, 0)
	defer func() { testcheck.NoError(t, busy.Release()) }()
	testcheck.NoError(t, borrow(other, 1).Release())
	testcheck.NoError(t, borrow(first, 2).Release())
	testcheck.NoError(t, borrow(second, 3).Release())
	testcheck.NoError(t, borrow(first, 4).Release())
	testcheck.NoError(t, borrow(first, 2).Release()) // now most recently used
	const need = 100
	memory := devicestats.DeviceMemory{TotalBytes: 200, FreeBytes: need}
	read := func(context.Context) (devicestats.DeviceMemory, error) { return memory, nil }
	if n := testcheck.Must(MakeRoom(ctx, card, need, read))(t); n != 0 {
		t.Fatalf("exact fit closed %d sessions", n)
	}
	memory.FreeBytes--
	if n, err := MakeRoom(ctx, card, 201, read); err == nil || n != 0 {
		t.Fatalf("impossible budget closed %d: %v", n, err)
	}
	cancelled, cancel := context.WithCancel(ctx)
	if n, err := MakeRoom(cancelled, card, need, func(context.Context) (devicestats.DeviceMemory, error) {
		cancel()
		return memory, nil
	}); !errors.Is(err, context.Canceled) || n != 0 {
		t.Fatalf("cancelled read closed %d: %v", n, err)
	}
	// The other director holds the oldest session. Stop the moment the
	// driver reports enough room, even with more idle sessions available.
	reads := 0
	n := testcheck.Must(MakeRoom(ctx, card, need, func(context.Context) (devicestats.DeviceMemory, error) {
		reads++
		memory.FreeBytes = need - 1 + uint64(closed[3].Load())
		return memory, nil
	}))(t)
	if n != 1 || reads != 2 || closed[3].Load() != 1 {
		t.Fatalf("released %d across %d reads, oldest closed %d times", n, reads, closed[3].Load())
	}

	// A request takes the oldest lease while the memory read is in flight.
	started, resume := make(chan struct{}), make(chan struct{})
	done := make(chan error, 1)
	go func() {
		_, err := MakeRoom(ctx, card, need, func(context.Context) (devicestats.DeviceMemory, error) {
			select {
			case <-resume:
			default:
				close(started)
				<-resume
			}
			return devicestats.DeviceMemory{TotalBytes: 200, FreeBytes: need - 1 + uint64(closed[2].Load())}, nil
		})
		done <- err
	}()
	select {
	case <-started:
	case err := <-done:
		t.Fatalf("no memory reading before eviction: %v", err)
	}
	active := borrow(first, 4)
	close(resume)
	testcheck.NoError(t, <-done)
	if closed[2].Load() != 1 || closed[4].Load() != 0 || closed[0].Load() != 0 || closed[1].Load() != 0 {
		t.Fatal("wrong victim under concurrent use")
	}
	testcheck.NoError(t, active.Release())
	testcheck.Must(MakeRoom(ctx, card, 0, nil))(t)
	if closed[4].Load() != 1 || closed[1].Load() != 1 || closed[0].Load() != 0 {
		t.Fatal("unknown peak failed to release only idle sessions")
	}
}
