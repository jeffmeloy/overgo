package capabilityruntime

import (
	"context"
	"errors"
	"runtime"
	"slices"
	"sync/atomic"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestBoundedSessionAdmission(t *testing.T) {
	t.Run("queue bound and cancellation", func(t *testing.T) {
		director := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, struct{}{}))(t)
		defer director.Close()
		held, ok := director.TryLease(-1)
		if !ok {
			t.Fatal("initial lease was not admitted")
		}
		ctx, cancel := context.WithCancel(t.Context())
		parked := make(chan error, 1)
		go func() {
			_, err := director.Lease(ctx, -1)
			parked <- err
		}()
		waitForParkedSession(t, director)
		if _, err := director.Lease(t.Context(), -1); !errors.Is(err, ErrAdmissionQueueFull) {
			t.Fatalf("overflow error = %v", err)
		}
		cancel()
		if err := <-parked; !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled waiter error = %v", err)
		}
		testcheck.NoError(t, held.Release())
	})

	t.Run("requested slot and shutdown", func(t *testing.T) {
		director := testcheck.Must(NewResidentModelSessionDirector("test", "host", 2, struct{}{}))(t)
		held, ok := director.TryLease(1)
		if !ok {
			t.Fatal("requested slot lease was not admitted")
		}
		parked := make(chan *SessionLease[struct{}], 1)
		parkedErr := make(chan error, 1)
		go func() {
			lease, err := director.Lease(t.Context(), 1)
			parked <- lease
			parkedErr <- err
		}()
		waitForParkedSession(t, director)
		other, ok := director.TryLease(0)
		if !ok {
			t.Fatal("unrequested slot was not independently available")
		}
		testcheck.NoError(t, held.Release())
		resumed := <-parked
		if err := <-parkedErr; err != nil || resumed == nil || resumed.ID != 1 {
			t.Fatalf("resumed requested lease = (%v, %v)", resumed, err)
		}
		shutdownCtx, cancel := context.WithCancel(t.Context())
		cancel()
		if _, err := director.Lease(shutdownCtx, -1); !errors.Is(err, context.Canceled) {
			t.Fatalf("pre-cancelled lease error = %v", err)
		}
		testcheck.NoError(t, other.Release())
		testcheck.NoError(t, resumed.Release())
		testcheck.NoError(t, director.Close())
		if _, err := director.Lease(t.Context(), -1); !errors.Is(err, ErrSessionUnavailable) {
			t.Fatalf("closed director error = %v", err)
		}
	})

	// Close wakes a parked request at once and leaves the model open until the
	// lease out returns, then closes it once.
	t.Run("shutdown wakes parked request", func(t *testing.T) {
		trail := &parkTrail{}
		director := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, trailModel{trail: trail}))(t)
		held, ok := director.TryLease(-1)
		if !ok {
			t.Fatal("initial lease was not admitted")
		}
		parked := make(chan error, 1)
		go func() {
			_, err := director.Lease(t.Context(), -1)
			parked <- err
		}()
		waitForParkedSession(t, director)
		closed := make(chan error, 1)
		go func() { closed <- director.Close() }()
		if err := <-parked; !errors.Is(err, ErrSessionUnavailable) {
			t.Fatalf("shutdown waiter error = %v", err)
		}
		select {
		case err := <-closed:
			t.Fatalf("Close returned (%v) with the model's steps %v while a lease was out", err, trail.Items())
		default:
		}
		if steps := trail.Items(); len(steps) != 0 {
			t.Fatalf("steps = %v while a lease was out, want the model open", steps)
		}
		testcheck.NoError(t, held.Release())
		testcheck.NoError(t, <-closed)
		if steps := trail.Items(); !slices.Equal(steps, []string{"close"}) {
			t.Fatalf("steps = %v after the lease returned, want the model closed once", steps)
		}
	})

	// A shutdown asked for while another is closing the model waits for that
	// one and ends as it ended, and so does one asked for after.
	t.Run("a shutdown beside another ends as it does", func(t *testing.T) {
		trail, refused := &parkTrail{}, errors.New("the model's close failed")
		model := &gatedSessionModel{trail: trail, entered: make(chan struct{}), gate: make(chan struct{}), err: refused}
		director := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, model))(t)
		first, second := make(chan error, 1), make(chan error, 1)
		go func() { first <- director.Close() }()
		<-model.entered
		go func() { second <- director.Close() }()
		close(model.gate)
		for name, ended := range map[string]error{"the shutdown that closed the model": <-first, "the one asked for beside it": <-second, "one asked for after": director.Close()} {
			if !errors.Is(ended, refused) || !slices.Equal(trail.Items(), []string{"close"}) {
				t.Fatalf("%s = %v with the model's steps %v, want the model's own error and one close", name, ended, trail.Items())
			}
		}
	})
	// A request that joined a session's load is answered by its own outcome: when the request that started the load
	// is cancelled during it, the joined request, whose context is live, loads the session under its own context. A load
	// that fails of itself is the outcome of both.
	for name, own := range map[string]struct {
		loads int32
		err   error
	}{
		"a joined load outlives its starter's cancellation": {1, nil},
		"a joined load's own failure is every request's":    {0, errors.New("the weights are refused")},
	} {
		t.Run(name, func(t *testing.T) {
			director := testcheck.Must(NewComponentSessionDirector[countedModel]("test", "host", 2))(t)
			defer director.Close()
			component := modelrecipe.ComponentSession{
				Identity: testutil.ArtifactID(t, artifact.KindProfile, "joined-resources"),
				Node:     "stage", Module: "test.stage",
				Model: testutil.ArtifactID(t, artifact.KindModel, "joined"), Session: recipe.SessionCapacity,
			}
			var closed atomic.Int32
			entered, failed := make(chan struct{}), make(chan struct{})
			first, cancel := context.WithCancel(t.Context())
			firstErr := make(chan error, 1)
			go func() {
				_, err := director.LeaseComponent(first, component, func(ctx context.Context) (countedModel, error) {
					close(entered)
					select {
					case <-ctx.Done():
						return countedModel{&closed}, ctx.Err()
					case <-failed:
						return countedModel{&closed}, own.err
					}
				})
				firstErr <- err
			}()
			<-entered
			var ownLoads atomic.Int32
			type outcome struct {
				lease *SessionLease[countedModel]
				err   error
			}
			second := make(chan outcome, 1)
			go func() {
				lease, err := director.LeaseComponent(t.Context(), component, func(context.Context) (countedModel, error) {
					ownLoads.Add(1)
					return countedModel{&closed}, nil
				})
				second <- outcome{lease, err}
			}()
			waitForParkedSession(t, director)
			// The load ends while the test holds the director's lock, so it can announce nothing before its entry is gone.
			director.mu.Lock()
			var entry *sessionEntry[countedModel]
			for _, entry = range director.entries {
			}
			started := own.err
			if own.err == nil {
				started = context.Canceled
				cancel()
			} else {
				close(failed)
			}
			for entry.mu.TryLock() {
				entry.mu.Unlock()
				runtime.Gosched()
			}
			early := false
			for range 1000 {
				select {
				case <-entry.ready:
					early = true
				default:
					runtime.Gosched()
				}
			}
			director.mu.Unlock()
			startedErr, joined := <-firstErr, <-second
			// Released before anything is asserted: the director's Close waits for a lease that is out.
			if joined.err == nil {
				testcheck.NoError(t, joined.lease.Release())
			}
			if early {
				t.Fatal("a failed load was announced while a new request could still find its entry")
			}
			if !errors.Is(startedErr, started) {
				t.Fatalf("the request that started the load = %v, want %v", startedErr, started)
			}
			if !errors.Is(joined.err, own.err) || ownLoads.Load() != own.loads {
				t.Fatalf("the joined request = %v with its own load run %d times, want %v and %d", joined.err, ownLoads.Load(), own.err, own.loads)
			}
			cancel()
		})
	}
}

// gatedSessionModel is a model whose close says it has begun, waits to be let
// through, and ends with its error.
type gatedSessionModel struct {
	trail         *parkTrail
	entered, gate chan struct{}
	err           error
}

func (m *gatedSessionModel) Close() error {
	m.trail.Add("close")
	close(m.entered)
	<-m.gate
	return m.err
}

// parkTrail records the steps of a model's park and close in the order they ran.
type parkTrail struct{ testcheck.Record[string] }

// step is a part of a park that records its name and ends with err.
func (trail *parkTrail) step(name string, err error) func(context.Context) error {
	return func(context.Context) error {
		trail.Add(name)
		return err
	}
}

// trailModel is a resident model whose release, restore and close are steps of the trail, its release and restore
// ending with released and restored; a release refused before the model left the card ends with refused and answers no
// restore.
type trailModel struct {
	trail                       *parkTrail
	released, restored, refused error
}

func (model trailModel) ReleaseDevice(ctx context.Context) (func(context.Context) error, error) {
	if model.refused != nil {
		return nil, model.trail.step("refused release", model.refused)(ctx)
	}
	return model.trail.step("restore", model.restored), model.trail.step("release", model.released)(ctx)
}

func (model trailModel) Park() ResidentPark { return model }

func (model trailModel) Close() error {
	model.trail.Add("close")
	return nil
}

// blockingJob is a park's job that records itself, says it runs, and ends when let through.
func blockingJob(trail *parkTrail, running, through chan struct{}) func(context.Context) error {
	return func(ctx context.Context) error {
		_ = trail.step("job", nil)(ctx)
		close(running)
		<-through
		return nil
	}
}

// awaitDirector waits until holds, read under the director's lock, is true, on the change the director signals each
// time its state moves; the test's context ends the wait.
func awaitDirector[Input, Model, Output any](t *testing.T, director *ModelSessionDirector[Input, Model, Output], holds func() bool) {
	t.Helper()
	director.mu.Lock()
	for !holds() {
		if err := director.awaitLocked(t.Context()); err != nil {
			t.Fatalf("the director's wait ended before its state was reached: %v", err)
		}
	}
	director.mu.Unlock()
}

// TestParkedResidentModel: ParkResident is the resident model's one way off the card and back. It closes admission,
// waits for the lease out, releases the model, runs its job and restores the model, and a lease asked for meanwhile
// waits for the model and is admitted once it is back. A release that fails is restored at once and runs no job; one
// refused before the model left the card restores nothing, runs no job and leaves the model serving. A
// restore that fails refuses every lease and park after it with its error, and the model still closes with the
// director. A park cancelled while a lease is out releases nothing and leaves the model serving. Close waits for a park
// to restore the model before it closes it. A resident that cannot be parked is refused, runs no job and keeps serving.
func TestParkedResidentModel(t *testing.T) {
	t.Parallel()
	const purpose = "training run"

	t.Run("a lease waits for the parked model", func(t *testing.T) {
		trail := &parkTrail{}
		director := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, trailModel{trail: trail}))(t)
		defer director.Close()
		held, ok := director.TryLease(-1)
		if !ok {
			t.Fatal("initial lease was not admitted")
		}
		running, through := make(chan struct{}), make(chan struct{})
		parked := make(chan error, 1)
		go func() {
			parked <- director.ParkResident(t.Context(), purpose, blockingJob(trail, running, through))
		}()
		awaitDirector(t, director, func() bool { return director.parked != "" })
		if steps := trail.Items(); len(steps) != 0 {
			t.Fatalf("the park took the steps %v with a lease out, want it to wait for the lease", steps)
		}
		if _, ok := director.TryLease(-1); ok {
			t.Fatal("a lease was admitted while the model was being parked")
		}
		if snapshot := director.Snapshot(); snapshot.Parked != purpose || snapshot.Available != 0 || director.Available() != 0 {
			t.Fatalf("snapshot while parking = %+v, available %d; want parked for %q and nothing available", snapshot, director.Available(), purpose)
		}
		testcheck.NoError(t, held.Release())
		<-running
		waited := make(chan *SessionLease[trailModel], 1)
		waitedErr := make(chan error, 1)
		go func() {
			lease, err := director.Lease(t.Context(), -1)
			waited <- lease
			waitedErr <- err
		}()
		waitForParkedSession(t, director)
		close(through)
		if err := <-parked; err != nil {
			t.Fatalf("park = %v", err)
		}
		lease := <-waited
		if err := <-waitedErr; err != nil || lease == nil {
			t.Fatalf("the lease asked for while parked = (%v, %v), want it admitted once the model is back", lease, err)
		}
		if steps := trail.Items(); !slices.Equal(steps, []string{"release", "job", "restore"}) {
			t.Fatalf("park steps = %v, want release, job, restore", steps)
		}
		if parked := director.Snapshot().Parked; parked != "" {
			t.Fatalf("the restored model is still parked for %q", parked)
		}
		testcheck.NoError(t, lease.Release())
	})

	t.Run("a failed release is restored at once", func(t *testing.T) {
		trail := &parkTrail{}
		released := errors.New("fixture: release failed")
		director := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, trailModel{trail: trail, released: released}))(t)
		defer director.Close()
		err := director.ParkResident(t.Context(), purpose, trail.step("job", nil))
		if !errors.Is(err, released) {
			t.Fatalf("park = %v, want the release's failure", err)
		}
		if steps := trail.Items(); !slices.Equal(steps, []string{"release", "restore"}) {
			t.Fatalf("park steps = %v, want release and restore, no job", steps)
		}
		lease, ok := director.TryLease(-1)
		if !ok {
			t.Fatal("the model restored after a failed release admits no lease")
		}
		testcheck.NoError(t, lease.Release())
	})

	t.Run("a release refused before the model left the card restores nothing", func(t *testing.T) {
		trail := &parkTrail{}
		refused := errors.New("fixture: a sequence is held")
		director := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, trailModel{trail: trail, refused: refused}))(t)
		defer director.Close()
		err := director.ParkResident(t.Context(), purpose, trail.step("job", nil))
		if !errors.Is(err, refused) {
			t.Fatalf("park = %v, want the release's refusal", err)
		}
		if steps := trail.Items(); !slices.Equal(steps, []string{"refused release"}) {
			t.Fatalf("park steps = %v, want the refused release alone: no job and no restore", steps)
		}
		lease, ok := director.TryLease(-1)
		if !ok {
			t.Fatal("the model a refused release left on the card admits no lease")
		}
		testcheck.NoError(t, lease.Release())
	})

	t.Run("a failed restore refuses every lease after it", func(t *testing.T) {
		trail := &parkTrail{}
		restored := errors.New("fixture: restore failed")
		director := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, trailModel{trail: trail, restored: restored}))(t)
		err := director.ParkResident(t.Context(), purpose, trail.step("job", nil))
		if !errors.Is(err, restored) {
			t.Fatalf("park = %v, want the restore's failure", err)
		}
		if _, ok := director.TryLease(-1); ok {
			t.Fatal("a lease was admitted on a model the park did not restore")
		}
		if _, err := director.Lease(t.Context(), -1); !errors.Is(err, ErrSessionUnavailable) || !errors.Is(err, restored) {
			t.Fatalf("lease after a failed restore = %v, want it refused with the restore's failure", err)
		}
		if err := director.ParkResident(t.Context(), purpose, trail.step("job", nil)); !errors.Is(err, ErrSessionUnavailable) {
			t.Fatalf("park after a failed restore = %v, want it refused", err)
		}
		testcheck.NoError(t, director.Close())
		if steps := trail.Items(); !slices.Equal(steps, []string{"release", "job", "restore", "close"}) {
			t.Fatalf("steps = %v, want one park and the model closed with the director", steps)
		}
	})

	t.Run("a park cancelled while a lease is out releases nothing", func(t *testing.T) {
		trail := &parkTrail{}
		director := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, trailModel{trail: trail}))(t)
		defer director.Close()
		held, ok := director.TryLease(-1)
		if !ok {
			t.Fatal("initial lease was not admitted")
		}
		ctx, cancel := context.WithCancel(t.Context())
		parked := make(chan error, 1)
		go func() {
			parked <- director.ParkResident(ctx, purpose, trail.step("job", nil))
		}()
		awaitDirector(t, director, func() bool { return director.parked != "" })
		cancel()
		if err := <-parked; !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled park = %v", err)
		}
		testcheck.NoError(t, held.Release())
		if steps := trail.Items(); len(steps) != 0 {
			t.Fatalf("a park cancelled before the lease returned took the steps %v, want none", steps)
		}
		lease, ok := director.TryLease(-1)
		if !ok {
			t.Fatal("the model a cancelled park left admits no lease")
		}
		testcheck.NoError(t, lease.Release())
	})

	t.Run("Close waits for the park to restore the model", func(t *testing.T) {
		trail := &parkTrail{}
		director := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, trailModel{trail: trail}))(t)
		running, through := make(chan struct{}), make(chan struct{})
		parked := make(chan error, 1)
		go func() {
			parked <- director.ParkResident(t.Context(), purpose, blockingJob(trail, running, through))
		}()
		<-running
		closed := make(chan error, 1)
		go func() { closed <- director.Close() }()
		awaitDirector(t, director, func() bool { return director.closed })
		select {
		case err := <-closed:
			t.Fatalf("Close returned (%v) while the model was parked", err)
		default:
		}
		close(through)
		if err := <-parked; err != nil {
			t.Fatalf("park = %v", err)
		}
		testcheck.NoError(t, <-closed)
		if steps := trail.Items(); !slices.Equal(steps, []string{"release", "job", "restore", "close"}) {
			t.Fatalf("steps = %v, want the model restored before it closed", steps)
		}
	})

	t.Run("a resident that cannot be parked keeps serving", func(t *testing.T) {
		trail := &parkTrail{}
		director := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, struct{}{}))(t)
		defer director.Close()
		if director.Parks() {
			t.Fatal("a resident without a release and a restore says it parks")
		}
		if err := director.ParkResident(t.Context(), purpose, trail.step("job", nil)); err == nil {
			t.Fatal("a resident that cannot be parked was parked")
		}
		if steps := trail.Items(); len(steps) != 0 || director.Snapshot().Parked != "" {
			t.Fatalf("the refused park took the steps %v and left the model parked for %q", steps, director.Snapshot().Parked)
		}
		lease, ok := director.TryLease(-1)
		if !ok {
			t.Fatal("the resident a refused park left admits no lease")
		}
		testcheck.NoError(t, lease.Release())
	})
}

// TestAReadingHoldsTheResidentModelOnTheCard: ReadResident reads the resident model where it is on the card, taking no
// admission slot: beside a lease that holds the only one, and while a park waits for that lease, since the model is not
// released until it returns. A park releases the model only once a reading ends. With the model released, after a
// restore that failed, and after Close, a reading runs nothing.
func TestAReadingHoldsTheResidentModelOnTheCard(t *testing.T) {
	t.Parallel()
	trail := &parkTrail{}
	director := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, trailModel{trail: trail}))(t)
	held, ok := director.TryLease(-1)
	if !ok {
		t.Fatal("initial lease was not admitted")
	}
	reads := 0
	read := func() { reads++ }
	if !director.ReadResident(read) || reads != 1 {
		t.Fatalf("a reading beside the lease that holds the only slot ran %d times, want once", reads)
	}
	running, through := make(chan struct{}), make(chan struct{})
	parked := make(chan error, 1)
	go func() {
		parked <- director.ParkResident(t.Context(), "training run", blockingJob(trail, running, through))
	}()
	awaitDirector(t, director, func() bool { return director.parked != "" })
	if !director.ReadResident(read) || reads != 2 {
		t.Fatalf("a reading while the park waits for the lease ran %d times in all, want twice", reads)
	}
	var during []string
	if !director.ReadResident(func() {
		testcheck.NoError(t, held.Release())
		runtime.Gosched()
		during = trail.Items()
	}) {
		t.Fatal("a reading while the lease was out ran nothing")
	}
	if len(during) != 0 {
		t.Fatalf("the park took the steps %v while a reading held the model, want none until it ended", during)
	}
	<-running
	if director.ReadResident(read) || reads != 2 {
		t.Fatalf("a reading of the released model ran (%d readings in all), want none", reads)
	}
	close(through)
	testcheck.NoError(t, <-parked)
	if !slices.Equal(trail.Items(), []string{"release", "job", "restore"}) {
		t.Fatalf("the park took the steps %v, want release, job, restore", trail.Items())
	}
	if !director.ReadResident(read) || reads != 3 {
		t.Fatalf("a reading of the restored model ran %d times in all, want three", reads)
	}
	testcheck.NoError(t, director.Close())
	if director.ReadResident(read) || reads != 3 {
		t.Fatalf("a reading after Close ran (%d readings in all), want none", reads)
	}

	lost := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, trailModel{trail: &parkTrail{}, restored: errors.New("fixture: no restore")}))(t)
	defer lost.Close()
	if err := lost.ParkResident(t.Context(), "training run", func(context.Context) error { return nil }); err == nil {
		t.Fatal("a park whose restore failed reported none")
	}
	if lost.ReadResident(read) || reads != 3 {
		t.Fatalf("a reading after a restore that failed ran (%d readings in all), want none", reads)
	}
}

func TestSessionDirectorBoundsComponentWaitingAndReportsLifecycle(t *testing.T) {
	trail := &parkTrail{}
	director := testcheck.Must(NewComponentSessionDirector[trailModel]("test", "host", 1))(t)
	component := func(name string) modelrecipe.ComponentSession {
		return modelrecipe.ComponentSession{
			Identity: testutil.ArtifactID(t, artifact.KindProfile, name+"-resources"),
			Node:     "stage", Module: "test.stage",
			Model: testutil.ArtifactID(t, artifact.KindModel, name), Session: recipe.SessionCapacity,
		}
	}
	first := component("first")
	held := testcheck.Must(director.LeaseComponent(t.Context(), first, func(context.Context) (trailModel, error) {
		return trailModel{trail: trail}, nil
	}))(t)

	cancelledContext, cancel := context.WithCancel(t.Context())
	cancelled := make(chan error, 1)
	go func() {
		_, leaseErr := director.LeaseComponent(cancelledContext, first, func(context.Context) (trailModel, error) {
			return trailModel{}, errors.New("same component was loaded while resident")
		})
		cancelled <- leaseErr
	}()
	waitForParkedSession(t, director)
	cancel()
	if err := <-cancelled; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled component waiter error = %v", err)
	}

	resumed := make(chan *SessionLease[trailModel], 1)
	resumedErr := make(chan error, 1)
	go func() {
		lease, leaseErr := director.LeaseComponent(t.Context(), first, func(context.Context) (trailModel, error) {
			return trailModel{}, errors.New("same component was reloaded")
		})
		resumed <- lease
		resumedErr <- leaseErr
	}()
	waitForParkedSession(t, director)
	if _, err := director.LeaseComponent(t.Context(), first, func(context.Context) (trailModel, error) {
		return trailModel{}, errors.New("overflow waiter loaded")
	}); !errors.Is(err, ErrAdmissionQueueFull) {
		t.Fatalf("component overflow error = %v", err)
	}
	testcheck.NoError(t, held.Release())
	reused := <-resumed
	if err := <-resumedErr; err != nil || reused == nil {
		t.Fatalf("resumed component lease = (%v, %v)", reused, err)
	}
	snapshot := director.Snapshot()
	if snapshot.Active != 1 || snapshot.Waiting != 0 || snapshot.Entries != 1 ||
		snapshot.Loads != 1 || snapshot.Reuses != 1 || snapshot.Evictions != 0 {
		t.Fatalf("reused lifecycle snapshot = %+v", snapshot)
	}
	testcheck.NoError(t, reused.Release())

	second := component("second")
	replacement := testcheck.Must(director.LeaseComponent(t.Context(), second, func(context.Context) (trailModel, error) {
		return trailModel{trail: trail}, nil
	}))(t)
	snapshot = director.Snapshot()
	if snapshot.Active != 1 || snapshot.Available != 0 || snapshot.Entries != 1 ||
		snapshot.Loads != 2 || snapshot.Reuses != 1 || snapshot.Evictions != 1 || !slices.Equal(trail.Items(), []string{"close"}) {
		t.Fatalf("evicted lifecycle snapshot = %+v steps=%v", snapshot, trail.Items())
	}
	testcheck.NoError(t, replacement.Release())
	snapshot = director.Snapshot()
	if snapshot.Active != 0 || snapshot.Available != 1 || snapshot.Idle != 1 {
		t.Fatalf("idle lifecycle snapshot = %+v", snapshot)
	}
	testcheck.NoError(t, director.Close())
	if steps := trail.Items(); !slices.Equal(steps, []string{"close", "close"}) {
		t.Fatalf("model steps = %v, want both models closed", steps)
	}
}

func TestSessionAuthorityPublishesReplacementBeforeBorrowerDrain(t *testing.T) {
	trail := &parkTrail{}
	director := testcheck.Must(NewComponentSessionDirector[trailModel]("test", "host", 2))(t)
	id := func(kind artifact.Kind, name string) artifact.ID {
		return testutil.ArtifactID(t, kind, name)
	}
	scope := id(artifact.KindProfile, "replacement-scope")
	firstKey := sessionKey{
		model:     id(artifact.KindModel, "replacement-first-model"),
		resources: id(artifact.KindProfile, "replacement-first-resources"), device: "host", policy: string(recipe.SessionCapacity),
	}
	secondKey := sessionKey{
		model:     id(artifact.KindModel, "replacement-second-model"),
		resources: id(artifact.KindProfile, "replacement-second-resources"), device: "host", policy: string(recipe.SessionCapacity),
	}
	load := func(context.Context) (trailModel, error) {
		return trailModel{trail: trail}, nil
	}
	first, fresh, err := director.leaseEntry(
		t.Context(), firstKey, scope, nil, load,
	)
	if err != nil || !fresh {
		t.Fatalf("first lease = %v, fresh=%t", err, fresh)
	}
	second, fresh, err := director.leaseEntry(
		t.Context(), secondKey, scope, nil, load,
	)
	if err != nil || !fresh {
		t.Fatalf("replacement lease = %v, fresh=%t", err, fresh)
	}
	if snapshot := director.Snapshot(); snapshot.Entries != 1 || snapshot.Retiring != 1 || snapshot.Retirements != 1 {
		t.Fatalf("replacement snapshot = %+v", snapshot)
	}
	director.release(first)
	if snapshot := director.Snapshot(); snapshot.Retiring != 0 || !slices.Equal(trail.Items(), []string{"close"}) {
		t.Fatalf("drained snapshot = %+v steps=%v", snapshot, trail.Items())
	}
	director.release(second)
	testcheck.NoError(t, director.Close())
	if steps := trail.Items(); !slices.Equal(steps, []string{"close", "close"}) {
		t.Fatalf("model steps = %v, want both models closed", steps)
	}
}

func TestSessionAuthorityRebindsCompatibleExecution(t *testing.T) {
	director := testcheck.Must(NewComponentSessionDirector[trailModel]("test", "host", 1))(t)
	trail, loads := &parkTrail{}, 0
	key := sessionKey{
		model:     testutil.ArtifactID(t, artifact.KindModel, "rebind-model"),
		resources: testutil.ArtifactID(t, artifact.KindProfile, "rebind-resources"),
		device:    "host", policy: string(recipe.SessionCapacity),
	}
	lease := func(scope artifact.ID) (*sessionEntry[trailModel], bool, error) {
		return director.leaseEntry(t.Context(), key, scope, nil, func(context.Context) (trailModel, error) {
			loads++
			return trailModel{trail: trail}, nil
		})
	}
	first, fresh, err := lease(testutil.ArtifactID(t, artifact.KindProfile, "rebind-first-scope"))
	if err != nil || !fresh {
		t.Fatalf("first lease = %v, fresh=%t", err, fresh)
	}
	director.release(first)
	secondScope := testutil.ArtifactID(t, artifact.KindProfile, "rebind-second-scope")
	second, fresh, err := lease(secondScope)
	if err != nil || fresh || loads != 1 || second.scope != secondScope {
		t.Fatalf("rebound lease = %v, fresh=%t loads=%d scope=%s", err, fresh, loads, second.scope)
	}
	director.release(second)
	testcheck.NoError(t, director.Close())
	if steps := trail.Items(); !slices.Equal(steps, []string{"close"}) {
		t.Fatalf("model steps = %v, want the one model closed once", steps)
	}
}

func waitForParkedSession[Input, Model, Output any](t *testing.T, director *ModelSessionDirector[Input, Model, Output]) {
	t.Helper()
	// The director signals no change when a waiter joins, so the look at its
	// snapshot is paced by the scheduler, not by an event or a clock.
	for director.Snapshot().Waiting == 0 {
		runtime.Gosched()
	}
}
