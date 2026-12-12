package capabilityruntime

import (
	"context"
	"errors"
	"runtime"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// parkTrail records the steps of a resident model's park, and its close, in the order they ran. Each test reads it
// only once the steps it reads have run and before the next one starts, as the park's own channels order them.
type parkTrail struct{ steps []string }

// step is a part of a park that records its name and ends with err.
func (trail *parkTrail) step(name string, err error) func(context.Context) error {
	return func(context.Context) error {
		trail.steps = append(trail.steps, name)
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

func (model trailModel) Close(ctx context.Context) error { return model.trail.step("close", nil)(ctx) }

// blockingJob is a park's job that records itself, says it runs, and ends when let through.
func blockingJob(trail *parkTrail, running, through chan struct{}) func(context.Context) error {
	return func(ctx context.Context) error {
		_ = trail.step("job", nil)(ctx)
		close(running)
		<-through
		return nil
	}
}

// waitForPark waits for the park to close admission; the scheduler, not a clock, paces the look.
func waitForPark[Input, Model, Output any](director *ModelSessionDirector[Input, Model, Output]) {
	for director.Snapshot().Parked == "" {
		runtime.Gosched()
	}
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
		defer director.Close(t.Context())
		held, ok := director.TryLease(-1)
		if !ok {
			t.Fatal("initial lease was not admitted")
		}
		running, through := make(chan struct{}), make(chan struct{})
		parked := make(chan error, 1)
		go func() {
			parked <- director.ParkResident(t.Context(), purpose, blockingJob(trail, running, through))
		}()
		waitForPark(director)
		if steps := trail.steps; len(steps) != 0 {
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
		if steps := trail.steps; !slices.Equal(steps, []string{"release", "job", "restore"}) {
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
		defer director.Close(t.Context())
		err := director.ParkResident(t.Context(), purpose, trail.step("job", nil))
		if !errors.Is(err, released) {
			t.Fatalf("park = %v, want the release's failure", err)
		}
		if steps := trail.steps; !slices.Equal(steps, []string{"release", "restore"}) {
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
		defer director.Close(t.Context())
		err := director.ParkResident(t.Context(), purpose, trail.step("job", nil))
		if !errors.Is(err, refused) {
			t.Fatalf("park = %v, want the release's refusal", err)
		}
		if steps := trail.steps; !slices.Equal(steps, []string{"refused release"}) {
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
		testcheck.NoError(t, director.Close(t.Context()))
		if steps := trail.steps; !slices.Equal(steps, []string{"release", "job", "restore", "close"}) {
			t.Fatalf("steps = %v, want one park and the model closed with the director", steps)
		}
	})

	t.Run("a park cancelled while a lease is out releases nothing", func(t *testing.T) {
		trail := &parkTrail{}
		director := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, trailModel{trail: trail}))(t)
		defer director.Close(t.Context())
		held, ok := director.TryLease(-1)
		if !ok {
			t.Fatal("initial lease was not admitted")
		}
		ctx, cancel := context.WithCancel(t.Context())
		parked := make(chan error, 1)
		go func() {
			parked <- director.ParkResident(ctx, purpose, trail.step("job", nil))
		}()
		waitForPark(director)
		cancel()
		if err := <-parked; !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled park = %v", err)
		}
		testcheck.NoError(t, held.Release())
		if steps := trail.steps; len(steps) != 0 {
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
		go func() { closed <- director.Close(t.Context()) }()
		// The shutdown shows in the snapshot once it has closed admission; the scheduler paces the look.
		for !director.Snapshot().Closed {
			runtime.Gosched()
		}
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
		if steps := trail.steps; !slices.Equal(steps, []string{"release", "job", "restore", "close"}) {
			t.Fatalf("steps = %v, want the model restored before it closed", steps)
		}
	})

	t.Run("a resident that cannot be parked keeps serving", func(t *testing.T) {
		trail := &parkTrail{}
		director := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, struct{}{}))(t)
		defer director.Close(t.Context())
		if director.Parks() {
			t.Fatal("a resident without a release and a restore says it parks")
		}
		if err := director.ParkResident(t.Context(), purpose, trail.step("job", nil)); err == nil {
			t.Fatal("a resident that cannot be parked was parked")
		}
		if steps := trail.steps; len(steps) != 0 || director.Snapshot().Parked != "" {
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
	waitForPark(director)
	if !director.ReadResident(read) || reads != 2 {
		t.Fatalf("a reading while the park waits for the lease ran %d times in all, want twice", reads)
	}
	var during []string
	if !director.ReadResident(func() {
		testcheck.NoError(t, held.Release())
		runtime.Gosched()
		during = slices.Clone(trail.steps)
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
	if !slices.Equal(trail.steps, []string{"release", "job", "restore"}) {
		t.Fatalf("the park took the steps %v, want release, job, restore", trail.steps)
	}
	if !director.ReadResident(read) || reads != 3 {
		t.Fatalf("a reading of the restored model ran %d times in all, want three", reads)
	}
	testcheck.NoError(t, director.Close(t.Context()))
	if director.ReadResident(read) || reads != 3 {
		t.Fatalf("a reading after Close ran (%d readings in all), want none", reads)
	}

	lost := testcheck.Must(NewResidentModelSessionDirector("test", "host", 1, trailModel{trail: &parkTrail{}, restored: errors.New("fixture: no restore")}))(t)
	defer lost.Close(t.Context())
	if err := lost.ParkResident(t.Context(), "training run", func(context.Context) error { return nil }); err == nil {
		t.Fatal("a park whose restore failed reported none")
	}
	if lost.ReadResident(read) || reads != 3 {
		t.Fatalf("a reading after a restore that failed ran (%d readings in all), want none", reads)
	}
}
