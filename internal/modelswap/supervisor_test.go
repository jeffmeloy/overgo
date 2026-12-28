package modelswap

import (
	"cmp"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

type fakeProcess struct {
	url     string
	stopped atomic.Bool
	// done closes on the first Stop; a test waits on it for the idle stop.
	done     chan struct{}
	stopDone func()
	// loading holds Ready until it closes; ended closes to say the child ended by itself.
	loading, ended chan struct{}
	// unready is what Ready answers once loading ends.
	unready error
}

func TestModelSwapCanceledDrainAndArtifactIdentity(t *testing.T) {
	launcher := &fakeLauncher{}
	supervisor := testcheck.Must(New(launcher, 0))(t)
	defer supervisor.Close()
	first := Servable{Name: "shared", Model: "first", Location: "first/weights"}
	firstLease := testcheck.Must(supervisor.Acquire(t.Context(), first))(t)
	release := firstLease.Release
	defer release()
	original := launcher.processes[first.Name]
	ctx, cancel := context.WithCancelCause(t.Context())
	done := make(chan error, 1)
	next := Servable{Name: first.Name, Model: "second", Location: "second/weights"}
	go func() {
		acquired, err := supervisor.Acquire(ctx, next)
		if acquired != nil {
			acquired.Release()
		}
		done <- err
	}()
	// A replacement that did not wait for the active request would answer
	// with success, which the cancelled result below refuses.
	cancel(context.Canceled)
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled swap: %v", err)
	}
	if current, ok := supervisor.Status(); !ok || current != first || original.stopped.Load() {
		t.Fatal("canceled swap disturbed the active model")
	}
	release()
	leaseNext := testcheck.Must(supervisor.Acquire(t.Context(), next))(t)
	leaseNext.Release()
	if len(launcher.launched) != 2 || !original.stopped.Load() {
		t.Fatal("same display name hid changed artifact identity")
	}
}

func (p *fakeProcess) URL() string             { return p.url }
func (p *fakeProcess) Exited() <-chan struct{} { return p.ended }
func (p *fakeProcess) Ready(ctx context.Context) error {
	if p.loading != nil {
		select {
		case <-p.loading:
		case <-ctx.Done():
		}
	}
	return cmp.Or(ctx.Err(), p.unready)
}
func (p *fakeProcess) Stop() error {
	p.stopped.Store(true)
	p.stopDone()
	return nil
}

type fakeLauncher struct {
	mu        sync.Mutex
	launched  []string
	processes map[string]*fakeProcess
	fail      map[string]error
	// unready refuses a launched child's Ready, once its loading ends, and held holds a servable's Ready in place of loading.
	unready map[string]error
	held    map[string]chan struct{}
	// loading, when set, holds each child's Ready until it closes, and started says a launch began.
	loading chan struct{}
	started chan struct{}
}

func (l *fakeLauncher) Launch(_ context.Context, servable Servable) (Process, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if err := l.fail[servable.Name]; err != nil {
		return nil, err
	}
	l.launched = append(l.launched, servable.Name)
	done := make(chan struct{})
	if l.started != nil {
		l.started <- struct{}{}
	}
	process := &fakeProcess{loading: cmp.Or(l.held[servable.Name], l.loading), unready: l.unready[servable.Name], ended: make(chan struct{}), url: "http://upstream/" + servable.Name, done: done, stopDone: sync.OnceFunc(func() { close(done) })}
	if l.processes == nil {
		l.processes = map[string]*fakeProcess{}
	}
	l.processes[servable.Name] = process
	return process, nil
}

// TestModelSwapSupervisor pins the exclusive lifecycle: one child at a
// time, reuse without relaunch, swap stops the old child only after
// its in-flight requests drain (a queued caller for the new model
// waits), a stale release cannot touch the next model, and the idle
// timeout stops an unreferenced child.
func TestModelSwapSupervisor(t *testing.T) {
	ctx := t.Context()
	launcher := &fakeLauncher{}
	supervisor := testcheck.Must(New(launcher, 50*time.Millisecond))(t)
	defer supervisor.Close()

	firstLease, err := supervisor.Acquire(ctx, Servable{Name: "alpha"})
	if err != nil || firstLease.Target != "http://upstream/alpha" {
		t.Fatalf("acquire alpha = (%+v, %v)", firstLease, err)
	}
	releaseFirst := firstLease.Release
	againLease, err := supervisor.Acquire(ctx, Servable{Name: "alpha"})
	if err != nil || againLease.Target != firstLease.Target || len(launcher.launched) != 1 {
		t.Fatalf("reacquire relaunched: lease=%+v launches=%v err=%v", againLease, launcher.launched, err)
	}
	againLease.Release()

	// A swap request queues until alpha's in-flight request releases,
	// and only then does alpha stop and beta start.
	swapDone := make(chan string, 1)
	go func() {
		betaLease, err := supervisor.Acquire(ctx, Servable{Name: "beta"})
		if err != nil {
			swapDone <- "error: " + err.Error()
			return
		}
		betaLease.Release()
		swapDone <- betaLease.Target
	}()
	if launcher.processes["alpha"].stopped.Load() {
		t.Fatal("alpha stopped while a request was in flight")
	}
	releaseFirst()
	if url := <-swapDone; url != "http://upstream/beta" {
		t.Fatalf("swap landed on %q", url)
	}
	if !launcher.processes["alpha"].stopped.Load() {
		t.Fatal("alpha survived the swap")
	}
	// The stale alpha release is a no-op against beta.
	releaseFirst()
	if _, running := supervisor.Status(); !running {
		t.Fatal("stale release stopped the swapped-in child")
	}

	// The idle timeout stops the unreferenced child; its stop is the signal.
	<-launcher.processes["beta"].done
	if _, running := supervisor.Status(); running {
		t.Fatal("status reports a stopped child")
	}

	// A launch failure propagates and leaves nothing running.
	launcher.mu.Lock()
	launcher.fail = map[string]error{"broken": errors.New("no such model")}
	launcher.mu.Unlock()
	if _, err := supervisor.Acquire(ctx, Servable{Name: "broken"}); err == nil {
		t.Fatal("failed launch acquired")
	}
	if _, running := supervisor.Status(); running {
		t.Fatal("failed launch left a child registered")
	}
}

// TestSwapReportsItsPhasesAndDoesNotWaitOnAHeldOpenStream holds a swap to what a person
// choosing a model waits for: the old child's requests that are finishing, not the
// subscription the page keeps open for its own life;
// the request that caused the swap is told what each part of it cost; and a request
// that did not swap is told nothing.
func TestSwapReportsItsPhasesAndDoesNotWaitOnAHeldOpenStream(t *testing.T) {
	ctx := t.Context()
	supervisor := testcheck.Must(New(&fakeLauncher{}, 0))(t)
	defer supervisor.Close()
	stream := testcheck.Must(supervisor.Acquire(ctx, Servable{Name: "alpha"}))(t)
	stream.HoldOpen()
	stream.HoldOpen()
	finishing, err := supervisor.Acquire(ctx, Servable{Name: "alpha"})
	if err != nil || finishing.Swap != (SwapTimes{}) {
		t.Fatalf("a request that did not swap = (%+v, %v), want no phases", finishing, err)
	}
	// A swap asked for while a request is finishing waits for it: cancelled, it ends cancelled, not swapped.
	waiting, cancel := context.WithCancelCause(ctx)
	cancelled := make(chan error, 1)
	go func() {
		lease, err := supervisor.Acquire(waiting, Servable{Name: "beta"})
		if lease != nil {
			lease.Release()
		}
		cancelled <- err
	}()
	cancel(context.Canceled)
	if err := <-cancelled; !errors.Is(err, context.Canceled) {
		t.Fatalf("a swap did not wait for the request that was finishing: %v", err)
	}
	// Once that request finishes the swap does not wait for the held-open stream.
	swapped := make(chan *Lease, 1)
	go func() {
		lease, err := supervisor.Acquire(ctx, Servable{Name: "beta"})
		if err != nil {
			t.Error(err)
		}
		swapped <- lease
	}()
	finishing.Release()
	lease := <-swapped
	if lease == nil || lease.Target != "http://upstream/beta" || !lease.Swap.Launched {
		t.Fatalf("the swap landed on %+v", lease)
	}
	lease.Release()
	// A hold after the release does nothing: the next swap is not told a stale stream is held.
	stream.Release()
	stream.HoldOpen()
	if got := (SwapTimes{Drain: 1500 * time.Millisecond, Launch: 2 * time.Millisecond}).String(); got != "drain=1500;stop=0;launch=2;ready=0" {
		t.Fatalf("the swap's header value is %q", got)
	}
}

// TestAnExitedChildIsLaunchedAgain: a child that ended by itself, a device fault among the causes, is noticed by the next
// request for it, and its old lease touches nothing of the new one.
func TestAnExitedChildIsLaunchedAgain(t *testing.T) {
	t.Parallel()
	launcher := &fakeLauncher{}
	supervisor := testcheck.Must(New(launcher, 0))(t)
	defer supervisor.Close()
	model := Servable{Name: "alpha"}
	first := testcheck.Must(supervisor.Acquire(t.Context(), model))(t)
	close(launcher.processes[model.Name].ended)
	if _, running := supervisor.Status(); running {
		t.Fatal("a child that ended still reads as running")
	}
	second := testcheck.Must(supervisor.Acquire(t.Context(), model))(t)
	defer second.Release()
	first.Release()
	if len(launcher.launched) != 2 {
		t.Fatalf("launched %v, want the model launched again", launcher.launched)
	}
}

// TestStatusAnswersDuringALoad: a load holds no lock, so Status answers with the model it is bringing up, a request for
// it queues and launches nothing, and a child that finishes after Close is stopped.
func TestStatusAnswersDuringALoad(t *testing.T) {
	t.Parallel()
	launcher := &fakeLauncher{loading: make(chan struct{}), started: make(chan struct{}, 1)}
	supervisor := testcheck.Must(New(launcher, 0))(t)
	model := Servable{Name: "alpha"}
	acquired := make(chan error, 2)
	acquire := acquirer(t, supervisor, model, acquired)
	go acquire()
	<-launcher.started
	if loading, running := supervisor.Status(); !running || loading != model {
		t.Fatalf("status during a load = %+v, %t", loading, running)
	}
	go acquire()
	close(launcher.loading)
	for range 2 {
		if err := <-acquired; err != nil {
			t.Fatal(err)
		}
	}
	if len(launcher.launched) != 1 {
		t.Fatalf("launched %v, want one load shared", launcher.launched)
	}

	closing := &fakeLauncher{loading: make(chan struct{}), started: make(chan struct{}, 1)}
	late := testcheck.Must(New(closing, 0))(t)
	go func() {
		_, err := late.Acquire(t.Context(), model)
		acquired <- err
	}()
	<-closing.started
	testcheck.NoError(t, late.Close())
	close(closing.loading)
	if err := <-acquired; err == nil {
		t.Fatal("a child that finished after Close was handed out")
	}
	if !closing.processes[model.Name].stopped.Load() {
		t.Fatal("a child that finished after Close was left running")
	}
}

// TestARefusedLoadIsNotLaunchedAgainByARequestQueuedOnIt: requests that queue on a load of their model -- as one naming
// no model does, since Status names the load -- take that load's refusal, so a refused load is one launch, not one more
// per request that waited on it.
func TestARefusedLoadIsNotLaunchedAgainByARequestQueuedOnIt(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		const queued = 5
		refusal := errors.New("the child died before serving")
		model := Servable{Name: "alpha"}
		launcher := &fakeLauncher{loading: make(chan struct{}), unready: map[string]error{model.Name: refusal}}
		supervisor := testcheck.Must(New(launcher, 0))(t)
		defer supervisor.Close()
		answers := make(chan error, queued+1)
		acquire := acquirer(t, supervisor, model, answers)
		go acquire()
		synctest.Wait()
		for range queued {
			go acquire()
		}
		synctest.Wait()
		close(launcher.loading)
		for range queued + 1 {
			if err := <-answers; !errors.Is(err, refusal) {
				t.Fatalf("a request queued on the refused load answered %v", err)
			}
		}
		if len(launcher.launched) != 1 {
			t.Fatalf("launched %v, want the one refused load", launcher.launched)
		}

		// A load its own request gave up on refused nothing: the request queued on it launches its own.
		abandoned := &fakeLauncher{loading: make(chan struct{})}
		resumed := testcheck.Must(New(abandoned, 0))(t)
		defer resumed.Close()
		ctx, cancel := context.WithCancel(t.Context())
		go func() {
			_, err := resumed.Acquire(ctx, model)
			answers <- err
		}()
		synctest.Wait()
		go acquirer(t, resumed, model, answers)()
		synctest.Wait()
		cancel()
		if err := <-answers; !errors.Is(err, context.Canceled) {
			t.Fatalf("the abandoned load answered %v", err)
		}
		synctest.Wait()
		close(abandoned.loading)
		if err := <-answers; err != nil || len(abandoned.launched) != 2 {
			t.Fatalf("the request queued on an abandoned load answered %v after launches %v", err, abandoned.launched)
		}

		// A newer load begun before a queued request woke is not the load it waited on: whichever of the two requests
		// queued on the refused load takes the supervisor first, the one for the refused model takes its refusal, so
		// the model is launched once. The orderings are the scheduler's, so the race is run several times.
		const orderings = 8
		for range orderings {
			// The other model's load is held open, so it is under way when the request for the refused model wakes.
			other, refusals := Servable{Name: "beta"}, make(chan error, 2)
			long := make(chan struct{})
			raced := &fakeLauncher{loading: make(chan struct{}), unready: map[string]error{model.Name: refusal}, held: map[string]chan struct{}{other.Name: long}}
			swapped := testcheck.Must(New(raced, 0))(t)
			go func() { _, err := swapped.Acquire(t.Context(), model); refusals <- err }()
			synctest.Wait()
			served := make(chan error, 1)
			go acquirer(t, swapped, other, served)()
			go func() { _, err := swapped.Acquire(t.Context(), model); refusals <- err }()
			synctest.Wait()
			close(raced.loading)
			synctest.Wait()
			close(long)
			for range 2 {
				if err := <-refusals; !errors.Is(err, refusal) {
					t.Fatalf("a request for the refused model answered %v", err)
				}
			}
			if err := <-served; err != nil {
				t.Fatalf("the request for the other model answered %v", err)
			}
			if launched := slices.Collect(func(yield func(string) bool) {
				for _, name := range raced.launched {
					if name == model.Name && !yield(name) {
						return
					}
				}
			}); len(launched) != 1 {
				t.Fatalf("the refused model was launched %d times beside a newer load, want once", len(launched))
			}
			testcheck.NoError(t, swapped.Close())
		}
	})
}

// acquirer asks supervisor for model and sends the answer to acquired, releasing any lease it was given.
func acquirer(t *testing.T, supervisor *Supervisor, model Servable, acquired chan<- error) func() {
	return func() {
		lease, err := supervisor.Acquire(t.Context(), model)
		if lease != nil {
			lease.Release()
		}
		acquired <- err
	}
}

type jobLauncher struct {
	child *jobChild
	fakeLauncher
}

type jobChild struct {
	serverProcess
	stopped atomic.Bool
}

func (c *jobChild) Ready(ctx context.Context) error { return ctx.Err() }
func (c *jobChild) Stop() error                     { c.stopped.Store(true); return nil }
func (l *jobLauncher) Launch(ctx context.Context, s Servable) (Process, error) {
	if s.Name == "alpha" {
		return l.child, nil
	}
	return l.fakeLauncher.Launch(ctx, s)
}

func TestSwitchProtectsRunningJobs(t *testing.T) {
	t.Parallel()
	var reply atomic.Value
	reply.Store(`{"swap_ready":false}`)
	probe, resume := make(chan struct{}), make(chan struct{})
	release := sync.OnceFunc(func() { close(resume) })
	var delay atomic.Bool
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/runtime/sessions" {
			t.Errorf("job probe followed a redirect to %s", r.URL.Path)
			http.NotFound(w, r)
			return
		}
		if r.Header.Get("Authorization") != "Bearer child-key" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		result := reply.Load().(string)
		if result == "redirect" {
			http.Redirect(w, r, "/other", http.StatusFound)
			return
		}
		if delay.Swap(false) {
			close(probe)
			<-resume
		}
		io.WriteString(w, result)
	}))
	defer server.Close()
	defer release()
	child := &jobChild{serverProcess: serverProcess{url: server.URL, apiKey: "child-key"}}
	s := testcheck.Must(New(&jobLauncher{child: child}, time.Hour))(t)
	defer s.Close()
	a, b := Servable{Name: "alpha"}, Servable{Name: "beta"}
	stream := testcheck.Must(s.Acquire(t.Context(), a))(t)
	subscription := testcheck.Must(s.Acquire(t.Context(), a))(t)
	subscription.HoldOpen()
	defer subscription.Release()
	// A queued switch can be cancelled while an ordinary stream drains.
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	switchModel := func(ctx context.Context) {
		lease, err := s.Acquire(ctx, b)
		if lease != nil {
			lease.Release()
		}
		done <- err
	}
	go switchModel(ctx)
	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatalf("queued switch: %v", err)
	}
	stream.Release()
	proxy := &Proxy{Supervisor: s, Resolver: mapResolver{"beta": b}}
	response := httptest.NewRecorder()
	proxy.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "http://localhost/health?swap=beta", nil))
	if response.Code != http.StatusServiceUnavailable || !strings.Contains(response.Body.String(), "resource_busy") || child.stopped.Load() {
		t.Fatalf("running job lost its model: %d %s", response.Code, response.Body)
	}
	for _, bad := range []string{"redirect", "{}", "invalid", `{"swap_ready":true} broken`} {
		reply.Store(bad)
		if _, err := s.Acquire(t.Context(), b); err == nil || child.stopped.Load() {
			t.Fatalf("swapped on unreadable status %q", bad)
		}
	}
	// A job starts and its submitter leaves before an old ready answer arrives.
	reply.Store(`{"swap_ready":true}`)
	delay.Store(true)
	go switchModel(t.Context())
	select {
	case <-probe:
	case err := <-done:
		t.Fatalf("swapped without checking: %v", err)
	}
	job := testcheck.Must(s.Acquire(t.Context(), a))(t)
	reply.Store(`{"swap_ready":false}`)
	job.Release()
	release()
	if err := <-done; !errors.Is(err, processcontrol.ErrResourceBusy) || child.stopped.Load() {
		t.Fatalf("stale answer accepted: %v", err)
	}
	subscription.Release()
	s.mu.Lock()
	owner := s.current
	owner.idleStop.Stop()
	s.mu.Unlock()
	s.stopIfIdle(owner)
	if child.stopped.Load() {
		t.Fatal("idle timer stopped an active job")
	}
	reply.Store(`{"swap_ready":true}`)
	lease := testcheck.Must(s.Acquire(t.Context(), b))(t)
	defer lease.Release()
	if !lease.Swap.Launched || !child.stopped.Load() {
		t.Fatal("last release did not allow replacement")
	}
}
