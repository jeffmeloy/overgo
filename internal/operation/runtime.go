// Package operation admits, runs and bounds long-running operations behind
// the serving surfaces.
package operation

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"errors"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/operatoraction"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

type State string

const (
	operationSequenceStep = 1

	StateAdmitted   State = "admitted"
	StatePreparing  State = "preparing"
	StateRunning    State = "running"
	StatePublishing State = "publishing"
	StateCompleted  State = "completed"
	StateBlocked    State = "blocked"
	StateCancelled  State = "cancelled"
	StateFailed     State = "failed"
)

// Progress counts completed work; ElapsedMS is the running wall at the last
// report, so a reader projects the remainder from the server's clock.
type Progress struct {
	Completed uint64  `json:"completed"`
	Total     *uint64 `json:"total,omitempty"`
	ElapsedMS float64 `json:"elapsed_ms,omitzero"`
	// ElapsedUnread is why the running wall could not be read at the last report.
	ElapsedUnread string `json:"elapsed_unread,omitempty"`
}

type Metric struct {
	Name  string  `json:"name"`
	Value float64 `json:"value"`
	Unit  string  `json:"unit,omitzero"`
}

// Series is the trend of a metric reported again: Values[i] is report
// i*Stride, and a full series thins so the whole run's shape stays within
// the manager's bound.
type Series struct {
	Name    string    `json:"name"`
	Reports uint64    `json:"reports"`
	Stride  uint64    `json:"stride"`
	Values  []float64 `json:"values"`
}

type Status struct {
	ID       artifact.ID           `json:"id"`
	Task     recipe.Task           `json:"task"`
	Recipe   artifact.ID           `json:"recipe"`
	State    State                 `json:"state"`
	Progress Progress              `json:"progress"`
	Metrics  []Metric              `json:"metrics,omitempty"`
	Series   []Series              `json:"series,omitempty"`
	Outputs  []artifact.ID         `json:"outputs,omitempty"`
	Attempts []artifact.ID         `json:"attempts,omitempty"`
	Run      *artifact.ID          `json:"run,omitempty"`
	Failure  string                `json:"failure,omitzero"`
	Recovery *operatoraction.Block `json:"recovery,omitempty"`
	// Text is what a running operation last reported to be read while it goes,
	// such as a training run's samples so far; an ended operation carries none.
	Text string `json:"text,omitzero"`
}

// textBytesMost bounds Status.Text, which rides in every event of its
// operation. It is sized for the largest text reported, a training run's sample
// strips: two conversations, each a prompt within a 512-token window and 21
// stretches of at most 48 tokens, 3040 tokens, which at 16 bytes a token as
// JSON is 48640 bytes; the test model's strip of three samples measured 235.
const textBytesMost = 1 << 16

type Request struct {
	Task   recipe.Task
	Recipe artifact.ID
	// OperationID, when valid, binds the operation to a caller-supplied
	// durable evidence identity rather than a process-salted ticket so a
	// numbered submission keeps the same identity across server restarts
	// (SQA-571).
	OperationID artifact.ID
}

type Completion struct {
	Run     artifact.ID
	Outputs []artifact.ID
}

// Event carries one ordered operation snapshot.
type Event struct {
	Sequence uint64 `json:"sequence"`
	Status   Status `json:"status"`
}

// Reporter: operation identity and bounded progress publication.
type Reporter interface {
	OperationID() artifact.ID
	Progress(uint64, *uint64)
	Metric(Metric)
	Attempt(artifact.ID)
	Text(string)
	Publishing()
}

type Executor func(context.Context, Reporter) (Completion, error)

type Manager struct {
	mu       sync.RWMutex
	entries  map[artifact.ID]*entry
	order    []artifact.ID
	limit    int
	salt     [sha256.Size]byte
	sequence atomic.Uint64
	wait     sync.WaitGroup
	closed   bool
	// notify receives every transition in order, under mu; it only queues.
	notify  func(Event)
	eventID uint64
}

type entry struct {
	status  Status
	request Request
	execute Executor
	cancel  context.CancelFunc
	done    chan struct{}
	// started: the counter read when the operation began running, for Progress.ElapsedMS.
	started processmeasure.Stopwatch
}

type ticket struct {
	Salt     [sha256.Size]byte `json:"salt"`
	Sequence uint64            `json:"sequence"`
	Task     recipe.Task       `json:"task"`
	Recipe   artifact.ID       `json:"recipe"`
}

func NewManager(limit int) (*Manager, error) {
	if limit <= 0 {
		return nil, errors.New("operation: retention limit must be positive")
	}
	manager := &Manager{entries: make(map[artifact.ID]*entry), limit: limit}
	if _, err := rand.Read(manager.salt[:]); err != nil {
		return nil, fmt.Errorf("operation: initialize identity: %w", err)
	}
	return manager, nil
}

func (manager *Manager) Submit(parent context.Context, request Request, execute Executor) (artifact.ID, error) {
	if manager == nil || parent == nil || execute == nil {
		return artifact.ID{}, errors.New("operation: nil manager, context, or executor")
	}
	if !request.Task.Valid() || request.Recipe.Kind() != artifact.KindRecipe {
		return artifact.ID{}, errors.New("operation: invalid task or recipe")
	}
	var id artifact.ID
	if request.OperationID.Valid() {
		if request.OperationID.Kind() != artifact.KindEvidence {
			return artifact.ID{}, errors.New("operation: invalid operation identity")
		}
		id = request.OperationID
	} else {
		var err error
		id, err = artifact.JSONID(artifact.KindEvidence, ticket{
			Salt: manager.salt, Sequence: manager.sequence.Add(operationSequenceStep),
			Task: request.Task, Recipe: request.Recipe,
		})
		if err != nil {
			return artifact.ID{}, err
		}
	}
	return manager.start(parent, id, request, execute, false)
}

// Recover resumes a terminal or process-lost operation identity.
func (manager *Manager) Recover(parent context.Context, id artifact.ID, request Request, execute Executor) (artifact.ID, error) {
	if id.Kind() != artifact.KindEvidence {
		return artifact.ID{}, errors.New("operation: invalid recovery identity")
	}
	return manager.start(parent, id, request, execute, true)
}

// RestoreCompleted seeds a completed durable operation status after a server
// restart so Status and Wait answer a retried numbered submission without
// starting a second execution (SQA-571).
func (manager *Manager) RestoreCompleted(id artifact.ID, request Request, completion Completion) error {
	if manager == nil || id.Kind() != artifact.KindEvidence || !request.Task.Valid() || request.Recipe.Kind() != artifact.KindRecipe {
		return errors.New("operation: invalid completed restoration")
	}
	manager.mu.Lock()
	defer manager.mu.Unlock()
	if manager.closed {
		return errors.New("operation: manager is closed")
	}
	if manager.entries[id] != nil {
		return nil
	}
	done := make(chan struct{})
	close(done)
	status := Status{
		ID:      id,
		Task:    request.Task,
		Recipe:  request.Recipe,
		State:   StateCompleted,
		Outputs: slices.Clone(completion.Outputs),
	}
	if completion.Run.Valid() {
		run := completion.Run
		status.Run = &run
	}
	manager.entries[id] = &entry{status: status, request: request, done: done}
	manager.order = append(manager.order, id)
	manager.trimLocked()
	return nil
}

func (manager *Manager) start(parent context.Context, id artifact.ID, request Request, execute Executor, recover bool) (artifact.ID, error) {
	if manager == nil || parent == nil || execute == nil {
		return artifact.ID{}, errors.New("operation: nil manager, context, or executor")
	}
	if !request.Task.Valid() || request.Recipe.Kind() != artifact.KindRecipe {
		return artifact.ID{}, errors.New("operation: invalid task or recipe")
	}
	ctx, cancel := context.WithCancel(parent)
	manager.mu.Lock()
	if manager.closed {
		manager.mu.Unlock()
		cancel()
		return artifact.ID{}, errors.New("operation: manager is closed")
	}
	if current := manager.entries[id]; current != nil {
		if !recover || !terminal(current.status.State) {
			manager.mu.Unlock()
			cancel()
			return artifact.ID{}, errors.New("operation: operation is active or already admitted")
		}
		if current.status.Task != request.Task || current.status.Recipe != request.Recipe {
			manager.mu.Unlock()
			cancel()
			return artifact.ID{}, errors.New("operation: recovery names another task or recipe than the operation it recovers")
		}
	}
	current := &entry{
		status:  Status{ID: id, Task: request.Task, Recipe: request.Recipe, State: StateAdmitted},
		request: request,
		execute: execute,
		cancel:  cancel,
		done:    make(chan struct{}),
	}
	manager.entries[id] = current
	if !slices.Contains(manager.order, id) {
		manager.order = append(manager.order, id)
	}
	manager.publishLocked(current.status)
	manager.trimLocked()
	manager.mu.Unlock()
	manager.wait.Go(func() { manager.run(ctx, current) })
	return id, nil
}

// run executes the attempt current holds and settles it in one locked
// transition: its terminal status, its cancellation, the release of its
// waiters and the one terminal event become visible together, so recovery or
// retention never sees a terminal attempt whose cleanup is still to come. It
// acts only on current, never on whatever entry later holds the identity.
func (manager *Manager) run(ctx context.Context, current *entry) {
	manager.setState(current, StatePreparing)
	manager.setState(current, StateRunning)
	completion, err := current.execute(ctx, operationReporter{manager: manager, entry: current})
	manager.mu.Lock()
	defer manager.mu.Unlock()
	completionErr := validateCompletion(completion)
	switch {
	case completionErr != nil:
		// An execution that failed names its cause beside the run it left unrecorded: a Library validation's failure
		// read "completion lacks durable run" alone, its cause lost (the model-journey lane, 2026-11-17).
		current.status.State = StateFailed
		current.status.Failure = errors.Join(err, completionErr).Error()
	case errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || ctx.Err() != nil:
		current.status.Run = &completion.Run
		current.status.State = StateCancelled
	case err != nil:
		current.status.Run = &completion.Run
		if recovery, ok := operatoraction.Recovery(err); ok {
			if recovery.Subject == current.status.Recipe {
				current.status.State = StateBlocked
				recovery = recovery.Clone()
				current.status.Recovery = &recovery
			} else {
				current.status.State = StateFailed
			}
		} else {
			current.status.State = StateFailed
		}
		current.status.Failure = err.Error()
	default:
		current.status.Run = &completion.Run
		current.status.Outputs = slices.Clone(completion.Outputs)
		current.status.State = StateCompleted
	}
	current.cancel()
	current.cancel = nil
	if current.status.State != StateBlocked {
		current.execute = nil
	}
	// The text was for reading while the run went; every later snapshot of a
	// retained operation would otherwise carry it.
	current.status.Text = ""
	close(current.done)
	manager.publishLocked(current.status)
	manager.trimLocked()
}

// RecoverAfterDecision resumes only the exact action bound by a granted decision.
func (manager *Manager) RecoverAfterDecision(
	parent context.Context,
	decision runrecord.HumanDecision,
) (artifact.ID, error) {
	if manager == nil || parent == nil || decision.Answer != operatoraction.AnswerGrant {
		return artifact.ID{}, errors.New("operation: granted recovery decision required")
	}
	manager.mu.RLock()
	current := manager.entries[decision.Operation]
	if current == nil || current.status.State != StateBlocked || current.status.Recovery == nil ||
		current.request.Recipe != decision.Recipe || current.execute == nil {
		manager.mu.RUnlock()
		return artifact.ID{}, errors.New("operation: blocked recovery is unavailable")
	}
	admitted := false
	for _, action := range current.status.Recovery.Actions {
		if action.Code == decision.Tool && slices.Equal(action.Argv, decision.Arguments) {
			admitted = true
			break
		}
	}
	request, execute := current.request, current.execute
	manager.mu.RUnlock()
	if !admitted {
		return artifact.ID{}, errors.New("operation: decision action differs from recovery contract")
	}
	return manager.Recover(parent, decision.Operation, request, execute)
}

func validateCompletion(completion Completion) error {
	if completion.Run.Kind() != artifact.KindRun {
		return errors.New("operation: completion lacks durable run")
	}
	for _, output := range completion.Outputs {
		if !output.Valid() {
			return errors.New("operation: completion has invalid output")
		}
	}
	return nil
}

// ExecuteHeld runs execute and refuses a completion that names an artifact the store does not hold.
//   - an error of execute is returned with its completion, which is not looked up
//   - refused because an operation's status names its run and its outputs for a reader to open.
func ExecuteHeld(ctx context.Context, store artifact.Reader, execute func(context.Context) (Completion, error)) (Completion, error) {
	completion, err := execute(ctx)
	if err != nil {
		return completion, err
	}
	if err := validateCompletion(completion); err != nil {
		return completion, err
	}
	for _, id := range append([]artifact.ID{completion.Run}, completion.Outputs...) {
		if _, found, err := store.Artifact(ctx, id); err != nil {
			return completion, err
		} else if !found {
			return completion, fmt.Errorf("operation: the store does not hold %s, which the completion names: want a run and outputs the store holds", id)
		}
	}
	return completion, nil
}

func (manager *Manager) Status(id artifact.ID) (Status, bool) {
	if manager == nil {
		return Status{}, false
	}
	manager.mu.RLock()
	defer manager.mu.RUnlock()
	current, ok := manager.entries[id]
	if !ok {
		return Status{}, false
	}
	return cloneStatus(current.status), true
}

// Busy includes queued work and publication. Cancellation is only a request
// until the executor unwinds and records its terminal state.
func (manager *Manager) Busy() bool {
	if manager == nil {
		return false
	}
	manager.mu.RLock()
	defer manager.mu.RUnlock()
	for _, current := range manager.entries {
		if !terminal(current.status.State) {
			return true
		}
	}
	return false
}

func (manager *Manager) List() []Status {
	if manager == nil {
		return nil
	}
	manager.mu.RLock()
	defer manager.mu.RUnlock()
	result := make([]Status, 0, len(manager.entries))
	for _, id := range manager.order {
		if current := manager.entries[id]; current != nil {
			result = append(result, cloneStatus(current.status))
		}
	}
	return result
}

// Notify hands every later transition, in order, to one observer: the one
// fan-out its owner runs. The observer is called under the manager's lock,
// so it must only queue.
func (manager *Manager) Notify(observe func(Event)) {
	manager.mu.Lock()
	manager.notify = observe
	manager.mu.Unlock()
}

func (manager *Manager) Wait(ctx context.Context, id artifact.ID) (Status, error) {
	if manager == nil || ctx == nil {
		return Status{}, errors.New("operation: nil manager or context")
	}
	manager.mu.RLock()
	current := manager.entries[id]
	manager.mu.RUnlock()
	if current == nil {
		return Status{}, errors.New("operation: unknown operation")
	}
	select {
	case <-ctx.Done():
		return Status{}, ctx.Err()
	case <-current.done:
		// done closes once the attempt's status is final, so the attempt this
		// call waited on answers, whatever now holds its identity.
		return cloneStatus(current.status), nil
	}
}

func (manager *Manager) Cancel(id artifact.ID) bool {
	if manager == nil {
		return false
	}
	manager.mu.RLock()
	current := manager.entries[id]
	if current == nil || current.cancel == nil || terminal(current.status.State) {
		manager.mu.RUnlock()
		return false
	}
	cancel := current.cancel
	manager.mu.RUnlock()
	cancel()
	return true
}

func (manager *Manager) Close() {
	if manager == nil {
		return
	}
	manager.mu.Lock()
	manager.closed = true
	for _, current := range manager.entries {
		if current.cancel != nil && !terminal(current.status.State) {
			current.cancel()
		}
	}
	manager.mu.Unlock()
	manager.wait.Wait()
}

func (manager *Manager) setState(current *entry, state State) {
	manager.mu.Lock()
	if !terminal(current.status.State) {
		current.status.State = state
		if state == StateRunning {
			current.started = processmeasure.NewStopwatch()
		}
		manager.publishLocked(current.status)
	}
	manager.mu.Unlock()
}

func (manager *Manager) publishLocked(status Status) {
	if manager.notify == nil {
		return
	}
	manager.eventID++
	manager.notify(Event{Sequence: manager.eventID, Status: cloneStatus(status)})
}

func (manager *Manager) trimLocked() {
	for len(manager.entries) > manager.limit {
		removed := false
		for index, id := range manager.order {
			if current := manager.entries[id]; current != nil && terminal(current.status.State) {
				delete(manager.entries, id)
				manager.order = append(manager.order[:index], manager.order[index+1:]...)
				removed = true
				break
			}
		}
		if !removed {
			return
		}
	}
}

func terminal(state State) bool {
	return state == StateCompleted || state == StateBlocked || state == StateCancelled || state == StateFailed
}

// trendThinning: a full series keeps one value in trendThinning.
const trendThinning = 2

// trend appends a repeated metric's report to its series, seeded with the
// first report; past limit values, the series thins and Stride grows.
func trend(series []Series, previous, next Metric, limit int) []Series {
	index := slices.IndexFunc(series, func(value Series) bool { return value.Name == next.Name })
	if index < 0 {
		index = len(series)
		series = append(series, Series{Name: next.Name, Reports: 1, Stride: 1, Values: []float64{previous.Value}})
	}
	current := &series[index]
	if current.Reports%current.Stride == 0 {
		current.Values = append(current.Values, next.Value)
		if len(current.Values) > limit {
			kept := make([]float64, 0, limit)
			for position := 0; position < len(current.Values); position += trendThinning {
				kept = append(kept, current.Values[position])
			}
			current.Values, current.Stride = kept, current.Stride*trendThinning
		}
	}
	current.Reports++
	return series
}

func cloneStatus(status Status) Status {
	status.Series = slices.Clone(status.Series)
	for index := range status.Series {
		status.Series[index].Values = slices.Clone(status.Series[index].Values)
	}
	status.Metrics = slices.Clone(status.Metrics)
	status.Outputs = slices.Clone(status.Outputs)
	status.Attempts = slices.Clone(status.Attempts)
	if status.Run != nil {
		run := *status.Run
		status.Run = &run
	}
	if status.Progress.Total != nil {
		total := *status.Progress.Total
		status.Progress.Total = &total
	}
	if status.Recovery != nil {
		recovery := status.Recovery.Clone()
		status.Recovery = &recovery
	}
	return status
}

// operationReporter reports for the one attempt it was made for: once that
// attempt is terminal its reports are ignored, even when a recovery has put a
// new attempt under the same identity.
type operationReporter struct {
	manager *Manager
	entry   *entry
}

func (reporter operationReporter) OperationID() artifact.ID { return reporter.entry.status.ID }

// Attempt records ordered serving evidence.
func (reporter operationReporter) Attempt(id artifact.ID) {
	if id.Kind() != artifact.KindEvidence {
		return
	}
	reporter.manager.mu.Lock()
	if current := reporter.entry; !terminal(current.status.State) && !slices.Contains(current.status.Attempts, id) {
		current.status.Attempts = append(current.status.Attempts, id)
		if len(current.status.Attempts) > reporter.manager.limit {
			current.status.Attempts = slices.Clone(current.status.Attempts[len(current.status.Attempts)-reporter.manager.limit:])
		}
		reporter.manager.publishLocked(current.status)
	}
	reporter.manager.mu.Unlock()
}

func (reporter operationReporter) Progress(completed uint64, total *uint64) {
	reporter.manager.mu.Lock()
	defer reporter.manager.mu.Unlock()
	if current := reporter.entry; !terminal(current.status.State) {
		current.status.Progress.Completed = completed
		current.status.Progress.Total = nil
		if total != nil {
			value := *total
			current.status.Progress.Total = &value
		}
		if elapsed, err := current.started.Elapsed(); err != nil {
			current.status.Progress.ElapsedUnread = err.Error()
		} else {
			current.status.Progress.ElapsedMS = float64(elapsed) / float64(time.Millisecond)
		}
		reporter.manager.publishLocked(current.status)
	}
}

func (reporter operationReporter) Metric(metric Metric) {
	if metric.Name == "" || !checked.Finite64(metric.Value) {
		return
	}
	reporter.manager.mu.Lock()
	defer reporter.manager.mu.Unlock()
	if current := reporter.entry; !terminal(current.status.State) {
		for index := range current.status.Metrics {
			if current.status.Metrics[index].Name == metric.Name {
				current.status.Series = trend(current.status.Series, current.status.Metrics[index], metric, reporter.manager.limit)
				current.status.Metrics[index] = metric
				reporter.manager.publishLocked(current.status)
				return
			}
		}
		current.status.Metrics = append(current.status.Metrics, metric)
		if len(current.status.Metrics) > reporter.manager.limit {
			current.status.Metrics = slices.Clone(current.status.Metrics[len(current.status.Metrics)-reporter.manager.limit:])
		}
		reporter.manager.publishLocked(current.status)
	}
}

// Text replaces the running operation's text. One over the bound is refused
// whole: a text is read as JSON, which a cut one no longer is.
func (reporter operationReporter) Text(text string) {
	if len(text) > textBytesMost {
		return
	}
	reporter.manager.mu.Lock()
	defer reporter.manager.mu.Unlock()
	if current := reporter.entry; !terminal(current.status.State) {
		current.status.Text = text
		reporter.manager.publishLocked(current.status)
	}
}

func (reporter operationReporter) Publishing() {
	reporter.manager.setState(reporter.entry, StatePublishing)
}
