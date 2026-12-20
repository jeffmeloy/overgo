package capabilityruntime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/jsonabbrev"
	"overgo/internal/modelrecipe"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/strictjson"
	"overgo/internal/workflowruntime"
)

var (
	ErrAdmissionQueueFull = errors.New("capability runtime: admission queue is full")
	ErrSessionUnavailable = errors.New("capability runtime: model session is unavailable")
	// ErrResidentRefuses is what a resident session's reset returns for a request it cannot take and a session loaded
	// for the request would: another geometry, checkpoint variant or attention, or a reset that left the session able
	// to take none. The director retires the session and serves the request from one loaded for it, and on no other
	// error of a reset: that fails the request and keeps the session, which a load would rebuild at full cost, so a
	// reset that fails otherwise leaves its session as it was.
	ErrResidentRefuses = errors.New("the resident session refuses the request; a session loaded for it takes it")
)

type sessionKey struct {
	model, recipe, resources artifact.ID
	device, policy           string
}

// SessionInput identifies request state that controls resident compatibility.
type SessionInput interface {
	SessionKey() (string, error)
}

type sessionEntry[Model any] struct {
	mu        sync.Mutex
	model     Model
	scope     artifact.ID
	ready     chan struct{}
	loadErr   error
	used      uint64
	borrowers int
	dead      bool
	closing   bool
	retiring  bool
	closed    bool
}

// ModelSessionDirector: bounded recipe-bound model sessions.
type ModelSessionDirector[Input, Model, Output any] struct {
	name     string
	device   string
	capacity int
	validate func(Input) error
	policy   func(Input) (string, error)
	load     func(context.Context, artifact.Repository, string, recipe.Program, Input) (Model, error)
	reset    func(context.Context, Model, Input) error
	bind     func(*workflowruntime.Runtime, artifact.ID, Model) error
	inputs   func(Input, artifact.Content, recipe.Definition) (map[recipe.PortName]workflowruntime.Value, error)
	// read reads what a request names into the input its session takes, only where the store holds no answer to the
	// request as it names it (ReadsOnMiss).
	read func(context.Context, artifact.Repository, string, Input) (Input, error)

	mu      sync.Mutex
	tick    uint64
	entries map[sessionKey]*sessionEntry[Model]
	changed chan struct{}
	closed  bool
	// shutting says a Close is closing the models, shut that one has, and
	// shutErr how it ended: closed alone says only that admission is.
	shutting, shut bool
	shutErr        error

	admissions    chan int
	admissionMu   sync.Mutex
	resident      Model
	residentSet   bool
	residentUsers int
	// residentReads counts the readings that hold the resident model on the card (ReadResident).
	residentReads int
	residentClose bool
	// parked is what the resident model is off the card for while ParkResident holds it, empty otherwise, and lost
	// the restore that failed to bring it back: no lease is admitted after it.
	parked        string
	lost          error
	waiters       int
	loads         uint64
	reuses        uint64
	evictions     uint64
	retirements   uint64
	retiring      int
	retiringUsers int

	// authorityProof is the store coordinate at which each selection's capability
	// authority was last validated, and authorityValid the selections validated at it:
	// a selection skips alias re-resolution only at the coordinate its own validation
	// succeeded at, never because the head did not move for another selection.
	authorityMu    sync.Mutex
	authorityProof headCoordinate
	authorityValid map[artifact.ID]struct{}
}

// headCoordinate is one exact store head.
type headCoordinate struct {
	head     artifact.CommitID
	sequence uint64
}

// headSource is a store that reports its head.
type headSource interface {
	Head() (artifact.CommitID, uint64)
}

// refreshExecution answers the selection's current capability authority. A
// selection validated at the store's current head is not validated again: the
// proof is its own, recorded only after its validation succeeded, at the head
// read before it began, so a refusal is never cached as success, a selection
// never borrows another's proof, and a store that moves during a validation
// leaves the next call to validate again.
func (c *ModelSessionDirector[Input, Model, Output]) refreshExecution(
	ctx context.Context,
	store artifact.Repository,
	execution modelrecipe.CapabilityEvidenceSelection,
) (modelrecipe.CapabilityEvidenceSelection, error) {
	source, tracked := store.(headSource)
	var at headCoordinate
	if tracked {
		at.head, at.sequence = source.Head()
		c.authorityMu.Lock()
		_, proven := c.authorityValid[execution.Identity]
		proven = proven && c.authorityProof == at
		c.authorityMu.Unlock()
		if proven {
			return execution, nil
		}
	}
	refreshed, err := modelrecipe.RefreshCapabilityExecution(ctx, store, execution)
	if err != nil || !tracked {
		return refreshed, err
	}
	c.authorityMu.Lock()
	defer c.authorityMu.Unlock()
	if c.authorityProof != at || c.authorityValid == nil {
		c.authorityProof, c.authorityValid = at, map[artifact.ID]struct{}{}
	}
	c.authorityValid[refreshed.Identity] = struct{}{}
	return refreshed, nil
}

// SessionLease: admitted use of one resident model session.
type SessionLease[Model any] struct {
	ID      int
	model   Model
	release func() error
	once    sync.Once
	err     error
}

// SessionSnapshot: current resident admission state.
type SessionSnapshot struct {
	Name        string `json:"name"`
	Device      string `json:"device"`
	Capacity    int    `json:"capacity"`
	Active      int    `json:"active"`
	Waiting     int    `json:"waiting"`
	Available   int    `json:"available"`
	Entries     int    `json:"entries"`
	Idle        int    `json:"idle"`
	Loads       uint64 `json:"loads"`
	Reuses      uint64 `json:"reuses"`
	Evictions   uint64 `json:"evictions"`
	Retirements uint64 `json:"retirements"`
	Retiring    int    `json:"retiring"`
	Closed      bool   `json:"closed"`
	// Parked says what the resident model is off the card for (ParkResident); empty while it serves.
	Parked string `json:"parked,omitempty"`
}

func (l *SessionLease[Model]) Model() Model { return l.model }

func (l *SessionLease[Model]) Release() error {
	if l != nil && l.release != nil {
		l.once.Do(func() { l.err = l.release() })
	}
	return l.err
}

// NewResidentModelSessionDirector adopts one compiled serving session.
func NewResidentModelSessionDirector[Model any](
	name, device string,
	capacity int,
	model Model,
) (*ModelSessionDirector[struct{}, Model, struct{}], error) {
	if name == "" || device == "" || capacity <= 0 {
		return nil, errors.New("capability runtime: incomplete resident model session director")
	}
	admissions := make(chan int, capacity)
	for id := range capacity {
		admissions <- id
	}
	return &ModelSessionDirector[struct{}, Model, struct{}]{
		name: name, device: device, capacity: capacity,
		entries: make(map[sessionKey]*sessionEntry[Model]), changed: make(chan struct{}),
		admissions: admissions, resident: model, residentSet: true,
	}, nil
}

// TryLease admits one request without waiting.
func (c *ModelSessionDirector[Input, Model, Output]) TryLease(requested int) (*SessionLease[Model], bool) {
	if c == nil || c.admissions == nil {
		return nil, false
	}
	c.admissionMu.Lock()
	defer c.admissionMu.Unlock()
	id := -1
	if requested < 0 {
		select {
		case id = <-c.admissions:
		default:
			return nil, false
		}
	} else {
		available := len(c.admissions)
		for range available {
			candidate := <-c.admissions
			if candidate == requested {
				id = candidate
			} else {
				c.admissions <- candidate
			}
			if id >= 0 {
				break
			}
		}
		if id < 0 {
			return nil, false
		}
	}
	c.mu.Lock()
	if c.closed || !c.residentSet || c.parked != "" || c.lost != nil {
		c.mu.Unlock()
		c.admissions <- id
		return nil, false
	}
	c.residentUsers++
	model := c.resident
	c.mu.Unlock()
	lease := &SessionLease[Model]{ID: id, model: model}
	lease.release = func() error {
		c.admissionMu.Lock()
		c.admissions <- id
		c.admissionMu.Unlock()
		c.mu.Lock()
		c.residentUsers--
		c.notify()
		c.mu.Unlock()
		return nil
	}
	return lease, true
}

// Lease parks behind resident capacity, and behind a resident model parked
// off the card (ParkResident) until it is back, while the request context
// remains live. At most one waiter per configured slot is admitted to the
// parking set; additional callers fail without joining an unbounded queue.
func (c *ModelSessionDirector[Input, Model, Output]) Lease(ctx context.Context, requested int) (*SessionLease[Model], error) {
	if c == nil || c.admissions == nil || ctx == nil {
		return nil, ErrSessionUnavailable
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if requested >= c.capacity {
		return nil, ErrSessionUnavailable
	}
	if lease, ok := c.TryLease(requested); ok {
		return lease, nil
	}
	c.mu.Lock()
	if err := c.unavailableLocked(); err != nil {
		c.mu.Unlock()
		return nil, err
	}
	if c.waiters >= c.capacity {
		c.mu.Unlock()
		return nil, ErrAdmissionQueueFull
	}
	c.waiters++
	c.mu.Unlock()
	defer func() {
		c.mu.Lock()
		c.waiters--
		c.mu.Unlock()
	}()
	for {
		c.mu.Lock()
		if err := c.unavailableLocked(); err != nil {
			c.mu.Unlock()
			return nil, err
		}
		changed := c.changed
		c.mu.Unlock()
		if lease, ok := c.TryLease(requested); ok {
			return lease, nil
		}
		select {
		case <-changed:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
}

// unavailableLocked is why no lease of the resident model can be waited for: admission closed, no resident model, or
// a park that did not bring it back. A parked model is waited for.
func (c *ModelSessionDirector[Input, Model, Output]) unavailableLocked() error {
	switch {
	case c.closed || !c.residentSet:
		return ErrSessionUnavailable
	case c.lost != nil:
		return fmt.Errorf("%w: the resident model was not restored after it was parked: %w", ErrSessionUnavailable, c.lost)
	}
	return nil
}

// Available is how many leases could be admitted now: none while the resident model is parked.
func (c *ModelSessionDirector[Input, Model, Output]) Available() int {
	if c == nil || c.admissions == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.parked != "" {
		return 0
	}
	return len(c.admissions)
}

// ReadResident runs read with the resident model on the card, and holds its release (ParkResident) and its close off
// until read returns, taking no admission slot and waiting for nothing. Where no resident model is on the card to read
// it runs nothing and reports false: one parked, or being parked with no lease left on it, closed with none, or lost
// by a restore that failed. A lease still out keeps the model on the card, so a reading its holder takes runs.
func (c *ModelSessionDirector[Input, Model, Output]) ReadResident(read func()) bool {
	if c == nil {
		return false
	}
	c.mu.Lock()
	if !c.residentSet || c.residentUsers == 0 && (c.parked != "" || c.closed || c.lost != nil) {
		c.mu.Unlock()
		return false
	}
	c.residentReads++
	c.mu.Unlock()
	defer func() {
		c.mu.Lock()
		c.residentReads--
		c.notify()
		c.mu.Unlock()
	}()
	read()
	return true
}

// ResidentPark gives a resident model's device memory back: what ParkResident parks. ReleaseDevice answers the restore
// that takes the memory back exactly when the model left the card, whether or not the release gave back all it held,
// and answers none for a release refused before it left: the model is then on the card as it was, and only a restore it
// answered exists to be run.
type ResidentPark interface {
	ReleaseDevice(context.Context) (restore func(context.Context) error, err error)
}

// Parkable is a resident model that says how it parks: Park answers nil where it cannot be parked.
type Parkable interface {
	Park() ResidentPark
}

// park is the resident model's park, nil where it cannot be parked.
func (c *ModelSessionDirector[Input, Model, Output]) park() ResidentPark {
	if parkable, ok := any(c.resident).(Parkable); ok && c.residentSet {
		return parkable.Park()
	}
	return nil
}

// Parks says the director's resident model can be parked (ParkResident).
func (c *ModelSessionDirector[Input, Model, Output]) Parks() bool {
	return c != nil && c.park() != nil
}

// ParkResident runs job with the resident model off the card for purpose, and is the one way the resident model leaves
// the card and comes back: the director parks the model it admits leases to, so nothing a lease runs on stays behind.
// Admission to it closes, so a lease asked for meanwhile waits for its return as one behind a full capacity does
// (Lease), within the same bound; every lease out returns; the model releases its memory; job runs; and the model
// restores it, whether job succeeded, failed or was cancelled, before admission opens. A release that fails runs no
// job: one that left the card is restored at once, and one refused before it left (ResidentPark) restores nothing and
// the model serves as it was; a reading on the card (ReadResident) holds the release off as a lease does. A restore
// that fails leaves no resident model, and every lease after it is refused with its error rather than left waiting for
// a model that is not coming back. A park asked for while another holds the
// model waits for it, and Close waits for a park to restore the model before closing it. A resident that cannot be
// parked (Parks) is refused and keeps serving.
func (c *ModelSessionDirector[Input, Model, Output]) ParkResident(ctx context.Context, purpose string, job func(context.Context) error) error {
	if c == nil || c.admissions == nil || ctx == nil || purpose == "" || job == nil {
		return errors.New("capability runtime: incomplete resident park")
	}
	park := c.park()
	if park == nil {
		return errors.New("capability runtime: the resident model cannot be parked")
	}
	c.mu.Lock()
	for {
		if err := c.unavailableLocked(); err != nil {
			c.mu.Unlock()
			return err
		}
		if c.parked == "" {
			break
		}
		if err := c.awaitLocked(ctx); err != nil {
			return err
		}
	}
	c.parked = purpose
	c.notify()
	for (c.residentUsers > 0 || c.residentReads > 0) && !c.closed {
		if err := c.awaitLocked(ctx); err != nil {
			c.mu.Lock()
			c.unparkLocked()
			c.mu.Unlock()
			return err
		}
	}
	if c.closed {
		c.unparkLocked()
		c.mu.Unlock()
		return ErrSessionUnavailable
	}
	c.mu.Unlock()
	restore, err := park.ReleaseDevice(ctx)
	if err == nil {
		err = job(ctx)
	}
	var restoreErr error
	if restore != nil {
		restoreErr = restore(context.WithoutCancel(ctx))
	}
	c.mu.Lock()
	c.parked, c.lost = "", restoreErr
	c.notify()
	c.mu.Unlock()
	return errors.Join(err, restoreErr)
}

// unparkLocked opens admission again on a park that released nothing: the model serves as it was.
func (c *ModelSessionDirector[Input, Model, Output]) unparkLocked() {
	c.parked = ""
	c.notify()
}

// awaitLocked waits, with c.mu held on the call, for the director's next change or the end of ctx; it returns with c.mu
// held after a change and released after ctx ends.
func (c *ModelSessionDirector[Input, Model, Output]) awaitLocked(ctx context.Context) error {
	changed := c.changed
	c.mu.Unlock()
	select {
	case <-changed:
		c.mu.Lock()
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (c *ModelSessionDirector[Input, Model, Output]) Snapshot() SessionSnapshot {
	if c == nil {
		return SessionSnapshot{}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	available := 0
	if c.admissions != nil && c.parked == "" {
		available = len(c.admissions)
	}
	var noBorrowers int
	active, idle, busy := c.residentUsers+c.retiringUsers, noBorrowers, noBorrowers
	for _, entry := range c.entries {
		active += entry.borrowers
		if entry.borrowers == noBorrowers {
			idle++
		} else {
			busy++
		}
	}
	if c.admissions == nil {
		available = c.capacity - busy - c.retiring
	}
	return SessionSnapshot{
		Name: c.name, Device: c.device, Capacity: c.capacity,
		Active: active, Waiting: c.waiters, Available: available,
		Entries: len(c.entries), Idle: idle,
		Loads: c.loads, Reuses: c.reuses, Evictions: c.evictions,
		Retirements: c.retirements, Retiring: c.retiring,
		Closed: c.closed, Parked: c.parked,
	}
}

func NewModelSessionDirector[Input SessionInput, Model, Output any](
	name, device string,
	capacity int,
	validate func(Input) error,
	load func(context.Context, artifact.Repository, string, recipe.Program, Input) (Model, error),
	reset func(context.Context, Model, Input) error,
	bind func(*workflowruntime.Runtime, artifact.ID, Model) error,
) (*ModelSessionDirector[Input, Model, Output], error) {
	return newModelSessionDirector[Input, Model, Output](
		name, device, capacity, validate, func(input Input) (string, error) { return input.SessionKey() }, load, reset, bind,
		func(input Input, content artifact.Content, definition recipe.Definition) (map[recipe.PortName]workflowruntime.Value, error) {
			if len(definition.Inputs) != 1 {
				return nil, errors.New("capability runtime: scalar program identity differs")
			}
			port := definition.Inputs[0]
			return map[recipe.PortName]workflowruntime.Value{
				port.Name: workflowruntime.ArtifactValue(port.Data, input, content),
			}, nil
		},
	)
}

// NewComponentSessionDirector: recipe-component lease owner.
func NewComponentSessionDirector[Model any](name, device string, capacity int) (*ModelSessionDirector[struct{}, Model, struct{}], error) {
	if name == "" || device == "" || capacity <= 0 {
		return nil, errors.New("capability runtime: incomplete component session director")
	}
	director := &ModelSessionDirector[struct{}, Model, struct{}]{
		name: name, device: device, capacity: capacity,
		entries: make(map[sessionKey]*sessionEntry[Model]), changed: make(chan struct{}),
	}
	holdsSessions(director, true)
	return director, nil
}

// LeaseComponent: exclusive use under its compiled lifetime.
func (c *ModelSessionDirector[Input, Model, Output]) LeaseComponent(
	ctx context.Context,
	component modelrecipe.ComponentSession,
	load func(context.Context) (Model, error),
) (*SessionLease[Model], error) {
	if c == nil || ctx == nil || load == nil || !component.Identity.Valid() || !component.Model.Valid() || component.Session == "" {
		return nil, errors.New("capability runtime: incomplete component lease")
	}
	key := sessionKey{
		model: component.Model, resources: component.Identity,
		device: c.device, policy: string(component.Session),
	}
	entry, _, err := c.leaseEntry(ctx, key, component.Identity, nil, load)
	if err != nil {
		return nil, err
	}
	lease := &SessionLease[Model]{model: entry.model}
	lease.release = func() error {
		var closeErr error
		if component.Session == recipe.SessionRequest {
			closeErr = c.keep(ctx, key, entry)
		}
		c.release(entry)
		return closeErr
	}
	return lease, nil
}

// MappedInput binds one JSON request field to a typed recipe port.
type MappedInput struct {
	Value   any
	Content artifact.Content
}

// NewMappedModelSessionDirector: multi-input session authority.
func NewMappedModelSessionDirector[Input SessionInput, Model, Output any](
	name, device string,
	capacity int,
	validate func(Input) error,
	load func(context.Context, artifact.Repository, string, recipe.Program, Input) (Model, error),
	reset func(context.Context, Model, Input) error,
	bind func(*workflowruntime.Runtime, artifact.ID, Model) error,
	mapInputs func(Input) (map[recipe.PortName]MappedInput, error),
) (*ModelSessionDirector[Input, Model, Output], error) {
	if mapInputs == nil {
		return nil, errors.New("capability runtime: input mapper is nil")
	}
	return newModelSessionDirector[Input, Model, Output](
		name, device, capacity, validate, func(input Input) (string, error) { return input.SessionKey() }, load, reset, bind,
		func(input Input, request artifact.Content, definition recipe.Definition) (map[recipe.PortName]workflowruntime.Value, error) {
			mapped, err := mapInputs(input)
			if err != nil {
				return nil, err
			}
			if len(mapped) != len(definition.Inputs) {
				return nil, errors.New("capability runtime: mapped input set differs")
			}
			values := make(map[recipe.PortName]workflowruntime.Value, len(mapped))
			for _, port := range definition.Inputs {
				input, ok := mapped[port.Name]
				if !ok {
					return nil, fmt.Errorf("capability runtime: mapped input %q is absent", port.Name)
				}
				if err := input.Content.Validate(); err != nil {
					return nil, err
				}
				value := workflowruntime.ArtifactValue(port.Data, input.Value, input.Content)
				value.Request = &request
				values[port.Name] = value
			}
			return values, nil
		},
	)
}

func newModelSessionDirector[Input, Model, Output any](
	name, device string,
	capacity int,
	validate func(Input) error,
	policy func(Input) (string, error),
	load func(context.Context, artifact.Repository, string, recipe.Program, Input) (Model, error),
	reset func(context.Context, Model, Input) error,
	bind func(*workflowruntime.Runtime, artifact.ID, Model) error,
	inputs func(Input, artifact.Content, recipe.Definition) (map[recipe.PortName]workflowruntime.Value, error),
) (*ModelSessionDirector[Input, Model, Output], error) {
	if name == "" || device == "" || capacity <= 0 || validate == nil || policy == nil || load == nil || reset == nil || bind == nil {
		return nil, errors.New("capability runtime: incomplete model session director")
	}
	director := &ModelSessionDirector[Input, Model, Output]{
		name: name, device: device, capacity: capacity,
		validate: validate, policy: policy, load: load, reset: reset, bind: bind, inputs: inputs,
		entries: make(map[sessionKey]*sessionEntry[Model]), changed: make(chan struct{}),
	}
	holdsSessions(director, true)
	return director, nil
}

func (c *ModelSessionDirector[Input, Model, Output]) Executor() Executor {
	return c.execute
}

// ReadsOnMiss has the director seek a request's stored answer by the request as it names what it reads, and read
// those, by read from the model's path, only where the store holds none, before its session takes the request; the run
// then records the request as it named them. A served MOSS picture named its source by its stored identity, which names
// its bytes, and its bytes were read and written into the request before its answer was sought, so a repeat read them
// again (moss-served-repeat); an enhanced one's prompt was written by its enhancer chat before (enhanced-repeat). It
// returns the director.
func (c *ModelSessionDirector[Input, Model, Output]) ReadsOnMiss(read func(context.Context, artifact.Repository, string, Input) (Input, error)) *ModelSessionDirector[Input, Model, Output] {
	c.read = read
	return c
}

func (c *ModelSessionDirector[Input, Model, Output]) execute(
	ctx context.Context,
	store artifact.Repository,
	path string,
	execution modelrecipe.CapabilityEvidenceSelection,
	raw string,
) (any, error) {
	var zero Output
	execution, err := c.refreshExecution(ctx, store, execution)
	if err != nil {
		return zero, err
	}
	program := execution.Program
	read := processmeasure.Stage(ctx, "request read")
	input, content, err := decodeJSONInput(c.name, c.validate, program.Definition().Model, program, raw)
	read()
	if err != nil {
		return zero, err
	}
	return c.serve(ctx, store, path, execution, input, content)
}

// ExecuteInput serves a request its caller holds as a value, and records
// content as the request the run was given. A request resolved from another
// form is handed over as it stands: one that carries a clip's pixels is
// hundreds of megabytes as text, and writing and reading that took longer
// than the model. The content names the request exactly, since an identical
// one is answered from the store by it.
func (c *ModelSessionDirector[Input, Model, Output]) ExecuteInput(
	ctx context.Context,
	store artifact.Repository,
	path string,
	execution modelrecipe.CapabilityEvidenceSelection,
	input Input,
	content artifact.Content,
) (any, error) {
	var zero Output
	if c == nil {
		return zero, ErrSessionUnavailable
	}
	execution, err := c.refreshExecution(ctx, store, execution)
	if err != nil {
		return zero, err
	}
	if err := errors.Join(c.validate(input), content.Validate()); err != nil {
		return zero, err
	}
	return c.serve(ctx, store, path, execution, input, content)
}

// serve runs a decoded, valid request under an execution whose authority is
// current.
func (c *ModelSessionDirector[Input, Model, Output]) serve(
	ctx context.Context,
	store artifact.Repository,
	path string,
	execution modelrecipe.CapabilityEvidenceSelection,
	input Input,
	content artifact.Content,
) (any, error) {
	var zero Output
	program := execution.Program
	modelID := program.Definition().Model
	definition, resources := program.Definition(), execution.Resources
	identified := processmeasure.Stage(ctx, "request inputs identified")
	inputs, err := c.inputs(input, content, definition)
	identified()
	if err != nil {
		return zero, err
	}
	// A request the store already answers is answered from it: no session is leased and no model loaded.
	runKey := RunKeyOf[Model](definition, content)
	sought := processmeasure.Stage(ctx, "stored answer sought")
	output, result, held, err := measuredRun[Output](ctx, store, modelID, program, runKey, inputs, nil)
	sought()
	if err != nil || held {
		return Measured{Output: output, Run: result.Run.ID, Input: content}, err
	}
	// What the request names is read only now that no stored answer holds it (ReadsOnMiss); the run keeps content, the
	// request as it named it.
	if c.read != nil {
		reading := processmeasure.Stage(ctx, "named inputs read")
		input, err = c.read(ctx, store, path, input)
		if err == nil {
			err = c.validate(input)
		}
		if err == nil {
			inputs, err = c.inputs(input, content, definition)
		}
		reading()
		if err != nil {
			return zero, err
		}
	}
	keyed := processmeasure.Stage(ctx, "session identified")
	policy, err := c.policy(input)
	keyed()
	if err != nil || policy == "" {
		return zero, errors.Join(errors.New("capability runtime: invalid execution policy"), err)
	}
	key := sessionKey{
		model: modelID, recipe: definition.ID, resources: resources.Identity,
		device: c.device, policy: policy,
	}

	// A session leased resident loaded nothing for this run: its load is zero.
	leased := processmeasure.Stage(ctx, "model session leased")
	var entry *sessionEntry[Model]
	var loaded time.Duration
	for attempt := 0; ; attempt++ {
		var fresh bool
		entry, fresh, loaded, err = c.lease(ctx, store, path, key, execution, input)
		if err != nil || fresh {
			break
		}
		resetErr := c.reset(ctx, entry.model, input)
		if resetErr == nil {
			break
		}
		// A reset that failed otherwise than by refusing the request, a read or an allocation, a cancellation among
		// them, fails the request and leaves the session resident: a fresh load would rebuild it at full cost, and the
		// next request resets it again.
		if !errors.Is(resetErr, ErrResidentRefuses) {
			err = fmt.Errorf("capability runtime: the resident %s session did not reset for the request: %w", c.name, resetErr)
			c.release(entry)
			break
		}
		// A resident session that cannot take the request is retired, and the
		// request is served by a session loaded for it, as it would have been
		// with none resident: what a session needs beside what it holds, to
		// take another request, may not fit where a session alone does. A
		// request that was cancelled ends there, and so does one that a second
		// session refuses.
		err = c.retire(ctx, key, entry, resetErr)
		c.release(entry)
		if ctx.Err() != nil || attempt != 0 {
			break
		}
	}
	leased()
	if err != nil {
		return zero, err
	}
	defer c.release(entry)
	recorded := processmeasure.Stage(ctx, "run recorded")
	output, result, executeErr := ExecuteMeasured[Output](
		ctx, store, modelID, program, runKey, inputs,
		func(runtime *workflowruntime.Runtime) error { return c.bind(runtime, modelID, entry.model) },
	)
	recorded()
	measured := Measured{Run: result.Run.ID}
	if executeErr == nil {
		measured = measure(output, entry.model, result, loaded, program)
	}
	measured.Input = content
	if executeErr != nil {
		err = c.retire(ctx, key, entry, executeErr)
	} else if resources.RequestScoped() {
		err = c.keep(ctx, key, entry)
	}
	return measured, err
}

func (c *ModelSessionDirector[Input, Model, Output]) lease(
	ctx context.Context,
	store artifact.Repository,
	path string,
	key sessionKey,
	execution modelrecipe.CapabilityEvidenceSelection,
	input Input,
) (*sessionEntry[Model], bool, time.Duration, error) {
	var loaded uint64
	entry, fresh, err := c.leaseEntry(ctx, key, execution.Scope,
		func(ctx context.Context) error {
			_, err := c.refreshExecution(ctx, store, execution)
			return err
		},
		func(ctx context.Context) (Model, error) {
			// A model about to load takes the card back from the sessions requests left loaded (keep), as a text model
			// does as it opens; the session being loaded is not ready, so it is not among them.
			if _, err := ReleaseIdleSessions(ctx); err != nil {
				var none Model
				return none, err
			}
			clock := processmeasure.NewStopwatch()
			model, err := c.load(ctx, store, path, execution.Program, input)
			// A wall the clock could not read stays zero: absent, not guessed.
			loaded, _ = clock.Elapsed()
			return model, err
		})
	return entry, fresh, time.Duration(loaded), err
}

func (c *ModelSessionDirector[Input, Model, Output]) leaseEntry(
	ctx context.Context,
	key sessionKey,
	scope artifact.ID,
	refresh func(context.Context) error,
	load func(context.Context) (Model, error),
) (*sessionEntry[Model], bool, error) {
	for {
		if err := ctx.Err(); err != nil {
			return nil, false, err
		}
		c.mu.Lock()
		if c.closed {
			c.mu.Unlock()
			return nil, false, errors.New("capability runtime: model session director is closed")
		}
		c.tick++
		retired := c.supersedeLocked(scope, key)
		if len(retired) > 0 {
			c.notify()
			c.mu.Unlock()
			for _, stale := range retired {
				c.finishRetirement(context.WithoutCancel(ctx), stale)
			}
			continue
		}
		if entry, ok := c.entries[key]; ok {
			entry.scope = scope
			entry.used = c.tick
			select {
			case <-entry.ready:
				if entry.loadErr != nil {
					loadErr := entry.loadErr
					c.mu.Unlock()
					return nil, false, loadErr
				}
				if entry.mu.TryLock() {
					if entry.dead {
						entry.mu.Unlock()
						c.mu.Unlock()
						continue
					}
					entry.borrowers++
					c.reuses++
					c.mu.Unlock()
					return entry, false, nil
				}
				changed := c.changed
				if err := c.parkLocked(ctx, changed); err != nil {
					return nil, false, err
				}
				continue
			default:
				if err := c.parkLocked(ctx, entry.ready); err != nil {
					return nil, false, err
				}
				if entry.loadErr != nil {
					return nil, false, entry.loadErr
				}
				continue
			}
		}
		if len(c.entries)+c.retiring >= c.capacity {
			oldestKey, oldest := c.oldestIdle()
			if oldest == nil {
				changed := c.changed
				if err := c.parkLocked(ctx, changed); err != nil {
					return nil, false, err
				}
				continue
			}
			// An evicted model keeps its place in the capacity until its Close returns: it is retiring, like a superseded one.
			oldest.dead = true
			oldest.closing = true
			oldest.retiring = true
			delete(c.entries, oldestKey)
			c.evictions++
			c.retiring++
			c.notify()
			c.mu.Unlock()
			if err := c.finishRetirement(context.WithoutCancel(ctx), oldest); err != nil {
				return nil, false, err
			}
			continue
		}
		entry := &sessionEntry[Model]{
			ready: make(chan struct{}), scope: scope, used: c.tick, borrowers: 1,
		}
		c.entries[key] = entry
		c.notify()
		c.mu.Unlock()
		model, err := load(ctx)
		if err == nil && refresh != nil {
			err = refresh(ctx)
		}
		entry.mu.Lock()
		entry.model, entry.loadErr = model, err
		close(entry.ready)
		c.mu.Lock()
		if err == nil {
			c.loads++
		} else {
			entry.dead = true
			if c.entries[key] == entry {
				delete(c.entries, key)
				entry.retiring = true
				c.retiring++
				c.retiringUsers += entry.borrowers
			}
		}
		dead := entry.dead
		c.notify()
		c.mu.Unlock()
		if err != nil {
			entry.mu.Unlock()
			c.releaseBorrower(entry)
			return nil, false, err
		}
		if dead {
			entry.mu.Unlock()
			c.releaseBorrower(entry)
			return nil, false, errors.New("capability runtime: model session director is closed")
		}
		return entry, true, nil
	}
}

// parkLocked joins the bounded, context-aware wait set and releases c.mu.
func (c *ModelSessionDirector[Input, Model, Output]) parkLocked(ctx context.Context, signal <-chan struct{}) error {
	if c.waiters >= c.capacity {
		c.mu.Unlock()
		return ErrAdmissionQueueFull
	}
	c.waiters++
	c.mu.Unlock()
	var err error
	select {
	case <-signal:
	case <-ctx.Done():
		err = ctx.Err()
	}
	c.mu.Lock()
	c.waiters--
	c.notify()
	c.mu.Unlock()
	return err
}

// Close stops admission and closes every model the director holds, once. It
// waits for the leases that are out and the entries being retired, and a wait
// that is cancelled leaves admission closed and the models open: asked again,
// Close goes on from there, so a shutdown that was cancelled, its lease
// returned, closes on the next call what the first did not, where a call
// that found admission closed once answered that all was done. While one call
// is closing the models another waits for it, and it and every call after
// end as that one ended.
func (c *ModelSessionDirector[Input, Model, Output]) Close(ctx context.Context) error {
	c.mu.Lock()
	if !c.closed {
		c.closed = true
		c.notify()
	}
	for c.residentUsers > 0 || c.residentReads > 0 || c.retiring > 0 || c.shutting || c.parked != "" {
		changed := c.changed
		c.mu.Unlock()
		select {
		case <-changed:
		case <-ctx.Done():
			return ctx.Err()
		}
		c.mu.Lock()
	}
	if c.shut {
		defer c.mu.Unlock()
		return c.shutErr
	}
	c.shutting = true
	entries := make([]*sessionEntry[Model], 0, len(c.entries))
	for key, entry := range c.entries {
		entry.dead = true
		entries = append(entries, entry)
		delete(c.entries, key)
	}
	c.notify()
	resident, closeResident := c.resident, c.residentSet && !c.residentClose
	c.residentClose = true
	c.mu.Unlock()
	var result error
	for _, entry := range entries {
		<-entry.ready
		entry.mu.Lock()
		result = errors.Join(result, closeEntry(context.WithoutCancel(ctx), entry))
		entry.mu.Unlock()
	}
	if closeResident {
		result = errors.Join(result, closeModel(context.WithoutCancel(ctx), resident))
	}
	c.mu.Lock()
	c.shutting, c.shut, c.shutErr = false, true, result
	c.notify()
	c.mu.Unlock()
	holdsSessions(c, false)
	return result
}

func (c *ModelSessionDirector[Input, Model, Output]) oldestIdle() (sessionKey, *sessionEntry[Model]) {
	var oldestKey sessionKey
	var oldest *sessionEntry[Model]
	for key, entry := range c.entries {
		if entry.borrowers == 0 && (oldest == nil || entry.used < oldest.used) {
			oldestKey, oldest = key, entry
		}
	}
	return oldestKey, oldest
}

func (c *ModelSessionDirector[Input, Model, Output]) retire(ctx context.Context, key sessionKey, entry *sessionEntry[Model], cause error) error {
	c.mu.Lock()
	entry.dead = true
	entry.closing = true
	if c.entries[key] == entry {
		delete(c.entries, key)
		c.retirements++
	}
	// The entry counts as retiring, its borrowers as retiring users, until its Close returns: a replacement
	// does not load beside it and a closing director waits for it. The caller holds the entry's lock.
	if !entry.retiring {
		entry.retiring = true
		c.retiring++
		c.retiringUsers += entry.borrowers
	}
	c.notify()
	c.mu.Unlock()
	closeErr := closeEntry(context.WithoutCancel(ctx), entry)
	c.mu.Lock()
	if entry.retiring {
		entry.retiring = false
		c.retiring--
		c.retiringUsers -= entry.borrowers
	}
	c.notify()
	c.mu.Unlock()
	return errors.Join(cause, closeErr)
}

func (c *ModelSessionDirector[Input, Model, Output]) release(entry *sessionEntry[Model]) {
	entry.mu.Unlock()
	c.releaseBorrower(entry)
}

func (c *ModelSessionDirector[Input, Model, Output]) releaseBorrower(entry *sessionEntry[Model]) {
	c.mu.Lock()
	entry.borrowers--
	if entry.retiring {
		c.retiringUsers--
	}
	closeRetired := entry.borrowers == 0 && entry.dead && !entry.closing
	if closeRetired {
		entry.closing = true
	}
	c.notify()
	c.mu.Unlock()
	if closeRetired {
		c.finishRetirement(context.Background(), entry)
	}
}

func (c *ModelSessionDirector[Input, Model, Output]) supersedeLocked(
	scope artifact.ID,
	keep sessionKey,
) []*sessionEntry[Model] {
	if !scope.Valid() {
		return nil
	}
	var idle []*sessionEntry[Model]
	for key, entry := range c.entries {
		if key == keep || entry.scope != scope || entry.dead {
			continue
		}
		entry.dead = true
		entry.retiring = true
		delete(c.entries, key)
		c.retirements++
		c.retiring++
		c.retiringUsers += entry.borrowers
		select {
		case <-entry.ready:
			if entry.borrowers == 0 {
				entry.closing = true
				idle = append(idle, entry)
			}
		default:
		}
	}
	return idle
}

func (c *ModelSessionDirector[Input, Model, Output]) finishRetirement(ctx context.Context, entry *sessionEntry[Model]) error {
	entry.mu.Lock()
	err := closeEntry(ctx, entry)
	entry.mu.Unlock()
	c.mu.Lock()
	if entry.retiring {
		entry.retiring = false
		c.retiring--
	}
	c.notify()
	c.mu.Unlock()
	return err
}

func (c *ModelSessionDirector[Input, Model, Output]) notify() {
	close(c.changed)
	c.changed = make(chan struct{})
}

func closeEntry[Model any](ctx context.Context, entry *sessionEntry[Model]) error {
	if entry.closed {
		return nil
	}
	entry.closed = true
	return closeModel(ctx, entry.model)
}

func decodeJSONInput[Input any](
	name string,
	validate func(Input) error,
	modelID artifact.ID,
	program recipe.Program,
	raw string,
) (Input, artifact.Content, error) {
	var input Input
	if err := strictjson.DecodeBytes([]byte(raw), &input); err != nil {
		return input, artifact.Content{}, fmt.Errorf("decode %s input: %w", name, err)
	}
	if err := validate(input); err != nil {
		return input, artifact.Content{}, err
	}
	if program.Definition().Model != modelID {
		return input, artifact.Content{}, errors.New("capability runtime: program model differs from binding")
	}
	content, err := RequestContent(name, input)
	return input, content, err
}

// RequestContent is the document a run of the capability named name records for its request (InputContent): the
// request a verification of it keeps and a render draws from (RetainedRequest).
func RequestContent(name string, value any) (artifact.Content, error) {
	return InputContent("overgo."+name+requestSchema, value)
}

// InputContent is the document a run records for a request, or for one of the
// inputs a request maps to a recipe's ports: the value whole when it is
// settings-sized, and its digest when it is over the inline bound. Such a
// value embeds bulk conditioning -- raw tensors, contexts, pixel buffers --
// that is provenance the digest carries, not knowledge the store archives
// (owner ruling 2026-08-27). The digest document keeps the full value's hash
// for identity and an abbreviated form for the reader; execution identity
// derives from it, so replay semantics are unchanged for any given value. The
// digest is taken from the value's bytes, never from a document of them: a
// document is bounded, and a clip's decoded pixels pass that bound at an
// ordinary size.
func InputContent(schema string, value any) (artifact.Content, error) {
	payload, err := json.Marshal(value)
	if err != nil {
		return artifact.Content{}, err
	}
	if len(payload) > inlineRequestBytes {
		return digestContent(schema, payload)
	}
	return artifact.JSONContract(artifact.KindFile, schema).ContentBytes(payload)
}

// inlineRequestBytes bounds the request document stored verbatim; a
// megabyte holds every settings-shaped request while excluding the
// embedded-tensor classes measured at tens of megabytes.
const inlineRequestBytes = 1 << 20

// requestSchema ends the schema of a request a run retains whole, and
// schemaVersion and digestMark are how the schema of a value's digest is made
// from the schema of the value: the mark goes before the version.
const (
	requestSchema = "-input.v1"
	schemaVersion = ".v1"
	digestMark    = "-digest"
)

// RetainedRequest is the request a run retained whole; an oversized request
// keeps only its digest, which nothing can execute.
func RetainedRequest(content artifact.Content) (string, bool) {
	descriptor := content.Descriptor
	return string(content.Data), descriptor.ID.Kind() == artifact.KindFile && strings.HasSuffix(descriptor.Schema, requestSchema)
}

// digestContent replaces an oversized value of the given schema with its
// durable footprint: the full value's digest and size for identity,
// and an abbreviated rendering for the reader.
func digestContent(schema string, full []byte) (artifact.Content, error) {
	id, err := artifact.IdentifyBytes(artifact.KindFile, full)
	if err != nil {
		return artifact.Content{}, err
	}
	var document any
	if err := json.Unmarshal(full, &document); err != nil {
		return artifact.Content{}, err
	}
	body := struct {
		RequestSHA256 string `json:"request_sha256"`
		RequestBytes  int    `json:"request_bytes"`
		Abbreviated   any    `json:"abbreviated"`
	}{
		RequestSHA256: id.String(),
		RequestBytes:  len(full),
		Abbreviated:   jsonabbrev.Value(document),
	}
	return artifact.JSONContent(
		artifact.JSONContract(artifact.KindFile, strings.TrimSuffix(schema, schemaVersion)+digestMark+schemaVersion), body,
	)
}

func decodeScalarInput[Input any](
	name string,
	validate func(Input) error,
	modelID artifact.ID,
	program recipe.Program,
	raw string,
) (Input, artifact.Content, error) {
	input, content, err := decodeJSONInput(name, validate, modelID, program, raw)
	if err != nil {
		return input, content, err
	}
	if definition := program.Definition(); definition.Model != modelID || len(definition.Inputs) != 1 {
		return input, artifact.Content{}, errors.New("capability runtime: scalar program identity differs")
	}
	return input, content, nil
}

func executeScalar[Input, Model, Output any](
	ctx context.Context,
	store artifact.Repository,
	modelID artifact.ID,
	program recipe.Program,
	content artifact.Content,
	input Input,
	model Model,
	bind func(*workflowruntime.Runtime, artifact.ID, Model) error,
) (Output, workflowruntime.Result, error) {
	definition := program.Definition()
	inputPort := definition.Inputs[0]
	return ExecuteMeasured[Output](
		ctx, store, modelID, program,
		RunKeyOf[Model](definition, content),
		map[recipe.PortName]workflowruntime.Value{
			inputPort.Name: workflowruntime.ArtifactValue(inputPort.Data, input, content),
		},
		func(runtime *workflowruntime.Runtime) error { return bind(runtime, modelID, model) },
	)
}

func closeModel[Model any](ctx context.Context, model Model) error {
	if closer, ok := any(model).(interface{ Close(context.Context) error }); ok {
		return closer.Close(ctx)
	}
	return nil
}
