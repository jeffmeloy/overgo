package processcontrol

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"

	"overgo/internal/envsetting"
)

var resourceMu sync.Mutex
var claimedResources = map[string]bool{}

const inheritedResourcesEnvironment = "OVERGO_PROCESS_RESOURCES"

// ErrResourceBusy means another process owns the requested physical resource.
var ErrResourceBusy = errors.New("physical resource is already reserved")

// ResourceBusyError is the contention of one named resource: a waiter
// reads the name from it and waits on that resource's holders.
type ResourceBusyError struct{ Name string }

// Error names the resource beside the contention sentinel.
func (e *ResourceBusyError) Error() string {
	return fmt.Sprintf("%v: %q", ErrResourceBusy, e.Name)
}

// Is matches the contention sentinel.
func (e *ResourceBusyError) Is(target error) bool { return errors.Is(target, ErrResourceBusy) }

// ResourceBusyExitCode carries resource contention across supervised command
// boundaries using BSD EX_TEMPFAIL (https://man.openbsd.org/sysexits).
// Overgo commands emit this status only for ErrResourceBusy.
const ResourceBusyExitCode = 75

// ErrDeviceMemory means the device could not allocate the requested memory.
var ErrDeviceMemory = errors.New("insufficient GPU memory")

// DeviceMemoryExitCode carries device allocation failure across supervised
// commands using BSD EX_OSERR. Overgo emits it only for device out-of-memory.
const DeviceMemoryExitCode = 71

// ErrIncompleteRun means a supervised run yielded or paused before completing
// all of its work: results already written remain valid, but the run itself
// must not be credited as completed.
var ErrIncompleteRun = errors.New("incomplete run: yielded before finishing")

// IncompleteRunExitCode carries an incomplete (yielded/paused) outcome across
// supervised command boundaries using BSD EX_PROTOCOL (76). Overgo emits it
// only for ErrIncompleteRun.
const IncompleteRunExitCode = 76

// ClaimResource reserves a physical resource for this process and its supervised
// children until they exit. Names must identify hardware, independent of stores
// and worktrees. A child may reenter its inherited reservation. Contention fails
// immediately; heartbeat age grants no authority. Unsupported platforms refuse.
func ClaimResource(name string) error {
	if !validResourceName(name) {
		return errors.New("processcontrol: invalid physical resource name")
	}
	resourceMu.Lock()
	defer resourceMu.Unlock()
	if err := claimResource(name); err != nil {
		return err
	}
	claimedResources[name] = true
	return nil
}

// ShareResource admits an independent consumer until its release function runs
// or its process exits. Exclusive owners admit only their own descendants.
// Allocation remains the device driver's authority; this claim grants no bytes.
func ShareResource(name string) (func() error, error) {
	if !validResourceName(name) {
		return nil, errors.New("processcontrol: invalid physical resource name")
	}
	resourceMu.Lock()
	defer resourceMu.Unlock()
	return shareResource(name)
}

// HoldResource admits one holder alone until its release function runs or its
// process exits: ClaimResource's exclusion that ends before the process does,
// for a hold taken around one piece of work. Shared holders and other exclusive
// holders see contention while it lasts, and its release wakes the waiters on
// the resource (AwaitResource). It grants no bytes and contains no children.
func HoldResource(name string) (func() error, error) {
	if !validResourceName(name) {
		return nil, errors.New("processcontrol: invalid physical resource name")
	}
	resourceMu.Lock()
	defer resourceMu.Unlock()
	return holdResource(name)
}

func validResourceName(name string) bool {
	return name != "" && strings.TrimSpace(name) == name && !strings.ContainsRune(name, 0)
}

// ResourceTransaction serializes one physical-resource mutation across processes.
// Ownership ends with the callback or owning thread's death; no ledger is kept.
func ResourceTransaction(name string, action func() error) error {
	if !validResourceName(name) || action == nil {
		return errors.New("processcontrol: invalid resource transaction")
	}
	return resourceTransaction(name, action)
}

// ResourceTransactionHeld says whether another holds the transaction on name (ResourceTransaction) now, without
// waiting for it to end.
func ResourceTransactionHeld(name string) (bool, error) {
	if !validResourceName(name) {
		return false, errors.New("processcontrol: invalid resource transaction")
	}
	return resourceTransactionHeld(name)
}

// inheritedResources reacquires handles before launching further descendants.
// Names carry identity only; the OS still proves membership or exclusivity.
func inheritedResources() error {
	value := envsetting.Neutral(inheritedResourcesEnvironment, "passes a campaign's resource bounds to a child process")
	if value == "" {
		return nil
	}
	var names []string
	if err := json.Unmarshal([]byte(value), &names); err != nil {
		return err
	}
	for _, name := range names {
		if err := ClaimResource(name); err != nil {
			return err
		}
	}
	return nil
}

// resourceEnvironment runs under resourceMu; a caller cannot drop reservations
// by replacing its command environment. Empty identity never grants a claim.
func resourceEnvironment(environment []string) []string {
	if len(claimedResources) == 0 {
		return environment
	}
	names := slices.Sorted(maps.Keys(claimedResources))
	payload, _ := json.Marshal(names)
	return append(slices.Clone(environment), inheritedResourcesEnvironment+"="+string(payload))
}
