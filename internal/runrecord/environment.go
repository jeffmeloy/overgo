package runrecord

import (
	"context"
	"errors"
	"fmt"
	"os"
	"reflect"
	"runtime"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/devicebudget"
	"overgo/internal/devicelibraries"
	"overgo/internal/recipe"
	"overgo/internal/textcheck"
)

const (
	EnvironmentMediaType = "application/vnd.overgo.run-environment+json"
	EnvironmentSchema    = "overgo/run-environment/v1"
)

var environmentCodec = sync.OnceValue(func() artifact.DocumentCodec[Environment] {
	return artifact.JSONDocumentCodec(
		"run record environment", artifact.KindEvidence, EnvironmentMediaType, EnvironmentSchema, canonicalizeEnvironment,
		func(value Environment) artifact.ID { return value.ID },
		func(value *Environment, id artifact.ID) { value.ID = id },
	)
})

// Environment defines immutable execution platform identity.
type Environment struct {
	Version uint16 `json:"version"`
	Host    string `json:"host"`
	OS      string `json:"os"`
	Arch    string `json:"arch"`
	Device  string `json:"device"`
	Backend string `json:"backend"`
	Driver  string `json:"driver"`
	Runtime string `json:"runtime,omitzero"`
	// DeviceBudgetBytes is the declared device budget the run was read under (devicebudget), none where unset: a reading
	// under a budget is its own environment, kept apart from the full card's, and an environment with none keeps its
	// identity (card-budgets/declared-budget).
	DeviceBudgetBytes uint64 `json:"device_budget_bytes,omitzero"`
	// Libraries are the device libraries the run's device work ran on, as the process loaded them
	// (devicelibraries.Loaded): the GPU driver, the CUDA version its library serves and each card's cuBLASLt numeric
	// environment. A reading after a driver or library change is another environment's, so the scorecard, which joins
	// and compares readings of one environment only, never judges a library's effect as the code's. A run that made no
	// context on a card names none and keeps the identity it had before environments named libraries; an environment
	// recorded before then that did run on a card names none too, its libraries unknown, and is no other environment's
	// (environment-names-libraries).
	Libraries devicelibraries.Libraries `json:"libraries,omitzero"`
	ID        artifact.ID               `json:"-"`
}

// NewEnvironment identifies a typed execution-platform record.
func NewEnvironment(environment Environment) (Environment, error) {
	return environmentCodec().NewInitial(environment)
}

// RequireEnvironment loads one exact execution-platform identity through the
// environment's owning document contract.
func RequireEnvironment(ctx context.Context, reader artifact.Reader, id artifact.ID) (Environment, error) {
	return environmentCodec().Require(ctx, reader, id)
}

// Machine is what an environment names of the machine a run took its readings on: its host, operating system and
// architecture. The device, backend, Go runtime and budget a run chose vary on one machine, and a reading under any of
// them is that machine's.
type Machine struct {
	Host string `json:"host"`
	OS   string `json:"os"`
	Arch string `json:"arch"`
}

// ThisMachine is the machine this process runs on, as its environments name it.
func ThisMachine() (Machine, error) {
	host, err := os.Hostname()
	if err != nil {
		return Machine{}, fmt.Errorf("run record: naming this machine: %w", err)
	}
	return Machine{Host: host, OS: runtime.GOOS, Arch: runtime.GOARCH}, nil
}

// CurrentEnvironment returns the process runtime identity, with the device libraries the process's device work has run
// on so far (devicelibraries.Loaded): a run named after its device work names the libraries it ran on.
func CurrentEnvironment(device, backend string) (Environment, error) {
	machine, err := ThisMachine()
	if err != nil {
		return Environment{}, err
	}
	budget, err := devicebudget.Declared()
	if err != nil {
		return Environment{}, err
	}
	return NewEnvironment(Environment{
		Host: machine.Host, OS: machine.OS, Arch: machine.Arch,
		Device: device, Backend: backend, Driver: "process", Runtime: runtime.Version(), DeviceBudgetBytes: budget,
		Libraries: devicelibraries.Loaded(),
	})
}

// Ran is the environment once the process's device work has run: an environment named before the work, as a training
// session's is when it is admitted, names the libraries the work ran on (devicelibraries.Loaded) for the records kept of
// it. One that names libraries already, from a reading of its card, names besides them what the work loaded after the
// reading, a cuDNN its first convolution loaded: it had kept its first reading, so a result that ran on cuDNN was kept
// under an environment no cuDNN upgrade changed (evaluators-name-libraries). A process that made no context leaves it
// as it is.
func (e Environment) Ran() (Environment, error) {
	return e.On(devicelibraries.Loaded())
}

// On is the environment of work that runs on libraries: one named before its card loads names the libraries a reading
// of the card gives (cublas.CardLibraries), so a result it looks up or keeps before the load is under the environment
// the load runs in. It names what it named and what libraries name together (devicelibraries.Libraries.With), so the
// order of two readings changes nothing they name; none leaves the environment as it is.
func (e Environment) On(libraries devicelibraries.Libraries) (Environment, error) {
	with := e.Libraries.With(libraries)
	if reflect.DeepEqual(e.Libraries, with) {
		return e, nil
	}
	e.Libraries = with
	return NewEnvironment(e)
}

// RecipeDevice names where a recipe's work is done, as its environment
// records it: the host when every node is placed there, and otherwise the
// CUDA device a recipe with a node off the host is loaded on.
func RecipeDevice(definition recipe.Definition) (device, backend string) {
	for _, node := range definition.Nodes {
		if node.Placement != recipe.PlacementHost {
			return "cuda:0", "cuda"
		}
	}
	return "host", "go"
}

func (e Environment) ValidateIdentity() error {
	return environmentCodec().ValidateIdentity(e)
}

func (e Environment) Content() (artifact.Content, error) {
	return environmentCodec().Content(e)
}

func (e Environment) Batch(key string) (artifact.Batch, error) {
	return environmentCodec().Batch(key, e, nil, nil)
}

// Publish records the environment in store, keyed by what is run under it (purpose, such as serving), where every
// record that cites it reads it. An identical environment published before is already the stored fact, so publishing
// it again, as a restart on the same machine does, changes nothing and refuses nothing.
func (e Environment) Publish(ctx context.Context, store artifact.Repository, purpose string) error {
	batch, err := e.Batch(purpose + "/environment/" + e.ID.String())
	if err != nil {
		return err
	}
	_, err = artifact.Publish(ctx, store, batch)
	return err
}

func canonicalizeEnvironment(environment *Environment) error {
	valid := func(value string) bool { return textcheck.Bounded(value, len(value), "\x00\r\n") }
	if environment == nil || environment.Version != artifact.InitialDocumentVersion ||
		!valid(environment.Host) || !valid(environment.OS) || !valid(environment.Arch) || !valid(environment.Device) ||
		!valid(environment.Backend) || !valid(environment.Driver) || environment.Runtime != "" && !valid(environment.Runtime) ||
		!environment.Libraries.Valid() {
		return errors.New("run record: invalid environment")
	}
	return nil
}

// Machine is the machine the environment names.
func (e Environment) Machine() Machine { return Machine{Host: e.Host, OS: e.OS, Arch: e.Arch} }

// String names the machine by its host, then its operating system and architecture.
func (machine Machine) String() string {
	return machine.Host + " (" + machine.OS + "/" + machine.Arch + ")"
}

// ParseEnvironment reads an environment record's content.
func ParseEnvironment(content []byte) (Environment, error) { return environmentCodec().Parse(content) }
