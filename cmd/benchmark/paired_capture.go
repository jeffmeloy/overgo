package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/benchmarkrecord"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/inference"
	"overgo/internal/inferencesurface"
	"overgo/internal/landing"
	"overgo/internal/modelcli"
	"overgo/internal/quietmachine"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/tokenizer"
)

// pairedLoad is the one load a paired serving measurement passes both arms on (inference.Runner): the switch between
// the arms' projection paths, a pass of a prompt and its forced continuation on the path the load is on, the context
// the path's cache layout holds within the card's budget, and the most tokens the load reads of a prompt a chunk.
type pairedLoad interface {
	ServeProjections(context.Context, inference.ProjectionPath) error
	MeasurePass(ctx context.Context, prompt, forced []tokenizer.TokenID) (inference.MeasuredPass, error)
	UsableContext(budget uint64) (uint32, error)
	PromptChunkTokens() int
}

// pairedMachine is the machine a paired measurement runs on: its measurement turn, which the whole measurement holds
// as a timed measurement holds it (landing.Measuring), so the lanes and landings wait for it to end, and the build and
// test work that runs beside it there all the same, read as each pass starts and as it ends (quietmachine.WorkBeside).
type pairedMachine interface {
	Measuring(ctx context.Context, output io.Writer, run func() error) (landing.Reading, error)
	WorkBeside() []string
}

// hostMachine is the machine benchmark runs on.
type hostMachine struct{}

// Measuring holds this machine's measurement turn for run (landing.Measuring).
func (hostMachine) Measuring(ctx context.Context, output io.Writer, run func() error) (landing.Reading, error) {
	return landing.Measuring(ctx, output, run)
}

// WorkBeside names the build and test work beside this process on this machine now (quietmachine.WorkBeside).
func (hostMachine) WorkBeside() []string { return quietmachine.WorkBeside() }

// pairedOpening opens the load a paired measurement passes, taking the card, and answers the inputs the capture binds
// beside its passes and what closes the load, giving the card up.
type pairedOpening func(ctx context.Context) (pairedLoad, pairedInputs, func() error, error)

// pairedInputs is what a paired capture binds beside its passes: the frozen protocol, its prompts and forced
// continuation as token IDs, the checkpoint the load holds, the environment it runs in and the load itself, the
// measured tree's inference surface and commit, the projections that tree serves the checkpoint on (the candidate's),
// and the card's free bytes with the model loaded, the budget both arms' usable context is weighed at.
type pairedInputs struct {
	Protocol    benchmarkrecord.PairedServingProtocol
	Prompts     [][]tokenizer.TokenID
	Forced      []tokenizer.TokenID
	Model       artifact.ID
	Environment runrecord.Environment
	Load        benchmarkrecord.PairedServingLoad
	Surface     string
	Commit      string
	Served      inference.ProjectionPath
	Budget      uint64
}

// pairedArm is one arm a capture passes: its record and the path the switch puts the load on for it.
type pairedArm struct {
	record benchmarkrecord.PairedServingArm
	path   inference.ProjectionPath
}

// capturePaired passes both arms of the protocol on the load open opens, under the inputs it answers, and answers the
// record benchmark -record-paired commits. The control runs the projections the protocol names it by, the candidate
// those the measured tree serves; each pass puts the load on its arm's path and reads the prompt and its forced
// continuation (inference.Runner.MeasurePass), in the
// protocol's order: each prompt's warmups then its rounds, the control first in its even passes, every reading
// numbered by its place on the load. A pass that fails, whose graphs computed otherwise than its path, or whose decode
// replayed no graph it captured, is kept as that arm's failure at its place, never run again. Prompts or a forced
// continuation whose digests are not the protocol's, or a tree that serves the control's projections, are refused
// before any pass. It prints each pass to progress.
//
// The whole measurement holds machine's measurement turn (pairedMachine, landing.Measuring), taken before open takes
// the card and given up after the load closes, so it takes the two in the order the lanes take them, the machine and
// then the card: a calibration that opened its load first held the card while it waited for the machine, and a CUDA
// lane's test held the machine's shared side while it waited for the card. Waiting for the work that holds the machine
// first, the lanes' tests and the landings wait for it to end; each pass names the build and test work that ran beside
// it all the same (PairedServingReading.Competing), which keeps its round apart from every bound
// (benchmarkrecord.CheckPairedServing). No pass is taken again in place of one that was. A turn never taken opens no
// load.
//
// A loss-limit protocol whose calibration is not yet recorded has no candidate measurement: what it measures is that
// calibration, the control in both arms, in the same order, for the calibration's rounds, under the protocol as frozen
// before it (benchmarkrecord.PairedServingProtocol.Calibrating), whatever projections the tree serves.
func capturePaired(ctx context.Context, machine pairedMachine, open pairedOpening, progress io.Writer) (benchmarkrecord.PairedServingRecord, error) {
	var record benchmarkrecord.PairedServingRecord
	_, err := machine.Measuring(ctx, progress, func() (err error) {
		load, inputs, closeLoad, err := open(ctx)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, closeLoad()) }()
		record, err = captureOpened(ctx, load, machine, inputs, progress)
		return err
	})
	if err != nil {
		return benchmarkrecord.PairedServingRecord{}, err
	}
	for _, summary := range record.Summaries() {
		line, err := json.Marshal(summary)
		if err != nil {
			return benchmarkrecord.PairedServingRecord{}, err
		}
		fmt.Fprintf(progress, "measure-paired: summary %s\n", line)
	}
	return record, nil
}

// captureOpened is capturePaired's capture of the load open opened, inside machine's turn: the protocol's identity,
// the checks before any pass, and every pass.
func captureOpened(ctx context.Context, load pairedLoad, machine pairedMachine, inputs pairedInputs, progress io.Writer) (benchmarkrecord.PairedServingRecord, error) {
	protocol := inputs.Protocol
	measured, rounds := protocol, protocol.Rounds
	calibrating := protocol.Rule.Version == benchmarkrecord.PairedServingRuleLossLimit && protocol.Calibration.Record == (artifact.ID{})
	if calibrating {
		measured, rounds = protocol.Calibrating(), protocol.Calibration.Rounds
	}
	id, err := measured.ID()
	if err != nil {
		return benchmarkrecord.PairedServingRecord{}, err
	}
	control, err := inference.ParseProjectionPath(protocol.Control.Projections)
	if err != nil {
		return benchmarkrecord.PairedServingRecord{}, err
	}
	if control == inputs.Served && !calibrating {
		return benchmarkrecord.PairedServingRecord{}, fmt.Errorf("benchmark: the measured tree serves the control's %s projections: there is no candidate to measure", control)
	}
	matched := len(inputs.Prompts) == len(protocol.Prompts) && pairedTokensDigest(inputs.Forced) == protocol.Forced
	for index := 0; matched && index < len(protocol.Prompts); index++ {
		matched = pairedTokensDigest(inputs.Prompts[index]) == protocol.Prompts[index]
	}
	if !matched {
		return benchmarkrecord.PairedServingRecord{}, errors.New("benchmark: the prompts or forced continuation are not the ones the protocol freezes")
	}
	arms := [2]pairedArm{
		{benchmarkrecord.PairedServingArm{Path: protocol.Control.Name, Commit: protocol.Control.Commit, Projections: control.String()}, control},
		{benchmarkrecord.PairedServingArm{Path: protocol.Candidate.Name, Commit: inputs.Commit, Projections: inputs.Served.String()}, inputs.Served},
	}
	if calibrating {
		arms[1] = arms[0]
	}
	record, err := measurePairedPasses(ctx, load, machine, inputs, arms, rounds, progress)
	if err != nil {
		return benchmarkrecord.PairedServingRecord{}, err
	}
	record.Protocol = id
	return record, nil
}

// measurePairedPasses is capturePaired's measurement, inside its machine's turn: each arm's usable context, then every
// pass of every prompt in the protocol's order, rounds rounds a prompt after its warmups, each naming the work beside
// it as it started and as it ended.
func measurePairedPasses(ctx context.Context, load pairedLoad, machine pairedMachine, inputs pairedInputs, arms [2]pairedArm, rounds int, progress io.Writer) (benchmarkrecord.PairedServingRecord, error) {
	protocol := inputs.Protocol
	for index := range arms {
		if err := load.ServeProjections(ctx, arms[index].path); err != nil {
			return benchmarkrecord.PairedServingRecord{}, err
		}
		usable, err := load.UsableContext(inputs.Budget)
		if err != nil {
			return benchmarkrecord.PairedServingRecord{}, err
		}
		arms[index].record.ContextTokens = int(usable)
	}
	record := benchmarkrecord.PairedServingRecord{
		Version: artifact.InitialDocumentVersion, Model: inputs.Model, Environment: inputs.Environment,
		Load: inputs.Load, Surface: inputs.Surface, Forced: protocol.Forced.Digest, Chunk: load.PromptChunkTokens(),
		Control: arms[0].record, Candidate: arms[1].record,
	}
	sequence := 0
	// first is each arm's first executed arithmetic, against which a pass that executed another is printed.
	var first [2][]string
	for index, want := range protocol.Prompts {
		prompt := benchmarkrecord.PairedServingPrompt{Tokens: want.Tokens, Digest: want.Digest}
		for pass := range protocol.Warmups + rounds {
			var readings [2]benchmarkrecord.PairedServingReading
			order := []int{0, 1}
			if pass%2 == 1 {
				order = []int{1, 0}
			}
			for _, arm := range order {
				sequence++
				var keys []string
				before := machine.WorkBeside()
				readings[arm], keys = measurePairedPass(ctx, load, arms[arm].path, inputs.Prompts[index], inputs.Forced, sequence)
				// A pass with nothing beside it names none, as a record made before passes named any.
				if beside := slices.Concat(before, machine.WorkBeside()); len(beside) > 0 {
					slices.Sort(beside)
					readings[arm].Competing = slices.Compact(beside)
				}
				summary := readings[arm]
				summary.Selected = nil
				line, err := json.Marshal(summary)
				if err != nil {
					return benchmarkrecord.PairedServingRecord{}, err
				}
				fmt.Fprintf(progress, "measure-paired: %s prompt=%d pass=%d %s\n", arms[arm].record.Path, want.Tokens, pass, line)
				if first[arm] == nil {
					first[arm] = keys
				} else if keys != nil && !slices.Equal(keys, first[arm]) {
					fmt.Fprintf(progress, "measure-paired: %s executed other arithmetic than its first pass: %q, not %q\n", arms[arm].record.Path, keys, first[arm])
				}
			}
			turn := benchmarkrecord.PairedServingTurn{Control: readings[0], Candidate: readings[1]}
			if n, different, first := turn.PickDifferences(); first != nil {
				fmt.Fprintf(progress, "measure-paired: prompt=%d pass=%d %d of %d picks differ, first at step %d\n", want.Tokens, pass, different, n, *first)
			}
			if pass < protocol.Warmups {
				prompt.Warmups = append(prompt.Warmups, turn)
			} else {
				prompt.Rounds = append(prompt.Rounds, turn)
			}
		}
		record.Prompts = append(record.Prompts, prompt)
	}
	return record, nil
}

// measurePairedPass is one arm's pass at its place on the load (sequence) and the names of the arithmetic it executed:
// the load put on the arm's path and the pass read, or the failure that stopped it, the arithmetic its path does not
// admit, or its decode's want of graph reuse, with no names.
func measurePairedPass(ctx context.Context, load pairedLoad, path inference.ProjectionPath, prompt, forced []tokenizer.TokenID, sequence int) (benchmarkrecord.PairedServingReading, []string) {
	failed := func(err error) (benchmarkrecord.PairedServingReading, []string) {
		return benchmarkrecord.PairedServingReading{Sequence: sequence, Failure: err.Error()}, nil
	}
	if err := load.ServeProjections(ctx, path); err != nil {
		return failed(err)
	}
	pass, err := load.MeasurePass(ctx, prompt, forced)
	if err != nil {
		return failed(err)
	}
	// Each step of a served greedy decode launches a captured graph, as each forced step does (MeasurePass), and the
	// steps after its captures replay them, unless the path cannot keep one.
	if pass.GraphLaunches < uint64(len(forced)) || len(forced) > 1 && pass.GraphLaunches <= pass.GraphInstantiations {
		return failed(fmt.Errorf("benchmark: the decode of %d steps launched %d captured graphs and instantiated %d, where each step launches one and the steps after its captures replay them", len(forced), pass.GraphLaunches, pass.GraphInstantiations))
	}
	if pass.FirstOutput <= 0 || pass.Decode <= 0 {
		return failed(errors.New("benchmark: the pass read no time"))
	}
	if len(pass.Selected)-1 != len(forced) {
		return failed(fmt.Errorf("benchmark: got %d greedy picks for the prompt and %d forced steps", len(pass.Selected), len(forced)))
	}
	picks := make([]int32, len(pass.Selected))
	for i, pick := range pass.Selected {
		if pick < 0 {
			return failed(fmt.Errorf("benchmark: invalid greedy pick %d at step %d", pick, i))
		}
		picks[i] = int32(pick)
	}
	names := make([]string, len(pass.Executed.Keys))
	for index, key := range pass.Executed.Keys {
		names[index] = key.Name
	}
	return benchmarkrecord.PairedServingReading{
		Sequence:                      sequence,
		Selected:                      picks,
		FirstOutputMilliseconds:       float64(pass.FirstOutput) / float64(time.Millisecond),
		ThroughputTokensPerSecond:     float64(len(forced)) / pass.Decode.Seconds(),
		PeakDeviceBytes:               pass.PeakDeviceBytes,
		Executed:                      pass.Executed.Digest,
		DecodeExecuted:                pass.DecodeExecuted.Digest,
		GraphLaunches:                 pass.GraphLaunches,
		GraphInstantiations:           pass.GraphInstantiations,
		KernelLaunches:                new(pass.KernelLaunches),
		GraphUpdates:                  new(pass.GraphUpdates),
		ComputeStreamSynchronizations: new(pass.ComputeStreamSynchronizations),
	}, names
}

// pairedTokensDigest names token IDs as a protocol does: their count and cmd/benchmark's token digest.
func pairedTokensDigest(ids []tokenizer.TokenID) benchmarkrecord.PairedServingTokens {
	digest := newTokenDigest()
	for _, id := range ids {
		digest.add(id)
	}
	return benchmarkrecord.PairedServingTokens{Tokens: len(ids), Digest: digest.sum()}
}

// pairedFixtureTokens are a protocol's prompts and forced continuation from a model's fixtures in root: each prompt the
// prompt IDs of the case named in fixtures/prompt_ids/<fixture>.json repeated end to end to the prompt's length, and
// the forced continuation the first of the case's generated tokens in fixtures/answer_log_probabilities/<fixture>.json,
// as many as the protocol forces.
func pairedFixtureTokens(root string, protocol benchmarkrecord.PairedServingProtocol, fixture, name string) ([][]tokenizer.TokenID, []tokenizer.TokenID, error) {
	type promptCase struct {
		Name string              `json:"name"`
		IDs  []tokenizer.TokenID `json:"ids"`
	}
	type answerCase struct {
		Name      string              `json:"name"`
		Generated []tokenizer.TokenID `json:"generated"`
	}
	var prompts struct {
		Cases []promptCase `json:"cases"`
	}
	var answers struct {
		Cases []answerCase `json:"cases"`
	}
	for _, read := range []struct {
		path        string
		destination any
	}{
		{filepath.Join(root, "fixtures", "prompt_ids", fixture+".json"), &prompts},
		{filepath.Join(root, "fixtures", "answer_log_probabilities", fixture+".json"), &answers},
	} {
		data, err := os.ReadFile(read.path)
		if err != nil {
			return nil, nil, err
		}
		if err := json.Unmarshal(data, read.destination); err != nil {
			return nil, nil, fmt.Errorf("benchmark: %s: %w", read.path, err)
		}
	}
	at := slices.IndexFunc(prompts.Cases, func(item promptCase) bool { return item.Name == name })
	answer := slices.IndexFunc(answers.Cases, func(item answerCase) bool { return item.Name == name })
	if at < 0 || answer < 0 || len(prompts.Cases[at].IDs) == 0 || len(answers.Cases[answer].Generated) < protocol.Forced.Tokens {
		return nil, nil, fmt.Errorf("benchmark: fixture %s holds no prompt with %d generated tokens for case %q", fixture, protocol.Forced.Tokens, name)
	}
	base := prompts.Cases[at].IDs
	ids := make([][]tokenizer.TokenID, len(protocol.Prompts))
	for index, want := range protocol.Prompts {
		ids[index] = make([]tokenizer.TokenID, want.Tokens)
		for position := range ids[index] {
			ids[index][position] = base[position%len(base)]
		}
	}
	return ids, slices.Clone(answers.Cases[answer].Generated[:protocol.Forced.Tokens]), nil
}

// runMeasurePaired loads the model on the card and measures the frozen protocol at protocolPath on it, its decided
// numbers the owner's recorded answers before any pass (readDecidedProtocol), both arms on the one load
// (capturePaired), its prompts and forced continuation from the fixture's case, and writes the record to out for
// benchmark -record-paired; each pass is printed to progress.
func runMeasurePaired(ctx context.Context, options options, out, progress io.Writer) error {
	protocol, err := readDecidedProtocol(ctx, options.MeasurePaired)
	if err != nil {
		return err
	}
	prompts, forced, err := pairedFixtureTokens(".", protocol, options.Fixture, options.Case)
	if err != nil {
		return err
	}
	surface, err := inferencesurface.Digest(ctx, ".")
	if err != nil {
		return fmt.Errorf("benchmark: inference surface of the measured tree: %w", err)
	}
	commit, err := runrecord.ExecutableCodeCommit(".")
	if err != nil {
		// A tree with uncommitted changes measures them against the HEAD it sits on; its inference surface binds them.
		if commit, err = runrecord.HeadCommit("."); err != nil {
			return fmt.Errorf("benchmark source identity: %w", err)
		}
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	record, err := capturePaired(ctx, hostMachine{}, func(ctx context.Context) (pairedLoad, pairedInputs, func() error, error) {
		runner, err := modelcli.OpenRunner(ctx, roots.Store, roots.ResolveModelPath(options.Model), modelcli.BuildOpenOptions(options.Device, nil, 1))
		if err != nil {
			return nil, pairedInputs{}, nil, err
		}
		inputs, err := pairedRunnerInputs(ctx, runner, options.Model, pairedInputs{Protocol: protocol, Prompts: prompts, Forced: forced, Surface: surface, Commit: commit})
		if err != nil {
			return nil, pairedInputs{}, nil, errors.Join(err, runner.Close())
		}
		return runner, inputs, runner.Close, nil
	}, progress)
	if err != nil {
		return err
	}
	return clioptions.WritePrettyJSON(out, record)
}

// pairedRunnerInputs is inputs with what the runner that loaded model binds of the load: the checkpoint, which must be
// the protocol's, the projections it serves, the card and the environment it runs in, its recipe and residency, and the
// card's free bytes with the model loaded.
func pairedRunnerInputs(ctx context.Context, runner *inference.Runner, model string, inputs pairedInputs) (pairedInputs, error) {
	if runner.ModelID() != inputs.Protocol.Model {
		return pairedInputs{}, fmt.Errorf("benchmark: %s loaded %s, not the protocol's checkpoint %s", model, runner.ModelID(), inputs.Protocol.Model)
	}
	served, err := runner.Projections()
	if err != nil {
		return pairedInputs{}, err
	}
	device, err := runner.DeviceUUID(ctx)
	if err != nil {
		return pairedInputs{}, err
	}
	// The runner has loaded the model on the card, so the environment names the driver, CUDA and cuBLASLt it runs on.
	environment, err := runrecord.CurrentEnvironment(device, "cuda")
	if err != nil {
		return pairedInputs{}, err
	}
	description, err := runner.RecipeRuntimeDescription(recipe.TaskInference)
	if err != nil {
		return pairedInputs{}, err
	}
	memory, err := runner.DeviceMemory(ctx)
	if err != nil {
		return pairedInputs{}, err
	}
	inputs.Model, inputs.Environment, inputs.Served, inputs.Budget = runner.ModelID(), environment, served, memory.FreeBytes
	inputs.Load = benchmarkrecord.PairedServingLoad{Device: device, Recipe: description.Identity.Recipe, Residency: string(runner.RealizedResidency())}
	return inputs, nil
}
