// validate runs the end-to-end validation of the whole system for one commit:
// it accounts for every registered model, derives the appropriate validation
// for each declared function, and re-acquires every activated applicable cell,
// a benchmark asking its model only what its code has not answered, then runs the improvement
// cycle's lanes, the real-model suites no landing runs. The default dry run
// computes and prints the plan without loading a model or a
// device; -run executes the selected cells and lanes. -claims holds the
// claims compatibility.json and the training specifications make to the files
// they name, checks the matrices published from them and says where each
// claim's test last passed; -claims -write writes the matrices again. It also
// renders the model and media reports from the store on demand, exports the
// media samples, publishes, checks and accepts the capability census, and
// commits model-verification records. It also runs the smoke oracles against
// the active inference models, the reference parity comparisons, the hermetic
// short test lane and the test receipts reviewed media deltas bind.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/compatibility"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/envsetting"
	"overgo/internal/evaluation"
	"overgo/internal/gitauthority"
	"overgo/internal/gosource"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/testevidence"
	"overgo/internal/trainingworkflow"
)

// catalogLimit bounds the registered-model listing; a truncated denominator is
// refused rather than read as complete.
const catalogLimit = 4096

func main() { clioptions.MainNamed("validate", run) }

// run ends the work in progress, rather than the process, on an interrupt,
// so a child test run or a model being served is stopped by its owner.
func run() error {
	ctx, stop := processcontrol.SignalContext(context.Background())
	defer stop()
	if err := refuseHandPublication(publishing(os.Args[1:])); err != nil {
		return err
	}
	// A lane, a cell and a receipt check a checkout and record nothing in it, whatever the session that started them set.
	if err := clioptions.ChecksRecordNothing(); err != nil {
		return err
	}
	ctx = context.WithValue(ctx, runRecordsKey{}, runRecords{record: os.Getenv(clioptions.MeasurementRunEnvironment), credit: os.Getenv(clioptions.CycleCreditEnvironment)})
	return runArgs(ctx, os.Args[1:], dataroot.Resolve, os.Stdout)
}

// runRecords are the files of the measurement run a run of validate is a phase of, which the run reads and writes: its
// record (clioptions.MeasurementRunEnvironment) and the cycle's credit (clioptions.CycleCreditEnvironment), none where
// no run names them. The process's environment names them, read once as the command starts (run), and every reader
// takes them from the run's context (recordsOf), so in-process tests each name their own and run at once.
type runRecords struct {
	record, credit string
}

// runRecordsKey keys a run's records in its context (recordsOf). The key is the package's own.
type runRecordsKey struct{}

// recordsOf are the records of the run under ctx (runRecords): none where its context names none.
func recordsOf(ctx context.Context) runRecords {
	records, _ := ctx.Value(runRecordsKey{}).(runRecords)
	return records
}

// scopedCredit is ctx with a run of chosen cells by hand (validate -run -model, -validation) reading and keeping the
// credit the trunk's cycles keep for the store (processlock.CycleCredit), where no cycle named the run its own. Such a
// run had kept none, so it measured a cell again whatever its last measurement found, and the cycle after it measured
// the cell once more. Under the credit, a cell measured under the inputs it has now loads nothing, a cell measured is
// the next cycle's too, and a failure is the first the cycle runs. The run names no record of a measurement run, so it
// keeps no coverage, choice or progress of a cycle's. It keeps no credit, as before, while a measurement run lives,
// whose cells phase writes that file, or where the file is another store's, which an ending kept there would replace
// whole.
func scopedCredit(ctx context.Context, output io.Writer, trunk processlock.Trunk, storeRoot string) (context.Context, error) {
	records := recordsOf(ctx)
	if records.credit != "" || trunk.Checkout() == "" {
		return ctx, nil
	}
	path, err := processlock.CycleCredit.Place(trunk)
	if err != nil {
		return ctx, err
	}
	var kept struct {
		Store string `json:"store"`
	}
	if held, err := jsonfile.DecodeKept(path, &kept); err != nil {
		return ctx, err
	} else if held && kept.Store != storeRoot {
		fmt.Fprintf(output, "validate -run: the credit the trunk keeps is of the store %s, so this run of %s reads and keeps none\n", kept.Store, storeRoot)
		return ctx, nil
	}
	run, live, err := plan.ReadMeasurementRun(trunk)
	if err != nil {
		return ctx, err
	}
	if live && run.HoldsTheCard() {
		fmt.Fprintf(output, "validate -run: the measurement run at %.12s is running and keeps the trunk's credit, so this run reads and keeps none\n", run.Commit)
		return ctx, nil
	}
	records.credit = path
	return context.WithValue(ctx, runRecordsKey{}, records), nil
}

// errHandPublication refuses a scorecard published outside the loop, which would file none of its gaps as rows.
var errHandPublication = errors.New("validate: a scorecard is published by the loop, which files its gaps as rows: " +
	"go run ./cmd/loop -publish-scorecard publishes what is measured, -improve measures first (SQA-648: a record " +
	"published here by hand at 948e194a4 left five Wan reference gaps unfiled)")

// refuseHandPublication refuses a publication this command was not started by the loop for
// (plan.PublishedByTheLoopEnvironment).
func refuseHandPublication(publish bool) error {
	if publish && envsetting.Neutral(plan.PublishedByTheLoopEnvironment, "marks a run the loop started, which files the gaps of what it publishes") == "" {
		return errHandPublication
	}
	return nil
}

// publishing says args ask for a scorecard's publication (-publish, -publish=true).
func publishing(args []string) bool {
	for _, argument := range args {
		name, value, valued := strings.Cut(strings.TrimLeft(argument, "-"), "=")
		if strings.HasPrefix(argument, "-") && name == "publish" && (!valued || value == "true" || value == "1") {
			return true
		}
	}
	return false
}

// The allowances a substitution, a target set to a reading by hand, may carry. The owner's decision
// substitution-allowance (86be5a6fb) kept the six 32725959b pins bare until a control-against-control calibration
// qualifies each, and rejected the allowance three attempts measure, so a freeze and a plan take one of these alone.
const (
	// substitutionBare gives a substitution no allowance: the bare reading.
	substitutionBare = "bare"
	// substitutionCalibrated gives it the smaller of the noise its calibration measured and its practical cap, once
	// (scorecard.JudgeRestorationCalibration), where an adequate calibration stands; one that does not stands calibrated
	// first.
	substitutionCalibrated = "calibrated"
	// substitutionRejected is the mode the owner's decision substitution-allowance rejected: an allowance three
	// attempts measured.
	substitutionRejected = "measured"
)

// runArgs runs the validate CLI with an explicit data-root resolver so main
// resolves OVERGO_DATA_ROOT while in-process tests pass private roots directly
// without mutating process-global environment variables.
func runArgs(ctx context.Context, args []string, resolveRoots func() (dataroot.Roots, error), output io.Writer) error {
	flags := flag.NewFlagSet("validate", flag.ContinueOnError)
	root := flags.String("root", ".", "repository root: the grounding files are read from it, and the commands run in it")
	trained := flags.Bool("trained", false, "measure activated trained models once and list checkpoints awaiting explicit onboarding")
	execute := flags.Bool("run", false, "execute the selected validations the scorecard waits on and the cycle lanes (default: dry run prints the plan only)")
	background := flags.Bool("background", false, "with -run: execute the background validations instead, the suites the scorecard does not compare, which the scorecard never waits on")
	cellsOnly := flags.Bool("cells", false, "with -run: execute only the cells the scorecard waits on, leaving the cycle lanes to -run -lanes, so a cycle runs its checks before its cells")
	preflight := flags.Bool("preflight", false, "with -run: run each cell the scorecard waits on only to where its measurement begins (clioptions.PreflightEnvironment), so what would refuse a cell is known before any is measured; measures nothing and runs no lane")
	lanesOnly := flags.Bool("lanes", false, "with -run: execute only the cycle lanes, which go test's cache replays for the packages no change reached")
	baselineKeys := flags.String("baseline-keys", "", "measure only the requests behind these comma-separated historical comparison keys")
	capture := flags.Bool("capture-reach", false, "with -run -cells -model: also profile missing execution paths in separate untimed runs")
	reached := flags.Bool("reached", false, "with -run -cells or a dry run: measure only the cells whose measured path reads a file changed since the commit the newest scorecard record measured; with no record, every cell. With -run -lanes: run only what the changes since each lane's last pass reach, a lane run package by package cut to the packages they enter and a lane they reach nowhere left out, as a run on a row's close runs them (lanes-reach); a lane with no pass kept runs whole")
	inventory := flags.String("inventory", "", "comma-separated model roots: report each directory beneath them as activated, registered, unregistered or not a model, with the commands that would advance it; loads no model")
	onboardPath := flags.String("onboard", "", "a model directory or GGUF: convert a Hugging Face directory, register, record and replay an exact suite, activate, and run the long-form guard, in one command")
	draftOf := flags.String("draft", "", "a model GGUF the library has activated: register the draft layer GGUF beside it, replay the library's validation prompts speculatively through it, and activate it when the trunk keeps its share of the drafts; records nothing of the model's own")
	cycleDue := flags.Bool("cycle-due", false, "print as JSON whether a measurement cycle is due against the newest published scorecard: each cell it no longer covers, and why, by the rule -check-cycle holds a publication to and a cells phase chooses by, and each lane test a re-test would run now, which starts no cycle; loop -improve reads it")
	checkCycle := flags.Bool("check-cycle", false, "fail unless the newest scorecard is the publication of the newest measurement run, whole, on this Linux machine, and still covers what a cycle measures; given the closing baseline's file name the plan names (closing_baseline) as its argument, fail too unless that baseline is published as the plan names it and every cell holds against it, the rolling reference and each decline's restoration target. Reads records alone: runs and writes nothing")
	scorecardView := flags.Bool("scorecard", false, "print the user scorecard: for every activated model and task, time to first output, throughput, held-out quality, failures, load time, peak device memory and setup steps, each read from the store or listed as a gap with its reason, and the share of served models supported by declaration alone; without -publish or -gap, fails while no published scorecard covers what a cycle measures at -root")
	readme := flags.Bool("readme", false, "write the README's written parts, each between its two marker lines: the served-model table and the speed table from the newest scorecard record beside the store, and the training line from the training specifications and that record; reads them alone and runs nothing")
	readmeCheck := flags.Bool("check", false, "with -readme: write nothing, and fail when any written part of the README is not what the record and the specifications give")
	publish := flags.Bool("publish", false, "with -scorecard: write it as the newest record in the scorecards directory beside the store and list what moved since the previous record")
	gap := flags.String("gap", "", "with -scorecard: fail while the gap this key names is open on the scorecard the store holds, compared with the measurements published before it; the verifier of the row the loop proposed for it")
	target := flags.Float64("target", math.NaN(), "with -gap, for the key of a decline: the value its cell is to be restored to, which the row carries from the cycle that found the decline")
	filed := flags.String("filed", "", "with -target: the published record whose decline the target was filed from, its name and the SHA-256 of its bytes joined by @, as the row the loop filed names it; only that filing sets the target")
	passedSince := flags.String("passed-since", "", "answer from the passes the lanes and the landings keep whether each test named after the flags, <package>.<Test>, last passed at this commit or one descending from it: a step whose evidence is the slow tests' asks this, never their log (passes-query)")
	lanesPassed := flags.String("lanes-passed-at", "", "answer from the lanes' records the trunk keeps whether one whole slow run passed at this commit: every cycle lane's last pass, and every package's of a lane run package by package, is of it; a run cut to what changed passes no package it cut (slow-whole)")
	testReads := flags.String("reads", "", "run the tests of this package (./dir) once, with no kept pass, and say what their test binary read and how often the trunk's last commits moved each input outside the package, which reruns it under go test's cache (observed-inputs/measure)")
	claims := flags.Bool("claims", false, "check compatibility.json's claims and the training specifications against the files they name and the matrices published from them, and say where each claim's test last passed, as the trunk's record keeps it, and which file the claim names moved since")
	writeMatrices := flags.Bool("write", false, "with -claims: write the matrices again from the claims, running no test")
	models := flags.Bool("models", false, "print the nested model compatibility report: the docs/verification typed specifications joined against the store")
	media := flags.String("media", "", "print the media capability report rendered from store activations and the verification specifications: markdown, or json for its typed projection; its links resolve from docs/")
	exportSamples := flags.Bool("export-samples", false, "export healthy media activations' generation outputs as decodable files under assets")
	mediaScope := flags.String("media-scope", "all", "with -export-samples: the samples exported: all for every run's output, image-video for the frozen requests, measured for the attempt each scorecard cell is measured on; the media report always renders every media task")
	publishCensus := flags.Bool("publish-census", false, "publish the complete registered capability denominator from clean code")
	checkCensus := flags.String("check-census", "", "check one exact immutable capability census against the live registered denominator")
	var censusBindings []string
	flags.Func("check-census-binding", "check a binding's exact accepted census checkpoint and disposition without changing it or checking a new denominator; repeat for multiple binding files", func(path string) error {
		censusBindings = append(censusBindings, path)
		return nil
	})
	acceptPath := flags.String("accept-census", "", "a census binding file, cmd/validate/testdata/accepted_census.json or media_census.json: print what the registered models add to, remove from or change in the census it accepts; with -reason, from clean code, publish the live census with a finding closed for that reason and bind the file to them")
	reason := flags.String("reason", "", "with -accept-census: why the changed census is accepted; without it nothing is written")
	recordVerification := flags.String("record-verification", "", "commit a typed model-verification record from a JSON spec (model, name, evidenced capability claims) into the store")
	smoke := flags.Bool("smoke", false, "serve every active inference model, or the one -model names, against its declared oracle in docs/verification/smoke-oracles.json and record a bound run into the store")
	budget := flags.Duration("budget", 0, "with -smoke: a limit you set on discovery and execution together; none by default")
	smokeModel := flags.String("model", "", "with -smoke: the exact model identity to serve; omitted models receive no evidence credit. Otherwise: plan, and with -run measure, that model's cells alone, and no lane, the model named by its scorecard row, its file or its identity, so a decline's row is judged without a run of every model")
	cellValidation := flags.String("validation", "", "comma-separated validation kinds to select (with -model, only that model's cells of that kind; without -model, all chosen models' cells of those kinds, e.g. serving,video-proof,video-user-size)")
	diagnostic := flags.Bool("diagnostic", false, "with -smoke: inspect behavior without recording a run")
	parityRun := flags.Bool("parity", false, "run the named reference comparison with the flags after it: moss-transformer, sensenova or vqa")
	testLane := flags.Bool("tests", false, "run the hermetic test lane over the packages after the flags (default ./...), in -root, and over ./... the whole-tree tests too: a failed, unfinished or unclassified skipped test refuses it")
	siblings := flags.String("set-aside-siblings", "", "comma-separated serving attempts a run set aside as measured beside other work: set aside with each, under the work its record names, the longer-prompt and warm observations its measurement published after it on the model it loaded, which a run before SQA-739 left live; refuses an attempt no such record names or whose observations are not found, and a repeat records nothing new")
	campaignReplay := flags.String("replay-campaign", "", "replay what a campaign's close (-check-cycle with the plan's closing baseline) finds in the published record this names, by its file name or its commit, as the history stood when it was published: against the frozen baseline, the plan's closing baseline or the record named after the flags, compared with itself when this names it; the rolling reference; and every restoration target the plan has held since its pinned revision, or the revision named after the baseline, rows that left the plan included. Lists each problem under what found it, its verdict and its kind, by its exact cell, then each restoration target once by its key: the key's life in the plan, the readings that set its target, the attempts they were read from and the load start each attempt's own record states. Reads records and the plan's history alone: runs, locks and writes nothing, and grants no cycle credit")
	replay := flags.Bool("replay-reach", false, "replay the cells' kept reaches against the trunk's history: for each cell whose last two measurements read what they executed and each trunk commit between them, whether its whole build and what it executed would each have chosen it, the cells and time saved against the covered runs compared, a commit no covered run observed counted by neither, and any cell left standing whose later reach executed changed code, which fails it; reads records alone and runs nothing")
	receipt := flags.Bool("receipt", false, "run go test -json, one package at a time, with the go test arguments after the flags, and keep the passing stream in the store as a receipt")
	restorationCheck := flags.String("check-restoration-controls", "", "account for every restoration target the plan has held since its pinned revision whose cell is in this scorecard column (load-time, first-output): what its history says, kept visible, and what its matched control says beside it for the checkout's commit; fails unless each is held by its history, restored by a control approved for its exact pin before its candidate was measured, or blocked for a recorded reason. Takes an optional pinned plan revision after the flags. Reads the store read-only and the plan's history: writes nothing, and grants no restoration and no cycle credit")
	restoration := flags.String("restoration-controls", "", "matched controls for the restoration targets the plan has held since its pinned revision, built from the commits whose attempts set them: plan prints, smallest first, the record each reuses for the checkout's commit, exact evidence of the protocol frozen for its keys, or the commands that measure it, and writes nothing; freeze freezes and publishes each -keys key's protocol (cell, inputs, machine, control commit, request, start, trials, order, margins, protected costs and stop rule); run builds each arm in a worktree of its own under the data root's scratch and runs every trial of each -keys key's frozen protocol, publishing what it measured and setting its attempts aside from the live scorecard")
	restorationKeys := flags.String("keys", "", "with -restoration-controls: the comma-separated restoration keys it acts on; a plan or freeze without it acts on every target")
	substitution := flags.String("substitution-allowance", "", "with -restoration-controls freeze or plan: the margin a target set to a reading by hand carries: "+substitutionBare+" for none, "+substitutionCalibrated+" for the smaller of its control-against-control calibration's noise and its practical cap, freezing that calibration first where none adequate stands; a freeze of such a key without it is refused, and a calibrated plan fails until every one has an adequate calibration record")
	candidate := flags.String("candidate", "", "with -restoration-controls plan: the commit whose controls the plan reuses or measures; the checkout's where none")
	command := clioptions.Command{
		Name:     "validate",
		Purpose:  "select the minimal sufficient end-to-end validation for a commit and, with -run, execute it",
		Audience: "the master-lead session and its unattended driver validating the whole system per commit",
		Constraints: []string{
			"the default dry run itself loads no model and opens no device: it reads the registered models and the newest benchmark evaluations and prints the plan as JSON",
			"every activated cell the model's declaration does not exclude runs every cycle, whatever it recorded before, but a training proof of a kind of objective declared as the operator's to run, which -run names with its reason and does not run; a benchmark runs under the protocol of its newest record, and evaluate puts to the model only the cases the store holds no answer to by the code that answers now",
			"the scorecard waits on every guard, serving cell, proof and cycle lane, and on a benchmark that re-measures the held-out contract the scorecard beside the store compares; any other benchmark is background, and -run -background runs those",
			"every registered model is accounted for; each available model is dispatched by its declared functions",
			"-inventory starts from the directories on disk, so a model nothing has registered is reported; it ties a converted model to its directory by the content of the config files the conversion recorded, never by a name",
			"-scorecard reads the store and the serving source: it loads no model and opens no device",
			"-readme reads the newest scorecard record and the training specifications and writes only the README's parts between their marker lines; with -check it writes nothing",
			"-onboard runs on a clean tree: the activation binds the commit it validated under",
			"-trained and full or cells runs without -model or -validation measure activated trained models. Use -onboard separately to activate a checkpoint. Once measured, a trained model runs again only when -model names it",
			"-claims reads the checkout and the trunk's record of test passes, and runs no test; a claim refuses nothing, its standing being where its test last passed; with -write it writes the matrices alone",
			"-models, -media, -check-census and -check-census-binding read the store; -export-samples writes only under assets; -publish-census and -record-verification write the store; -accept-census reads it, and with -reason writes it and the binding file",
			"-smoke loads each selected model on the device and, without -diagnostic, records its run at the checked-out commit into the store",
			"-parity, -tests and -receipt take their arguments after the flags; -receipt alone writes the store",
			"-set-aside-siblings writes the store: a record of a contended reading for each observation it sets aside",
			"-check-cycle, -cycle-due and -replay-campaign open the store read-only and write nothing",
			"-check-restoration-controls opens the store read-only and writes nothing",
			"-restoration-controls plan opens the store read-only and writes nothing; freeze writes the store a protocol for each key; run writes the store, the data root's scratch and the worktrees git registers there, which it removes",
			"help opens no store and reads nothing",
		},
	}
	if handled, err := command.ParseForHelp(flags, args, output); err != nil || handled {
		return err
	}
	if *baselineKeys != "" && (*trained || *reached || *smokeModel != "" || *cellValidation != "" || *capture ||
		*execute && !(*preflight || *cellsOnly) || *scorecardView && !*publish) {
		return errors.New("-baseline-keys selects historical requests for a dry run, preflight, cells or their publication")
	}
	if *campaignReplay != "" {
		roots, err := resolveRoots()
		if err != nil {
			return err
		}
		return replayCampaign(ctx, output, *root, roots.Store, *campaignReplay, flags.Args())
	}
	if *restorationCheck != "" {
		roots, err := resolveRoots()
		if err != nil {
			return err
		}
		return checkRestorationControls(ctx, output, *root, roots.Store, *restorationCheck, flags.Args())
	}
	if *restoration != "" {
		if flags.NArg() > 1 {
			return fmt.Errorf("-restoration-controls takes at most a pinned plan revision after the flags, not %q", flags.Args())
		}
		roots, err := resolveRoots()
		if err != nil {
			return err
		}
		var keys []string
		if *restorationKeys != "" {
			keys = strings.Split(*restorationKeys, ",")
		}
		pinned := restorationPlan
		if flags.NArg() == 1 {
			pinned = flags.Arg(0)
		}
		return restorationControls(ctx, output, *root, roots, restorationOptions{verb: *restoration, substitution: *substitution, candidate: *candidate, keys: keys, pinned: pinned})
	}
	if *cycleDue {
		roots, err := resolveRoots()
		if err != nil {
			return err
		}
		return answerCycleDue(ctx, output, *root, roots.Store)
	}
	if *checkCycle {
		var closing *plan.ClosingBaseline
		if flags.NArg() > 0 {
			baseline, err := plan.ReadClosingBaseline(filepath.Join(*root, plan.Path))
			if err != nil {
				return fmt.Errorf("-check-cycle %s: %w", flags.Arg(0), err)
			}
			if flags.NArg() > 1 || flags.Arg(0) != baseline.Name {
				return fmt.Errorf("-check-cycle takes no argument but the plan's closing baseline, %s", baseline.Name)
			}
			closing = &baseline
		}
		roots, err := resolveRoots()
		if err != nil {
			return err
		}
		return checkPublication(ctx, output, *root, roots.Store, closing)
	}
	switch {
	case *parityRun:
		return runParity(flags.Args(), output)
	case *testLane:
		return runTests(*root, flags.Args(), output, func(args []string) (testevidence.GoTestReport, error) { return runGoTest(ctx, *root, args) })
	case *passedSince != "":
		return answerPassedSince(ctx, output, *root, *passedSince, flags.Args())
	case *testReads != "":
		return answerReads(ctx, output, *root, *testReads)
	case *lanesPassed != "":
		return answerLanesPassedAt(ctx, output, *root, *lanesPassed)
	case *receipt:
		return runReceipt(ctx, output, flags.Args())
	case *replay:
		return replayReach(ctx, output, *root)
	}
	if flags.NArg() != 0 {
		return fmt.Errorf("validate: unexpected arguments %v", flags.Args())
	}
	if *smoke {
		roots, err := resolveRoots()
		if err != nil {
			return err
		}
		return runSmoke(ctx, output, roots.Store, *budget, *smokeModel, *diagnostic)
	}
	if *budget != 0 || *diagnostic {
		return errors.New("-budget and -diagnostic go with -smoke")
	}
	if *onboardPath != "" {
		steps, err := newOnboarding(*root, output)
		if err != nil {
			return err
		}
		// The steps build each tool they start once, as a run's cells do (runToolsKey).
		var tools gosource.Binaries
		return errors.Join(steps.onboard(context.WithValue(ctx, runToolsKey{}, &tools), output, *onboardPath), tools.Remove())
	}
	if *draftOf != "" {
		return validateDraft(ctx, output, *draftOf)
	}
	if *readme || *readmeCheck {
		if !*readme {
			return errors.New("-check goes with -readme")
		}
		roots, err := resolveRoots()
		if err != nil {
			return err
		}
		store, err := overgodb.OpenReadOnly(roots.Store)
		if err != nil {
			return err
		}
		return errors.Join(writeReadme(ctx, store, *root, roots.Store, *readmeCheck, output), store.Close())
	}
	if *scorecardView {
		roots, err := resolveRoots()
		if err != nil {
			return err
		}
		storeRoot := roots.Store
		store, err := overgodb.OpenReadOnly(storeRoot)
		if err != nil {
			return err
		}
		defer store.Close()
		if *gap != "" {
			var restoreTo *scorecard.Target
			if !math.IsNaN(*target) {
				parsed, err := scorecard.ParseTarget(*target, *filed)
				if err != nil {
					return err
				}
				restoreTo = &parsed
			} else if *filed != "" {
				return errors.New("-filed names the filing of a -target, and none is given")
			}
			return openGap(ctx, store, *root, storeRoot, *gap, restoreTo, output)
		}
		return writeScorecard(ctx, store, *root, storeRoot, *publish, *baselineKeys != "", output)
	}
	if *siblings != "" {
		roots, err := resolveRoots()
		if err != nil {
			return err
		}
		return setAsideSiblings(ctx, output, roots.Store, *siblings)
	}
	if *claims {
		if err := compatibility.Matrices(output, *root, *writeMatrices); err != nil || *writeMatrices {
			return err
		}
		return compatibility.Standings(ctx, output, *root)
	}
	if *media != "" && *media != "markdown" && *media != "json" || *mediaScope != "all" && !*exportSamples {
		return errors.New("-media renders markdown or json, and -media-scope narrows -export-samples alone; the media report always renders every media task")
	}
	if *models || *media != "" || *exportSamples || *publishCensus || *checkCensus != "" || len(censusBindings) != 0 || *acceptPath != "" || *recordVerification != "" {
		roots, err := resolveRoots()
		if err != nil {
			return err
		}
		storeRoot := roots.Store
		switch {
		case len(censusBindings) != 0:
			store, err := overgodb.OpenReadOnly(storeRoot)
			if err != nil {
				return err
			}
			defer store.Close()
			var failures []error
			for _, path := range censusBindings {
				if err := checkCensusBinding(ctx, store, path); err != nil {
					failures = append(failures, fmt.Errorf("census binding %s requires explicit reacceptance before replacement: %w", path, err))
				}
			}
			return errors.Join(failures...)
		case *publishCensus || *checkCensus != "":
			return runCapabilityCensus(storeRoot, *publishCensus, *checkCensus, output)
		case *acceptPath != "":
			// Only an acceptance publishes a census, which names the commit that
			// built it, so only it needs clean code; a reading of what differs
			// publishes nothing and runs from any checkout.
			resolve := runrecord.HeadCommit
			if *reason != "" {
				resolve = runrecord.ExecutableCodeCommit
			}
			commit, err := resolve(".")
			if err != nil {
				return err
			}
			return acceptCensus(storeRoot, commit, *acceptPath, *reason, output)
		case *recordVerification != "":
			return runRecordVerification(*recordVerification, storeRoot, output)
		case *exportSamples:
			scope, err := resolveMediaReportScope(*mediaScope)
			if err != nil {
				return err
			}
			return exportMediaSamples(*root, storeRoot, scope)
		case *media != "":
			report, err := generateMediaReport(*root, storeRoot)
			if err != nil {
				return err
			}
			rendered := report.Markdown
			if *media == "json" {
				rendered = report.JSON
			}
			_, err = output.Write(rendered)
			return err
		}
		store, err := overgodb.OpenReadOnly(storeRoot)
		if err != nil {
			return err
		}
		report, err := generateModelsReport(*root, store)
		if err == nil {
			_, err = output.Write(report)
		}
		return errors.Join(err, store.Close())
	}

	// One store, resolved once and absolute: the store this command reads is
	// the one every producer it launches at the repository root writes.
	roots, err := resolveRoots()
	if err != nil {
		return err
	}
	storeRoot, err := filepath.Abs(roots.Store)
	if err != nil {
		return err
	}
	var scope runScope
	if *execute {
		if scope, err = runScopeOf(*background, *cellsOnly, *lanesOnly, *preflight); err != nil {
			return err
		}
	}
	if *capture && (!*execute || scope != scopeCells || *smokeModel == "") {
		return errors.New("-capture-reach requires -run -cells -model")
	}
	// Benchmark activated trained models before the run opens its snapshot.
	// A targeted run can only measure cells already registered in that snapshot.
	measureAll := *execute && (scope == scopeCycle || scope == scopeCells)
	if *baselineKeys == "" && (*trained || measureAll) && *inventory == "" && *smokeModel == "" && *cellValidation == "" {
		if err := benchmarkTrained(ctx, output, *root, storeRoot); err != nil {
			return err
		}
	}
	if *execute {
		// A run's lanes and cells build in a checkout of their own, trimmed to share the cache (gate-trimpath/do).
		if err := landing.TrimBuilds(); err != nil {
			return err
		}
	}
	if scope != scopeLanes {
		store, err := overgodb.OpenReadOnly(storeRoot)
		if err != nil {
			return err
		}
		defer store.Close()
		registered, err := registeredCells(ctx, store)
		if err != nil {
			return err
		}
		// Beside the models' cells, the machine's own: the upscale reading where it holds the effects runtime.
		registered = append(registered, upscaleReadingCells(store.DataRoots())...)
		// A run is judged against the newest record of another commit, never its own (reachedFrom): its contracts, its
		// promotion, the cells it reaches and the first readings it keeps. A retry after a partial publication had chosen
		// against that record, and a failed first reading whose model and task another cell's reading there answered was
		// dropped while the cells phase passed (SQA-524).
		compared, err := reachedFrom(ctx, *root, storeRoot)
		if err != nil {
			return err
		}
		registered = compareContracts(registered, compared)
		chosen, listed, err := chosenThenBound(ctx, *root, store, registered, *inventory == "" && *smokeModel == "" && !*trained)
		if err != nil {
			return err
		}
		if *inventory != "" {
			directories, err := modelDirectories(strings.Split(*inventory, ","))
			if err != nil {
				return err
			}
			converted, err := convertedSources(ctx, store)
			if err != nil {
				return err
			}
			return clioptions.WritePrettyJSON(output, buildInventory(directories, registered, converted, storeRoot))
		}

		plan := SelectValidation(Inputs{Registered: registered, Scorecard: compared})
		trunk, err := processlock.RepositoryTrunkOf(ctx, *root)
		if err != nil {
			return err
		}
		if plan.Suites, err = cycleSuites(ctx, *root); err != nil {
			return err
		}
		if *baselineKeys != "" {
			history, err := scorecard.OpenHistory(ctx, storeRoot)
			if err != nil {
				return err
			}
			if plan, err = selectBaseline(plan, history.Records(), strings.Split(*baselineKeys, ","), storeRoot); err != nil {
				return err
			}
		} else if listed {
			plan = plan.Chosen(chosen, compared)
		}
		if *reached {
			plan, err = reachedPlan(ctx, plan, *root, storeRoot, compared, registered)
			if err != nil {
				return err
			}
		}
		if *smokeModel != "" {
			named, err := modelNamed(ctx, store, *smokeModel, *cellValidation)
			if err != nil {
				return err
			}
			if plan, err = plan.OnlyModel(strings.TrimSpace(*smokeModel+" "+*cellValidation), named); err != nil {
				return err
			}
		} else if *cellValidation != "" {
			if plan, err = plan.OnlyValidations(strings.Split(*cellValidation, ",")); err != nil {
				return err
			}
		}
		if *execute && *baselineKeys == "" {
			if err := markTimingTargets(*root, compared, plan.Run); err != nil {
				return err
			}
		}
		if *trained {
			return executeRun(ctx, output, *root, storeRoot, store, plan.OnlyTrained(), scopeCells)
		}
		if *execute {
			if (*smokeModel != "" || *cellValidation != "") && (scope == scopeCycle || scope == scopeCells) {
				if ctx, err = scopedCredit(ctx, output, trunk, storeRoot); err != nil {
					return err
				}
			}
			plan.capture = *capture
			plan.LanesKept, plan.HoldsCard, plan.SharesMachine = trunk, shareCardTurn(ctx), shareQuietMachine(ctx)
			return executeRun(ctx, output, *root, storeRoot, store, plan, scope)
		}
		return clioptions.WritePrettyJSON(output, plan)
	}
	// The lanes need no model resolved and read no store record: only they run, the store left unopened
	// (SQA-824). Each commit due is read once, by the planning here and by the run (dueReach).
	kept, err := processlock.RepositoryTrunkOf(ctx, *root)
	if err != nil {
		return err
	}
	lanes := Plan{LanesKept: kept, HoldsCard: shareCardTurn(ctx), SharesMachine: shareQuietMachine(ctx)}
	lanes.Yields, lanes.due = lanesYield(ctx, *root)
	// The planning lists packages and reads reach with go, so it shares the machine (quietmachine.Run) as each lane's
	// step does: it waits for a timed measurement, and no measurement starts beside it (SQA-830).
	planned := quietmachine.Run(ctx, "validate -run -lanes: the lanes' planning", output, func() (err error) {
		if err = lanes.beforePlanning(lanes.due); err != nil {
			return err
		}
		if lanes.Suites, err = cycleSuites(ctx, *root); err != nil || !*reached {
			return err
		}
		if err = lanes.beforePlanning(lanes.due); err != nil {
			return err
		}
		lanes.Standing, err = reachedStanding(ctx, *root, kept)
		return err
	})
	if planned != nil {
		return planned
	}
	return runLaneChecks(ctx, output, *root, storeRoot, lanes)
}

// registeredCells enumerates every registered model and derives its validation
// obligations from its declared functions, generically: a model with no
// activation, or absent bytes, is one registered-inactive cell; each activated
// function maps to the appropriate validation for its kind, and the projection
// of the judge the data root's calibration suites name is calibrated
// (judgeCalibration). No per-model knowledge participates.
func registeredCells(ctx context.Context, store *overgodb.Store) ([]ModelValidation, error) {
	return registeredOver(ctx, store, nil)
}

// registeredOver is registeredCells with each file judged through memo, which the caller keeps or not: a check that
// writes nothing reads the store's memo and keeps none (eligibleCells); none is the store's own, kept.
func registeredOver(ctx context.Context, store *overgodb.Store, memo *discovery.Memo) ([]ModelValidation, error) {
	entries, truncated, err := discovery.RegisteredCatalog(ctx, store, catalogLimit, memo)
	if err != nil {
		return nil, err
	}
	if truncated {
		return nil, fmt.Errorf("validate: registered catalog exceeds listing bound %d; raise the bound", catalogLimit)
	}
	entries = currentIdentities(entries, trainingworkflow.WeightsIdentity)
	judges, err := evaluation.CalibratedJudges(store.DataRoots().Datasets)
	if err != nil {
		return nil, err
	}
	var cells []ModelValidation
	for _, entry := range entries {
		name := ""
		if entry.Location != "" {
			name = filepath.Base(entry.Location)
		}
		if !entry.Present || len(entry.Capabilities) == 0 {
			cells = append(cells, ModelValidation{Model: entry.Model, ModelName: name, Location: entry.Location, Trained: entry.Trained, Measured: entry.Measured})
			continue
		}
		modality := declaredModality(ctx, store, entry.Model)
		// A capability resolves the live directory recorded for the model,
		// never the weights file, shard or head file the catalog found it by;
		// none recorded leaves its measurement unbound.
		directory, _ := discovery.ExecutionDirectory(ctx, store, entry.Model)
		for _, capability := range entry.Capabilities {
			validations := kindValidation(capability.Task)
			// The judge a calibration suite names is calibrated through its projection, by the file it is named by.
			if capability.Task == recipe.TaskProjection && judges[name] {
				validations = append(slices.Clone(validations), judgeCalibration)
			}
			if len(validations) == 0 {
				cells = append(cells, ModelValidation{Model: entry.Model, ModelName: name, Location: entry.Location, Kind: capability.Task, Modality: modality})
				continue
			}
			for _, validation := range validations {
				// The activation's recipe finds a benchmark's newest record.
				cells = append(cells, validationCells(ModelValidation{
					Model: entry.Model, ModelName: name, Location: entry.Location, Directory: directory,
					Kind: capability.Task, Modality: modality, Recipe: capability.Recipe,
					Validation: validation, Stale: capability.Stale, Trained: entry.Trained, Measured: entry.Measured,
				})...)
			}
		}
	}
	return cells, nil
}

// currentIdentities drops, at a weights location that more than one model
// identity answers to, the training capability of the identities the weights
// no longer resolve to when the identity they do resolve to carries a training
// capability of its own that is not stale. A file registered under the
// whole-file hash an older bootstrap recorded and under the complete-manifest
// identity a training run binds now has a training activation under each, and
// the superseded one's proof can never hand off: its run is recorded under the
// current identity's recipe, so it would run, fail the cycle every
// cycle. Only the training route's own resolution is proven to match the
// identity a proof binds, so no other task is dropped; a location where one
// identity alone holds training, or whose identity cannot be resolved, is left
// as the catalog lists it.
func currentIdentities(entries []discovery.CatalogEntry, resolve func(location string) (artifact.ID, error)) []discovery.CatalogEntry {
	training := func(entry discovery.CatalogEntry) bool {
		return slices.ContainsFunc(entry.Capabilities, func(capability discovery.Capability) bool { return capability.Task == recipe.TaskTraining })
	}
	byLocation := map[string][]int{}
	for index, entry := range entries {
		if entry.Location != "" && training(entry) {
			byLocation[entry.Location] = append(byLocation[entry.Location], index)
		}
	}
	entries = slices.Clone(entries)
	for location, group := range byLocation {
		if len(group) <= 1 {
			continue
		}
		current, err := resolve(location)
		if err != nil {
			log.Printf("validate: the training model at %s is unresolved, so every entry there keeps its training: %v", location, err)
			continue
		}
		at := slices.IndexFunc(group, func(index int) bool { return entries[index].Model == current })
		if at < 0 || slices.ContainsFunc(entries[group[at]].Capabilities, func(capability discovery.Capability) bool {
			return capability.Task == recipe.TaskTraining && capability.Stale != ""
		}) {
			continue
		}
		for _, index := range group {
			if index != group[at] {
				entries[index].Capabilities = slices.DeleteFunc(slices.Clone(entries[index].Capabilities), func(capability discovery.Capability) bool { return capability.Task == recipe.TaskTraining })
			}
		}
	}
	return entries
}

// kindValidation lists the appropriate validations for one declared task.
// Dispatch is by task, never by model name: an inference model earns a guard, a
// measured serving attempt and the accuracy benchmarks, an image-gen model its
// generation proof, and so on.
func kindValidation(task recipe.Task) []string {
	switch string(task) {
	case "inference":
		return append([]string{guardValidation, servingValidation}, benchmarkFamilies...)
	case "projection":
		return []string{projectionProof}
	case "image-gen":
		return []string{"image-proof", imageUserSize}
	case "video-gen":
		return []string{"video-proof", videoUserSize}
	case "speech", "transcription":
		return []string{"speech-proof"}
	case "vqa":
		return []string{"vqa-proof"}
	case "seq2seq", "forecast", "tabular", "image-embedding", "reconstruction", "generation":
		return []string{"specialized-proof"}
	case "training":
		return []string{trainingProof}
	default:
		return nil
	}
}

// declaredModality joins a model's declared evaluation domains for display; an
// undeclared or unreadable model contributes no modality label.
func declaredModality(ctx context.Context, store *overgodb.Store, model artifact.ID) string {
	domains, declared, err := modelartifact.EvalDomains(ctx, store, model)
	if err != nil || !declared || len(domains) == 0 {
		return ""
	}
	return strings.Join(domains, ",")
}

// revParse resolves a git revision to its object id through the read-only git owner.
func revParse(ctx context.Context, root, revision string) (string, error) {
	out, err := gitauthority.Query(ctx, root, "rev-parse", revision)
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}
