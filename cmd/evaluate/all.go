package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/envsetting"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/modelartifact"
	"overgo/internal/modelcli"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/remoteprovider"
)

// servableModels lists trusted, present targets in deterministic size order.
func servableModels(ctx context.Context, repository string, limit int) ([]string, error) {
	store, err := overgodb.OpenReadOnly(repository)
	if err != nil {
		return nil, err
	}
	defer store.Close()
	entries, err := discovery.ServableWithMemo(ctx, store, limit, nil)
	if err != nil {
		return nil, err
	}
	type sized struct {
		path  string
		bytes int64
	}
	models := make([]sized, 0, len(entries))
	for _, entry := range entries {
		if !entry.Present || entry.Stale != "" || entry.Location == "" {
			continue
		}
		// Hosted endpoints have no local weights and sort first.
		remote := remoteprovider.IsRemoteLocation(entry.Location)
		var bytes int64
		if !remote {
			info, err := os.Stat(entry.Location)
			if err != nil {
				return nil, err
			}
			bytes = info.Size()
		}
		models = append(models, sized{path: entry.Location, bytes: bytes})
	}
	if len(models) == 0 {
		return nil, errors.New("evaluate: the store holds no servable model")
	}
	// Validate smaller local models first; break size ties by location.
	slices.SortFunc(models, func(a, b sized) int {
		return cmp.Or(cmp.Compare(a.bytes, b.bytes), strings.Compare(a.path, b.path))
	})
	targets := make([]string, len(models))
	for index, model := range models {
		targets[index] = model.path
	}
	return targets, nil
}

// errEvaluationSliceElapsed is the cause a worker's context carries when
// its share of the evaluation budget runs out, so budget exhaustion is
// distinguishable from every other cancellation.
var errEvaluationSliceElapsed = errors.New("evaluate: the model's evaluation-budget slice elapsed")

// runAllParent fans one worker process out per servable model, the
// same isolation the manifest path uses: a model that dies cannot take
// the remaining evaluations with it.
func runAllParent(ctx context.Context, repository string, device int, family string, limit int, protocol string, budget time.Duration) error {
	commit, err := landing.RequirePassingSweep(ctx, ".")
	if err != nil {
		return err
	}
	targets, err := servableModels(ctx, repository, limit)
	if err != nil {
		return err
	}
	return withEvaluationWorkers(ctx, commit, func(command processcontrol.Command) error {
		command.Env = dataroot.EnvWith(os.Environ(), filepath.Dir(repository))
		return runAllTargets(ctx, command, targets, device, family, protocol, budget)
	})
}

// runAllTargets shares the admitted process and divides the remaining budget across models.
func runAllTargets(ctx context.Context, command processcontrol.Command, targets []string, device int, family, protocol string, budget time.Duration) error {
	deadline := time.Now().Add(budget)
	var failures []error
	for index, model := range targets {
		if err := ctx.Err(); err != nil {
			return errors.Join(errors.Join(failures...), err)
		}
		// Under a budget the user set, each model gets an equal share of the budget still unspent, so a single heavy
		// model (the 27B over the 5761-case BBH suite) is bounded to its slice rather than starving the models after
		// it; slices left unused by fast models widen the shares that follow. With none, each model runs to its end.
		var slice time.Duration
		if remaining := time.Until(deadline); budget <= 0 {
			fmt.Printf("evaluating %d/%d: %s\n", index+1, len(targets), model)
		} else if remaining <= 0 {
			failures = append(failures, fmt.Errorf("model %q: unevaluated; the %s evaluation budget elapsed", model, budget))
			continue
		} else {
			slice = remaining / time.Duration(len(targets)-index)
			fmt.Printf("evaluating %d/%d (%.1fh slice, %.1fh budget left): %s\n",
				index+1, len(targets), slice.Hours(), remaining.Hours(), model)
		}
		// The worker receives the model path: the parent already listed
		// and hashed every servable file once, and a worker that listed
		// again would hash the whole catalog before loading one model.
		arguments := []string{
			"-all", "-worker",
			"-device", strconv.Itoa(device), "-model-path", model, "-protocol", protocol,
		}
		if family != "" {
			arguments = append(arguments, "-family", family)
		}
		// The slice bounds this one worker: a single model that would run past the user's budget is terminated and
		// recorded as budget-exceeded, so no model can consume the whole pass -- the exact gap the 27B BBH run
		// exposed, where a per-model floor cannot preempt a model already inside its suite set.
		workerCtx, cancel := clioptions.Limited(ctx, slice, errEvaluationSliceElapsed)
		command.Args = arguments
		receipt, runErr := processcontrol.Run(workerCtx, command)
		cancel()
		switch {
		case errors.Is(context.Cause(workerCtx), errEvaluationSliceElapsed):
			// Budget exhaustion is a recorded outcome, not a failure: the suites the
			// worker committed before the slice elapsed are real recorded
			// evidence, and a model too heavy to finish in its share on this
			// hardware is a measured fact, not a broken pass. The pass fails
			// only on genuine evaluation errors, the same way the smoke lane
			// treats an unavailable model.
			fmt.Printf("model %q: BUDGET-EXCEEDED at its %.1fh slice; committed suites retained, remaining suites not scored\n",
				model, slice.Hours())
		case runErr != nil:
			failures = append(failures, fmt.Errorf("model %q: %w", model, runErr))
		case receipt.ExitCode != 0:
			failures = append(failures, fmt.Errorf("model %q: exit status %d", model, receipt.ExitCode))
		}
	}
	return errors.Join(failures...)
}

// runAllWorker evaluates one servable model against the store's
// derived suites and publishes the evidence through the campaign
// ledger -- the same session the manifest path opens, fed by suites
// compiled from the store instead of files. A budget the user set bounds
// the worker's own pass (the 12B BBH chat pass ran 2h18m past a 2h ceiling
// the worker accepted and ignored).
func runAllWorker(ctx context.Context, repository string, device int, family, modelPath, protocol string, budget time.Duration) error {
	if strings.TrimSpace(modelPath) == "" {
		return errors.New("evaluate: worker model path is required")
	}
	return runBudgetedPass(ctx, budget, modelPath, func(ctx context.Context) error {
		return runAllWorkerPass(ctx, repository, device, family, modelPath, protocol)
	})
}

// runBudgetedPass runs one model's pass under the budget the user set, none
// by default, and turns budget exhaustion into the recorded outcome the
// parent reports: the suites committed before the ceiling are evidence, the
// rest are not scored, and the pass is not a failure.
func runBudgetedPass(ctx context.Context, budget time.Duration, model string, pass func(context.Context) error) error {
	ctx, cancel := clioptions.Limited(ctx, budget, errEvaluationSliceElapsed)
	defer cancel()
	err := pass(ctx)
	if errors.Is(context.Cause(ctx), errEvaluationSliceElapsed) {
		fmt.Printf("model %q: BUDGET-EXCEEDED at its %.1fh budget; committed suites retained, remaining suites not scored\n",
			model, budget.Hours())
		return nil
	}
	return err
}

// runAllWorkerPass opens the session and campaigns the derived suites
// under the already-bounded context.
func runAllWorkerPass(ctx context.Context, repository string, device int, family, modelPath, protocol string) error {
	commit, err := workerRevision(ctx)
	if err != nil {
		return err
	}
	shared := manifest{Repository: repository, CodeCommit: commit, Device: device, Protocol: protocol}
	if clioptions.Preflighting() {
		if err := derivedReady(ctx, shared, modelPath, family); err != nil {
			return err
		}
	}
	if err := clioptions.Ready(); err != nil {
		return err
	}
	return runSession(ctx, shared, modelRequest{Path: modelPath, Family: family}, openEvaluationSession)
}

// derivedEvaluator: a session that campaigns the store's derived suites.
type derivedEvaluator interface {
	EvaluateDerived(context.Context, string) error
}

// declareEvalDomain binds a model's evaluation domains in the store,
// resolving the model identity through the servable listing so the
// declaration keys the same manifest every eval consumer reads.
func declareEvalDomain(ctx context.Context, repository, modelPath, domainsCSV string, limit int) error {
	domains := strings.Split(domainsCSV, ",")
	for index := range domains {
		domains[index] = strings.TrimSpace(domains[index])
	}
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	entries, err := discovery.ServableWithMemo(ctx, store, limit, nil)
	if err != nil {
		return err
	}
	wanted := filepath.Clean(modelPath)
	for _, entry := range entries {
		if !strings.EqualFold(filepath.Clean(entry.Location), wanted) {
			continue
		}
		declaration, err := modelartifact.DeclareEvalDomains(ctx, store, entry.Model, domains)
		if err != nil {
			return err
		}
		fmt.Printf("declared %s domains=%v declaration=%s\n", entry.Model, domains, declaration)
		return nil
	}
	return fmt.Errorf("evaluate: %q is not a servable model location", modelPath)
}

// Generated tasks are opt-in and independent of the imported benchmark catalog.
func generatedDraws(family string) (string, int, int, error) {
	name, counts, _ := strings.Cut(family, "/")
	if name != "generated-text" && name != "generated-tools" {
		return "", 0, 0, nil
	}
	calibrate, score, split := strings.Cut(counts, "/")
	n, err := strconv.Atoi(calibrate)
	var m int
	if err == nil && split {
		m, err = strconv.Atoi(score)
	}
	if err != nil {
		return name, 0, 0, fmt.Errorf("usage: -family %s/calibration-draws[/scoring-draws]", name)
	}
	return name, n, m, evaluation.CheckGeneratedDraws(n, m)
}

// EvaluateDerived compiles the store's suites under this session's
// authorities and campaigns each one, optionally restricted to a
// single family source suffix for bounded smoke runs.
func (s *nativeSession) EvaluateDerived(ctx context.Context, family string) error {
	if name, n, m, err := generatedDraws(family); name != "" {
		if err != nil {
			return err
		}
		if name == "generated-tools" {
			reading, err := s.campaign.GeneratedTools(ctx, n, m)
			return errors.Join(err, clioptions.WritePrettyJSON(os.Stdout, reading))
		}
		reading, err := s.campaign.GeneratedText(ctx, n, m)
		return errors.Join(err, clioptions.WritePrettyJSON(os.Stdout, reading))
	}
	// The model's input-shaping declaration lands in the store: the
	// runner derives it from the model's own metadata, and the store
	// records it as the authority every consumer reads.
	if prefix := s.runner.ScoringPrefix(); prefix != "" {
		_, declared, err := evaluation.LoadPromptTemplate(ctx, s.store, s.model)
		if err != nil {
			return err
		}
		if !declared {
			if _, err := evaluation.PublishPromptTemplate(ctx, s.store, evaluation.PromptTemplate{
				Model: s.model, Source: "tokenizer-metadata", ScoringPrefix: prefix,
			}); err != nil {
				return err
			}
			fmt.Printf("published prompt template: scoring prefix %q\n", prefix)
		}
	}
	return s.evaluateDerived(ctx, family, nil)
}

func (s *campaignSession) evaluateDerived(ctx context.Context, family string, admit func(evaluation.SuiteDescriptor) string) error {
	suites, skipped, domains, declared, err := derivedSuites(ctx, s.store, s.campaign, s.model, family)
	if err != nil {
		return err
	}
	if len(suites) == 0 {
		fmt.Printf("model domains %v admit no derived suite; nothing to evaluate\n", domains)
		return nil
	}
	// Quality runs retain their own budget and acceptance. Performance
	// qualification remains the long-form owner's separate obligation.
	selected, err := campaignDerivedSuites(ctx, s.campaign, suites, skipped, family, admit)
	if err != nil {
		return err
	}
	return familyFilterOutcome(selected, declared, domains, family)
}

// derivedSuites are the derived suites of a family the campaign would put to the model, with the cases each dropped,
// and the model's declared eval domains. Only the requested family is read and compiled: the catalog's other twenty
// thousand cases cost minutes per worker for a suite that scores in seconds. A declared eval domain routes suites: a
// DNA model never meets English multiple choice; an undeclared model keeps full coverage.
func derivedSuites(ctx context.Context, store *overgodb.Store, campaign *evaluation.Campaign, model artifact.ID, family string) (suites []evaluation.CompiledSuite, skipped map[string]int, domains []string, declared bool, err error) {
	if suites, skipped, err = evaluation.DeriveStoreSuiteFamily(ctx, store, campaign.Authorities(), family); err != nil {
		return nil, nil, nil, false, err
	}
	if domains, declared, err = modelartifact.EvalDomains(ctx, store, model); err != nil {
		return nil, nil, nil, false, err
	}
	return evaluation.FilterSuitesForDomains(suites, domains, declared), skipped, domains, declared, nil
}

// inFamily reports whether a suite is of the family asked for: every suite when none is, and a family asked for whole
// or as a count of its cases is the family, so its suite is named as the part's is.
func inFamily(descriptor evaluation.SuiteDescriptor, family string) bool {
	name, _, _ := strings.Cut(family, "/")
	return family == "" || strings.HasSuffix(descriptor.Source, "/"+name)
}

// derivedReady does the setup a local model's derived evaluation does before its weights load, and refuses where the
// evaluation would: the model's recipe resolved by the store's memo, the session's campaign and its authorities, and
// the family's derived suites under the model's domains. A preflight runs it before clioptions.Ready, so a quality
// cell whose suite the store does not hold, or whose recipe does not resolve, is refused before any cell is measured,
// where the preflight had stopped at the verifying commit and found it hours into a run. A hosted model loads no
// weights, so its session's open is its setup.
func derivedReady(ctx context.Context, shared manifest, modelPath, family string) error {
	if remoteprovider.IsRemoteLocation(modelPath) {
		return nil
	}
	store, err := overgodb.OpenReadOnly(shared.Repository)
	if err != nil {
		return err
	}
	defer store.Close()
	_, description, err := modelcli.ResolveModel(ctx, store, modelPath)
	if err != nil {
		return err
	}
	environment, err := cudaEnvironment(shared.Device)
	if err != nil {
		return err
	}
	campaign, err := nativeCampaign(store, description.Identity, shared, environment, func(bool) evaluation.Runtime { return unloadedRuntime{} })
	if err != nil {
		return err
	}
	if name, _, _, err := generatedDraws(family); name != "" {
		return err
	}
	suites, _, domains, declared, err := derivedSuites(ctx, store, campaign, description.Identity.Model, family)
	if err != nil || len(suites) == 0 {
		return err
	}
	selected := 0
	for _, suite := range suites {
		if inFamily(suite.Descriptor(), family) {
			selected++
		}
	}
	return familyFilterOutcome(selected, declared, domains, family)
}

// unloadedRuntime stands in for a runner whose weights a preflight does not load: it answers nothing.
type unloadedRuntime struct{}

// campaignDerivedSuites campaigns the derived suites of one family (every
// family when blank); admit names why a suite is not taken (nil admits
// all) and the count of campaigned suites is returned. A case the store
// holds an answer to, by this code, is not put to the model (Evaluate).
func campaignDerivedSuites(ctx context.Context, campaign *evaluation.Campaign, suites []evaluation.CompiledSuite, skipped map[string]int, family string, admit func(evaluation.SuiteDescriptor) string) (int, error) {
	for name, dropped := range skipped {
		fmt.Printf("suite %s: %d case(s) outside the exact vocabulary skipped\n", name, dropped)
	}
	var records []artifact.ID
	selected := 0
	for _, suite := range suites {
		descriptor := suite.Descriptor()
		if !inFamily(descriptor, family) {
			continue
		}
		if admit != nil {
			if refusal := admit(descriptor); refusal != "" {
				fmt.Printf("suite %s (%s): not taken; %s\n", descriptor.Source, descriptor.Kind, refusal)
				continue
			}
		}
		selected++
		fmt.Printf("suite %s (%s, %d cases)%s\n", descriptor.Source, descriptor.Kind, descriptor.Cases, suiteUnitsLine(descriptor))
		result, err := campaign.Evaluate(evaluation.WithProgress(ctx, printProgress), suite)
		if err != nil {
			return selected, fmt.Errorf("evaluate: %s: %w", descriptor.Source, err)
		}
		for _, metric := range result.Metrics {
			fmt.Printf("  %s = %v %s\n", metric.Name, metric.Value, metric.Unit)
		}
		fmt.Print(unreadLine(result))
		records = append(records, result.Evaluation)
	}
	if path := envsetting.Neutral(evaluation.RecordsEnvironment, "reports the evaluations of a worker to its parent without changing its answers"); path != "" {
		return selected, jsonfile.Write(path, records, clioptions.PrivateFileMode)
	}
	return selected, nil
}

// unreadLine says how many of a reading's answers named no option and why each named none, the request's causes
// first, so a reading shows what its request lost beside what the model did; empty where every answer named one.
func unreadLine(result evaluation.CampaignResult) string {
	if result.Unread == (evaluation.UnreadCauses{}) {
		return ""
	}
	return "  answers that named no option: " + result.Unread.String() + "\n"
}

// familyFilterOutcome decides an empty family selection: a model whose
// declared domains admit other suites but not this family is excluded
// by its own declaration — the outcome is a named skip, exactly
// like the domain filter admitting nothing at all. Undeclared models
// keep full coverage, so a missed filter there names a family the
// catalog cannot serve.
func familyFilterOutcome(selected int, declared bool, domains []string, family string) error {
	if selected > 0 {
		return nil
	}
	if declared {
		fmt.Printf("model domains %v admit no %s suite; nothing to evaluate\n", domains, family)
		return nil
	}
	return errors.New("evaluate: no derived suite matched the family filter")
}

func suiteUnitsLine(s evaluation.SuiteDescriptor) string {
	if s.Units == 0 {
		return ""
	}
	return fmt.Sprintf(" partition=%s independent-units=%d", s.Partition, s.Units)
}
