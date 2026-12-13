package modelrecipe

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"slices"
	"strings"
	"syscall"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

func PublishCandidate(ctx context.Context, store artifact.Repository, key string, definition recipe.Definition) (artifact.CommitID, recipe.LifecycleEvent, error) {
	return publishCandidate(ctx, store, key, definition)
}

func publishCandidate(
	ctx context.Context,
	store artifact.Repository,
	key string,
	definition recipe.Definition,
) (artifact.CommitID, recipe.LifecycleEvent, error) {
	definitionContent, err := definition.ArtifactContent()
	if err != nil {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, err
	}
	event, err := recipe.NewLifecycleEvent(definition, "", recipe.StatusCandidate, nil, nil, nil)
	if err != nil {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, err
	}
	eventContent, err := event.Content()
	if err != nil {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, err
	}
	contents := []artifact.Content{definitionContent, eventContent}
	lineage := event.Lineage()
	aliases := []artifact.AliasBinding{{Name: statusAlias(definition.ID), Target: event.ID}}
	for _, dependency := range definition.Dependencies {
		lineage = append(lineage, artifact.Lineage{
			Child: definition.ID, Parent: dependency.Artifact, Relation: artifact.RelationDependsOn,
		})
	}
	policyContent, policyAlias, policyFound, err := runtimePolicyBinding(definition)
	if err != nil {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, err
	}
	if policyFound {
		contents = append(contents, policyContent)
		aliases = append(aliases, policyAlias)
		lineage = append(lineage, artifact.Lineage{
			Child: definition.ID, Parent: policyContent.Descriptor.ID, Relation: artifact.RelationDependsOn,
		})
	}
	batch, err := artifact.NewDocumentBatch(key, contents, lineage, aliases)
	if err != nil {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, err
	}
	commit, err := artifact.CommitBatch(ctx, store, batch)
	return commit, event, err
}

func Transition(
	ctx context.Context,
	store artifact.Repository,
	key string,
	definition recipe.Definition,
	to recipe.Status,
	evidence []artifact.ID,
	supersedes *artifact.ID,
	terminal ...runrecord.StageReceipt,
) (artifact.CommitID, recipe.LifecycleEvent, error) {
	if to == recipe.StatusVerified {
		if len(terminal) != 1 || supersedes != nil {
			return artifact.CommitID{}, recipe.LifecycleEvent{}, errors.New("model recipe: verified transition requires one non-serving terminal receipt")
		}
		return verifiedTransition(ctx, store, key, definition, evidence, terminal[0])
	}
	if len(terminal) != 0 {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, errors.New("model recipe: terminal receipt is reserved for supervised verification")
	}
	return transition(ctx, store, key, definition, to, evidence, supersedes, nil, nil, nil, nil)
}

// Verification defines immutable verifier gate/run identities.
type Verification struct {
	Gate artifact.ID
	Run  artifact.ID
}

// ActivateCapability advances one definition through verified activation.
func ActivateCapability(
	ctx context.Context,
	store artifact.Repository,
	definition recipe.Definition,
	verification Verification,
	tier recipe.EvidenceTier,
	reason string,
) error {
	if strings.TrimSpace(reason) == "" || strings.TrimSpace(reason) != reason || !tier.Valid() {
		return errors.New("model recipe: activation decision is invalid")
	}
	state, published, err := Status(ctx, store, definition.ID)
	if err != nil {
		return err
	}
	if !published {
		if _, _, err := PublishCandidate(ctx, store, "recipe/candidate/"+definition.ID.String(), definition); err != nil {
			return fmt.Errorf("model recipe: publish candidate: %w", err)
		}
		state = recipe.StatusCandidate
	} else if err := EnsureRuntimePolicy(ctx, store, definition); err != nil {
		return err
	}
	if state == recipe.StatusCandidate {
		if _, _, err := Transition(
			ctx, store, "recipe/validated/"+definition.ID.String(), definition,
			recipe.StatusValidated, nil, nil,
		); err != nil {
			return fmt.Errorf("model recipe: transition validated: %w", err)
		}
		state = recipe.StatusValidated
	}
	switch state {
	case recipe.StatusActive:
		if err := reverifyActiveCapability(ctx, store, definition, verification, tier, reason); err != nil {
			return err
		}
		return retireSameLocationActivations(ctx, store, definition, verification)
	case recipe.StatusValidated:
	default:
		return fmt.Errorf("model recipe: recipe %s is %q; activation resumes only from candidate or validated", definition.ID, state)
	}
	var supersedes *artifact.ID
	activeID, active, err := artifact.ResolveAlias(ctx, store, activeAlias(definition.Model, definition.Task))
	if err != nil {
		return err
	}
	if active && activeID != definition.ID {
		supersedes = &activeID
	}
	if _, _, err := ActivateVerified(
		ctx, store, "recipe/active/"+definition.ID.String(), definition,
		verification, tier, reason, nil, supersedes,
	); err != nil {
		return fmt.Errorf("model recipe: transition active: %w", err)
	}
	return retireSameLocationActivations(ctx, store, definition, verification)
}

// RetireActiveCapability supersedes an invalid active recipe with failed proof.
func RetireActiveCapability(
	ctx context.Context,
	store artifact.Repository,
	candidate recipe.Definition,
	verification Verification,
	reason string,
) error {
	if strings.TrimSpace(reason) == "" {
		return errors.New("model recipe: retirement reason is empty")
	}
	activeID, active, err := artifact.ResolveAlias(ctx, store, activeAlias(candidate.Model, candidate.Task))
	if err != nil {
		return err
	}
	if !active {
		return errors.New("model recipe: retirement requires an active recipe")
	}
	definition, err := recipe.RequireDefinition(ctx, store, activeID)
	if err != nil {
		return err
	}
	current, err := currentEvent(ctx, store, definition.ID)
	if err != nil {
		return err
	}
	if current.To != recipe.StatusActive || definition.Model != candidate.Model || definition.Task != candidate.Task {
		return errors.New("model recipe: retirement subject mismatch")
	}
	failed, err := runrecord.VerifyFailedGateRun(
		ctx, store, candidate.ID, verification.Gate, verification.Run,
	)
	if err != nil {
		return err
	}
	decision, err := recipe.NewDecision(
		definition.ID, recipe.DecisionRefused, recipe.EvidenceVerified, reason,
		recipe.Decider{CodeCommit: failed.Gate.CodeCommit, Derivation: failed.Gate.ID},
		[]artifact.ID{failed.Gate.ID, failed.Run.ID},
	)
	if err != nil {
		return err
	}
	batch, err := decision.Batch(
		"recipe/retirement-decision/" + definition.ID.String() + "/" + decision.ID.String(),
	)
	if err != nil {
		return err
	}
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
		return err
	}
	_, _, err = Transition(
		ctx, store, "recipe/retired/"+definition.ID.String()+"/"+decision.ID.String(),
		definition, recipe.StatusSuperseded,
		[]artifact.ID{decision.ID, failed.Gate.ID, failed.Run.ID}, nil,
	)
	return err
}

// ReleaseRetiredAlias removes the active alias a successor-less retirement
// leaves. RetireActiveCapability keeps it for RollbackActivation to
// supersede; with nothing to restore (remote provider withdrawn) the alias
// is released so the catalog drops the model instead of reporting an alias
// naming a refused recipe. Precondition: alias names a superseded/refused
// recipe; active -> retire through the evidence-backed path first.
func ReleaseRetiredAlias(ctx context.Context, store artifact.Repository, model artifact.ID, task recipe.Task) error {
	alias := activeAlias(model, task)
	retiredID, bound, err := artifact.ResolveAlias(ctx, store, alias)
	if err != nil {
		return err
	}
	if !bound {
		return errors.New("model recipe: no active alias to release")
	}
	status, published, err := Status(ctx, store, retiredID)
	if err != nil {
		return err
	}
	if !published || status != recipe.StatusSuperseded && status != recipe.StatusRefused {
		return errors.New("model recipe: the active alias names a recipe that is not retired; retire it through the evidence-backed path first")
	}
	_, err = artifact.CommitBatch(ctx, store, artifact.Batch{
		Key:     "recipe/released-alias/" + retiredID.String(),
		Aliases: []artifact.AliasBinding{artifact.AliasRemoval(alias, retiredID)},
	})
	return err
}

// ErrTrustedActivation refuses the retirement, as orphaned, of an activation
// that is trusted and that something can still run under.
var ErrTrustedActivation = errors.New("model recipe: the activation is trusted and its bytes are present; retire it through the evidence-backed path")

// liveLocalLocations returns every recorded file or directory location of model
// that still exists on this machine, canonicalized and deduplicated. A location
// that cannot be read is an error, never one that is gone.
func liveLocalLocations(ctx context.Context, store artifact.Reader, model artifact.ID) ([]artifact.Location, error) {
	type key struct {
		kind  artifact.LocationKind
		value string
	}
	locations, err := store.Locations(ctx, model)
	if err != nil {
		return nil, err
	}
	var live []artifact.Location
	seen := map[key]struct{}{}
	for _, location := range locations {
		if location.Kind != artifact.LocationFile && location.Kind != artifact.LocationDirectory {
			continue
		}
		canonical, canonicalErr := artifact.CanonicalLocalLocation(model, location.Kind, location.Value)
		if errors.Is(canonicalErr, fs.ErrNotExist) || errors.Is(canonicalErr, syscall.ENOTDIR) {
			continue // gone from this machine, so not live
		}
		if canonicalErr != nil {
			return nil, canonicalErr
		}
		k := key{kind: canonical.Kind, value: canonical.Value}
		if _, dup := seen[k]; dup {
			continue
		}
		seen[k] = struct{}{}
		live = append(live, canonical)
	}
	return live, nil
}

// retireSameLocationActivations retires any other active model for the same
// task whose live local locations are all live local locations of definition's
// newly activated model, preventing duplicate active identities for one path.
func retireSameLocationActivations(
	ctx context.Context,
	store artifact.Repository,
	definition recipe.Definition,
	verification Verification,
) error {
	type key struct {
		kind  artifact.LocationKind
		value string
	}
	aliases, ok := store.(interface {
		VisitAliases(context.Context, string, func(overgodb.AliasView) error) error
	})
	if !ok {
		return nil
	}
	heirLocations, err := liveLocalLocations(ctx, store, definition.Model)
	if err != nil || len(heirLocations) == 0 {
		return err
	}
	heirSet := make(map[key]struct{}, len(heirLocations))
	for _, location := range heirLocations {
		heirSet[key{kind: location.Kind, value: location.Value}] = struct{}{}
	}
	var superseded []artifact.ID
	if err := aliases.VisitAliases(ctx, ActiveAliasPrefix(definition.Task), func(alias overgodb.AliasView) error {
		otherModel, otherTask, parsed := ParseActiveAlias(alias.Name)
		if !parsed || otherTask != definition.Task || otherModel == definition.Model {
			return nil
		}
		otherLocations, locErr := liveLocalLocations(ctx, store, otherModel)
		if locErr != nil || len(otherLocations) == 0 {
			return locErr
		}
		for _, location := range otherLocations {
			if _, shared := heirSet[key{kind: location.Kind, value: location.Value}]; !shared {
				return nil
			}
		}
		superseded = append(superseded, otherModel)
		return nil
	}); err != nil {
		return err
	}
	if len(superseded) == 0 {
		return nil
	}
	verified, err := runrecord.VerifyGateRun(ctx, store, definition.ID, verification.Gate, verification.Run)
	if err != nil {
		return err
	}
	reason := fmt.Sprintf("same %s location now activates %s", definition.Task, definition.Model)
	for _, otherModel := range superseded {
		if err := RetireSupersededActivation(
			ctx, store, otherModel, definition.Model, definition.Task, verified.Gate.CodeCommit, reason,
		); err != nil {
			return err
		}
	}
	return nil
}

// dead says why nothing can run under a trusted activation of model, which is
// the evidence of its retirement, or refuses with ErrTrustedActivation when
// something can. A live file or directory of the model's is one a run can be
// given. With no bound, one live location refuses. With one, a location that a
// run still binds as the model refuses, and a location a run binds as another
// model is evidence.
func dead(ctx context.Context, store artifact.Reader, model artifact.ID, bound func(path string) (artifact.ID, error)) (evidence, refusal error) {
	live, err := liveLocalLocations(ctx, store, model)
	if err != nil {
		return nil, err
	}
	var moved []string
	for _, location := range live {
		if bound == nil {
			return nil, ErrTrustedActivation
		}
		now, err := bound(location.Value)
		if err != nil {
			return nil, err
		}
		if now == model {
			return nil, ErrTrustedActivation
		}
		moved = append(moved, fmt.Sprintf("a run over %s binds %s", location.Value, now))
	}
	if len(moved) != 0 {
		return fmt.Errorf("model recipe: no run binds %s any more: %s", model, strings.Join(moved, "; ")), nil
	}
	if _, pathErr := artifact.AvailablePath(ctx, store, model, artifact.LocationFile); pathErr != nil {
		return pathErr, nil
	}
	return nil, ErrTrustedActivation
}

// RetireOrphanedActivation retires an activation whose own trust check
// fails -- a stale alias left behind when a schema migration changed
// the model identity, or an activation whose verifier evidence never
// stood. The failed trust check IS the evidence: a trusted activation
// is refused here and must retire through the evidence-backed path.
//
// A trusted activation can still be dead in two ways, and each is measured.
// No recorded location holds the model's bytes, so the identity resolves from
// nothing. Or the bytes are there and bound says a run over each live file of
// them binds another model, as after a change to how a model is identified,
// so nothing can run under the activation. A nil bound reads only the first.
func RetireOrphanedActivation(
	ctx context.Context,
	store artifact.Repository,
	model artifact.ID,
	task recipe.Task,
	revision, reason string,
	bound func(path string) (artifact.ID, error),
) error {
	if strings.TrimSpace(reason) == "" {
		return errors.New("model recipe: retirement reason is empty")
	}
	alias := activeAlias(model, task)
	activeID, active, err := artifact.ResolveAlias(ctx, store, alias)
	if err != nil {
		return err
	}
	if !active {
		return errors.New("model recipe: retirement requires an active recipe")
	}
	_, _, trustErr := ActiveRecord(ctx, store, model, task)
	if trustErr == nil {
		if trustErr, err = dead(ctx, store, model, bound); err != nil {
			return err
		}
	}
	definition, err := recipe.RequireDefinition(ctx, store, activeID)
	if err != nil {
		return err
	}
	// The measured trust failure is the retirement evidence: it is
	// committed verbatim so the refusal cites an observation, not an
	// assertion.
	failureContract := artifact.DocumentContract{
		Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType,
		Schema: "overgo/orphan-trust-failure/v1",
	}
	failureBody, err := json.Marshal(struct {
		Model    artifact.ID `json:"model"`
		Task     recipe.Task `json:"task"`
		Recipe   artifact.ID `json:"recipe"`
		Failure  string      `json:"failure"`
		Revision string      `json:"revision"`
	}{Model: model, Task: task, Recipe: definition.ID, Failure: trustErr.Error(), Revision: revision})
	if err != nil {
		return err
	}
	failure, err := failureContract.ContentBytes(failureBody)
	if err != nil {
		return err
	}
	decision, err := recipe.NewDecision(
		definition.ID, recipe.DecisionRefused, recipe.EvidenceVerified,
		reason+"; trust check: "+trustErr.Error(),
		recipe.Decider{CodeCommit: revision, Derivation: definition.ID},
		[]artifact.ID{failure.Descriptor.ID},
	)
	if err != nil {
		return err
	}
	batch, err := decision.Batch(
		"recipe/orphan-retirement/" + definition.ID.String() + "/" + decision.ID.String(),
	)
	if err != nil {
		return err
	}
	batch.Artifacts = append(batch.Artifacts, failure.Descriptor)
	batch.Contents = append(batch.Contents, failure)
	// The orphan has no successor, so the active alias is removed
	// outright: a retired recipe must leave the catalog, not linger as
	// an alias naming a refused definition.
	batch.Aliases = append(batch.Aliases, artifact.AliasRemoval(alias, activeID))
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
		return err
	}
	_, _, err = Transition(
		ctx, store, "recipe/retired/"+definition.ID.String()+"/"+decision.ID.String(),
		definition, recipe.StatusSuperseded,
		[]artifact.ID{decision.ID, failure.Descriptor.ID}, nil,
	)
	return err
}

// RetireSupersededActivation retires model's activation for task in favor of
// successor, a model active and trusted for the same task that takes its
// place: built from the same source files, as a model served from its own
// files takes a conversion's place. The caller holds that evidence and names it
// in reason; the successor's activation is recorded beside it, and the alias
// is removed, so the catalog lists one model for those files.
func RetireSupersededActivation(
	ctx context.Context,
	store artifact.Repository,
	model, successor artifact.ID,
	task recipe.Task,
	revision, reason string,
) error {
	if strings.TrimSpace(reason) == "" {
		return errors.New("model recipe: retirement reason is empty")
	}
	if model == successor {
		return errors.New("model recipe: a model does not supersede itself")
	}
	alias := activeAlias(model, task)
	activeID, active, err := artifact.ResolveAlias(ctx, store, alias)
	if err != nil {
		return err
	}
	if !active {
		return errors.New("model recipe: retirement requires an active recipe")
	}
	heir, trusted, err := ActiveRecord(ctx, store, successor, task)
	if err != nil || !trusted {
		return errors.Join(fmt.Errorf("model recipe: %s supersedes no activation without a trusted %s activation of its own", successor, task), err)
	}
	definition, err := recipe.RequireDefinition(ctx, store, activeID)
	if err != nil {
		return err
	}
	evidenceContract := artifact.DocumentContract{
		Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType,
		Schema: "overgo/superseded-activation/v1",
	}
	evidenceBody, err := json.Marshal(struct {
		Model           artifact.ID `json:"model"`
		Task            recipe.Task `json:"task"`
		Recipe          artifact.ID `json:"recipe"`
		Successor       artifact.ID `json:"successor"`
		SuccessorRecipe artifact.ID `json:"successor_recipe"`
		Revision        string      `json:"revision"`
	}{Model: model, Task: task, Recipe: definition.ID, Successor: successor, SuccessorRecipe: heir.Definition.ID, Revision: revision})
	if err != nil {
		return err
	}
	evidence, err := evidenceContract.ContentBytes(evidenceBody)
	if err != nil {
		return err
	}
	decision, err := recipe.NewDecision(
		definition.ID, recipe.DecisionRefused, recipe.EvidenceVerified,
		reason+"; superseded by "+successor.String()+" under "+heir.Definition.ID.String(),
		recipe.Decider{CodeCommit: revision, Derivation: definition.ID},
		[]artifact.ID{evidence.Descriptor.ID, heir.Definition.ID},
	)
	if err != nil {
		return err
	}
	batch, err := decision.Batch("recipe/superseded-retirement/" + definition.ID.String() + "/" + decision.ID.String())
	if err != nil {
		return err
	}
	batch.Artifacts = append(batch.Artifacts, evidence.Descriptor)
	batch.Contents = append(batch.Contents, evidence)
	batch.Aliases = append(batch.Aliases, artifact.AliasRemoval(alias, activeID))
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
		return err
	}
	_, _, err = Transition(
		ctx, store, "recipe/retired/"+definition.ID.String()+"/"+decision.ID.String(),
		definition, recipe.StatusSuperseded,
		[]artifact.ID{decision.ID, evidence.Descriptor.ID}, nil,
	)
	return err
}

// reverifyActiveCapability: refresh proof after verifier-schema or code change.
func reverifyActiveCapability(
	ctx context.Context,
	store artifact.Repository,
	definition recipe.Definition,
	verification Verification,
	tier recipe.EvidenceTier,
	reason string,
) error {
	current, err := currentEvent(ctx, store, definition.ID)
	if err != nil {
		return err
	}
	if current.To != recipe.StatusActive {
		return fmt.Errorf("model recipe: recipe %s is not active", definition.ID)
	}
	verified, err := runrecord.VerifyGateRun(ctx, store, definition.ID, verification.Gate, verification.Run)
	if err != nil {
		return err
	}
	if slices.Contains(current.Evidence, verification.Gate) && slices.Contains(current.Evidence, verification.Run) {
		return nil
	}
	decision, err := recipe.NewDecision(
		definition.ID, recipe.DecisionAccepted, tier, reason,
		recipe.Decider{CodeCommit: verified.Gate.CodeCommit, Derivation: verified.Gate.ID},
		[]artifact.ID{verified.Gate.ID, verified.Run.ID},
	)
	if err != nil {
		return err
	}
	decisionContent, err := decision.Content()
	if err != nil {
		return err
	}
	event, err := recipe.NewLifecycleEvent(
		definition, recipe.StatusActive, recipe.StatusActive, &current.ID, nil,
		[]artifact.ID{decision.ID, verified.Gate.ID, verified.Run.ID},
	)
	if err != nil {
		return err
	}
	eventContent, err := event.Content()
	if err != nil {
		return err
	}
	batch, err := artifact.NewDocumentBatch(
		"recipe/reverified/"+definition.ID.String()+"/"+event.ID.String(),
		[]artifact.Content{decisionContent, eventContent},
		append(decision.Lineage(), event.Lineage()...),
		[]artifact.AliasBinding{artifact.AliasMove(statusAlias(definition.ID), event.ID, current.ID)},
	)
	if err != nil {
		return err
	}
	_, err = artifact.CommitBatch(ctx, store, batch)
	return err
}

// ActivateVerified promotes an accepted, successfully verified recipe and its
// alias transition in one repository commit.
func ActivateVerified(
	ctx context.Context,
	store artifact.Repository,
	key string,
	definition recipe.Definition,
	verification Verification,
	tier recipe.EvidenceTier,
	reason string,
	evidence []artifact.ID,
	supersedes *artifact.ID,
) (artifact.CommitID, recipe.LifecycleEvent, error) {
	if strings.TrimSpace(reason) == "" || strings.TrimSpace(reason) != reason {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, errors.New("model recipe: activation reason is invalid")
	}
	verified, err := runrecord.VerifyGateRun(ctx, store, definition.ID, verification.Gate, verification.Run)
	if err != nil {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, err
	}
	decisionEvidence := append(slices.Clone(evidence), verified.Gate.ID, verified.Run.ID)
	decision, err := recipe.NewDecision(
		definition.ID, recipe.DecisionAccepted, tier, reason,
		recipe.Decider{CodeCommit: verified.Gate.CodeCommit, Derivation: verified.Gate.ID},
		decisionEvidence,
	)
	if err != nil {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, err
	}
	decisionContent, err := decision.Content()
	if err != nil {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, err
	}
	evidence = append([]artifact.ID{decision.ID}, decision.Evidence...)
	return transition(
		ctx, store, key, definition, recipe.StatusActive, evidence, supersedes,
		[]artifact.Content{decisionContent}, decision.Lineage(), &verification, nil,
	)
}

func transition(
	ctx context.Context,
	store artifact.Repository,
	key string,
	definition recipe.Definition,
	to recipe.Status,
	evidence []artifact.ID,
	supersedes *artifact.ID,
	pending []artifact.Content,
	pendingLineage []artifact.Lineage,
	verification *Verification,
	prepared *artifact.Batch,
) (artifact.CommitID, recipe.LifecycleEvent, error) {
	previous, err := currentEvent(ctx, store, definition.ID)
	if err != nil {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, err
	}
	if previous.Recipe != definition.ID || previous.Model != definition.Model || previous.Task != definition.Task {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, errors.New("model recipe: lifecycle subject mismatch")
	}
	if to == recipe.StatusActive {
		if verification == nil {
			return artifact.CommitID{}, recipe.LifecycleEvent{}, errors.New("model recipe: activation requires verifier gate/run identities")
		}
		if _, ok, lookupErr := store.Artifact(ctx, definition.Model); lookupErr != nil || !ok {
			if lookupErr != nil {
				return artifact.CommitID{}, recipe.LifecycleEvent{}, lookupErr
			}
			return artifact.CommitID{}, recipe.LifecycleEvent{}, errors.New("model recipe: activation model artifact is absent")
		}
		if _, verifyErr := runrecord.VerifyGateRun(
			ctx, store, definition.ID, verification.Gate, verification.Run,
		); verifyErr != nil {
			return artifact.CommitID{}, recipe.LifecycleEvent{}, fmt.Errorf("model recipe: activation verification: %w", verifyErr)
		}
		decision, found, decisionErr := findDecision(
			ctx, store, definition.ID, recipe.DecisionAccepted, evidence, pending,
		)
		if decisionErr != nil {
			return artifact.CommitID{}, recipe.LifecycleEvent{}, decisionErr
		}
		if !found || !activationDecisionMatches(decision, definition.ID, *verification) {
			return artifact.CommitID{}, recipe.LifecycleEvent{}, errors.New("model recipe: activation requires an exact accepted decision")
		}
	}
	pendingIDs := make(map[artifact.ID]struct{}, len(pending))
	for _, content := range pending {
		pendingIDs[content.Descriptor.ID] = struct{}{}
	}
	if prepared != nil {
		for _, content := range prepared.Contents {
			pendingIDs[content.Descriptor.ID] = struct{}{}
		}
	}
	for _, evidenceID := range evidence {
		if _, ok := pendingIDs[evidenceID]; ok {
			continue
		}
		if _, ok, lookupErr := store.Artifact(ctx, evidenceID); lookupErr != nil || !ok {
			if lookupErr != nil {
				return artifact.CommitID{}, recipe.LifecycleEvent{}, lookupErr
			}
			return artifact.CommitID{}, recipe.LifecycleEvent{}, fmt.Errorf("model recipe: unknown evidence %s", evidenceID)
		}
	}
	if to == recipe.StatusRefused {
		decision, found, decisionErr := findDecision(
			ctx, store, definition.ID, recipe.DecisionRefused, evidence, pending,
		)
		if decisionErr != nil {
			return artifact.CommitID{}, recipe.LifecycleEvent{}, decisionErr
		}
		if !found || decision.Reason == "" {
			return artifact.CommitID{}, recipe.LifecycleEvent{}, errors.New("model recipe: refusal requires typed decision evidence")
		}
	}
	event, err := recipe.NewLifecycleEvent(definition, previous.To, to, &previous.ID, supersedes, evidence)
	if err != nil {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, err
	}
	eventContent, err := event.Content()
	if err != nil {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, err
	}
	contents := append(append([]artifact.Content(nil), pending...), eventContent)
	pendingLineage = append(pendingLineage, event.Lineage()...)
	aliases := []artifact.AliasBinding{artifact.AliasMove(statusAlias(definition.ID), event.ID, previous.ID)}
	var descriptors []artifact.Descriptor
	if prepared != nil {
		contents = append(prepared.Contents, contents...)
		pendingLineage = append(prepared.Lineage, pendingLineage...)
		aliases = append(prepared.Aliases, aliases...)
		descriptors = append(descriptors, prepared.Artifacts...)
	}
	if to == recipe.StatusActive {
		activeID, active, lookupErr := artifact.ResolveAlias(ctx, store, activeAlias(definition.Model, definition.Task))
		if lookupErr != nil {
			return artifact.CommitID{}, recipe.LifecycleEvent{}, lookupErr
		}
		if active && (supersedes == nil || *supersedes != activeID) {
			return artifact.CommitID{}, recipe.LifecycleEvent{}, errors.New("model recipe: activation must supersede current active recipe")
		}
		if !active && supersedes != nil {
			return artifact.CommitID{}, recipe.LifecycleEvent{}, errors.New("model recipe: activation supersedes no active recipe")
		}
		aliases = append(aliases, artifact.AliasMoveFrom(activeAlias(definition.Model, definition.Task), definition.ID, supersedes))
		// A rollback supersedes an alias holder that is already retired;
		// its superseded event stands, so only the alias moves.
		if active {
			if oldEvent, loadErr := currentEvent(ctx, store, activeID); loadErr != nil {
				return artifact.CommitID{}, recipe.LifecycleEvent{}, loadErr
			} else if oldEvent.To == recipe.StatusSuperseded {
				active = false
			}
		}
		if active {
			oldDefinition, loadErr := recipe.RequireDefinition(ctx, store, activeID)
			if loadErr != nil {
				return artifact.CommitID{}, recipe.LifecycleEvent{}, loadErr
			}
			oldEvent, loadErr := currentEvent(ctx, store, activeID)
			if loadErr != nil {
				return artifact.CommitID{}, recipe.LifecycleEvent{}, loadErr
			}
			superseded, loadErr := recipe.NewLifecycleEvent(
				oldDefinition, oldEvent.To, recipe.StatusSuperseded, &oldEvent.ID, nil, evidence,
			)
			if loadErr != nil {
				return artifact.CommitID{}, recipe.LifecycleEvent{}, loadErr
			}
			supersededContent, loadErr := superseded.Content()
			if loadErr != nil {
				return artifact.CommitID{}, recipe.LifecycleEvent{}, loadErr
			}
			contents = append(contents, supersededContent)
			pendingLineage = append(pendingLineage, superseded.Lineage()...)
			aliases = append(aliases, artifact.AliasMove(statusAlias(activeID), superseded.ID, oldEvent.ID))
		}
	}
	batch, err := artifact.NewDocumentBatch(key, contents, pendingLineage, aliases)
	if err != nil {
		return artifact.CommitID{}, recipe.LifecycleEvent{}, err
	}
	batch.Artifacts = append(batch.Artifacts, descriptors...)
	commit, err := artifact.CommitBatch(ctx, store, batch)
	return commit, event, err
}

type Activation struct {
	Definition recipe.Definition
	Event      recipe.LifecycleEvent
	Tier       recipe.EvidenceTier
	Decisions  []recipe.Decision
	Verified   runrecord.Verification
}

// HasActiveRecipe reports declaration only; ActiveRecord validates evidence.
func HasActiveRecipe(ctx context.Context, store artifact.Reader, modelID artifact.ID, task recipe.Task) (bool, error) {
	id, ok, err := artifact.ResolveAlias(ctx, store, activeAlias(modelID, task))
	if err != nil || !ok {
		return ok, err
	}
	status, published, err := Status(ctx, store, id)
	if err != nil || !published {
		return false, err
	}
	return status != recipe.StatusSuperseded && status != recipe.StatusRefused, nil
}

func ActiveRecord(ctx context.Context, store artifact.Reader, modelID artifact.ID, task recipe.Task) (Activation, bool, error) {
	id, ok, err := artifact.ResolveAlias(ctx, store, activeAlias(modelID, task))
	if err != nil || !ok {
		return Activation{}, ok, err
	}
	definition, err := recipe.RequireDefinition(ctx, store, id)
	if err != nil {
		return Activation{}, false, err
	}
	if definition.Model != modelID || definition.Task != task {
		return Activation{}, false, errors.New("model recipe: active alias subject mismatch")
	}
	event, err := currentEvent(ctx, store, definition.ID)
	if err != nil {
		return Activation{}, false, err
	}
	decisions, err := loadDecisions(ctx, store, event.Evidence)
	if err != nil {
		return Activation{}, false, err
	}
	if event.To != recipe.StatusActive {
		if reason := refusal(decisions, definition.ID); reason != "" {
			return Activation{}, false, fmt.Errorf("model recipe: active alias names refused recipe: %s", reason)
		}
		return Activation{}, false, fmt.Errorf("model recipe: active alias names recipe in %q state", event.To)
	}
	verified, err := runrecord.VerifyEvidence(ctx, store, definition.ID, event.Evidence)
	if err != nil {
		return Activation{}, false, fmt.Errorf("model recipe: active recipe lacks verified evidence: %w", err)
	}
	tier := recipe.EvidenceVerified
	// Evidence produced at a remote backend verifies nothing the store can
	// reproduce, so such an activation reads as experimental whatever its
	// decisions claim.
	if environment, err := runrecord.RequireEnvironment(ctx, store, verified.Gate.Environment); err != nil {
		return Activation{}, false, fmt.Errorf("model recipe: active recipe evidence environment: %w", err)
	} else if !environment.Reproducible() {
		tier = recipe.EvidenceExperimental
	}
	accepted := false
	for _, decision := range decisions {
		verification := Verification{Gate: verified.Gate.ID, Run: verified.Run.ID}
		if activationDecisionMatches(decision, definition.ID, verification) {
			accepted = true
			if decision.Tier.StrongerThan(tier) {
				tier = decision.Tier
			}
		}
	}
	if !accepted {
		return Activation{}, false, errors.New("model recipe: active recipe lacks exact accepted decision")
	}
	return Activation{
		Definition: definition, Event: event, Tier: tier, Decisions: slices.Clone(decisions), Verified: verified,
	}, true, nil
}

func activationDecisionMatches(decision recipe.Decision, subject artifact.ID, verification Verification) bool {
	return decision.Subject == subject && decision.Outcome == recipe.DecisionAccepted && decision.Reason != "" &&
		decision.Decider.Derivation == verification.Gate &&
		slices.Contains(decision.Evidence, verification.Gate) && slices.Contains(decision.Evidence, verification.Run)
}

// ResolveActiveCapability returns the verified executable capability program.
func ResolveActiveCapability(ctx context.Context, store artifact.Reader, modelID artifact.ID, task recipe.Task) (Activation, recipe.Program, error) {
	return resolveActiveCapability(ctx, store, modelID, task)
}

func resolveActiveCapability(ctx context.Context, store artifact.Reader, modelID artifact.ID, task recipe.Task) (Activation, recipe.Program, error) {
	activation, active, err := ActiveRecord(ctx, store, modelID, task)
	if err == nil && !active {
		err = fmt.Errorf("model recipe: model %s has no active %s recipe", modelID, task)
	}
	if err != nil {
		return Activation{}, recipe.Program{}, err
	}
	// Inference executes through the compiled runner, never through a
	// capability program, but its ordered program still resolves here: the
	// catalog carries the inference module contracts, and selection needs
	// the program only for its definition, resources, and policy bindings.
	program, err := compileRecipe(activation.Definition)
	return activation, program, err
}

// Status returns the current recipe lifecycle state and whether it was published.
func Status(ctx context.Context, store artifact.Reader, recipeID artifact.ID) (recipe.Status, bool, error) {
	if _, ok, err := artifact.ResolveAlias(ctx, store, statusAlias(recipeID)); err != nil || !ok {
		return "", false, err
	}
	event, err := currentEvent(ctx, store, recipeID)
	if err != nil {
		return "", false, err
	}
	return event.To, true, nil
}

// Eligibility is what a recipe's own lifecycle record says of using it: the
// state its current event leaves it in and, when that event cites a decision
// that refused the recipe, the decision's reason. Which recipe a model has
// selected is the active alias's to say and no part of this, so activating
// one recipe changes no other recipe's eligibility: a recipe retired on
// failed proof stays refused until an accepted decision over fresh proof
// activates it again, and a recipe that only lost its slot to another's
// activation was refused by nothing.
type Eligibility struct {
	Status    recipe.Status
	Published bool
	Refusal   string
}

// RecipeEligibility reads recipeID's eligibility from its current lifecycle
// event and the decisions the event cites.
func RecipeEligibility(ctx context.Context, store artifact.Reader, recipeID artifact.ID) (Eligibility, error) {
	if _, ok, err := artifact.ResolveAlias(ctx, store, statusAlias(recipeID)); err != nil || !ok {
		return Eligibility{}, err
	}
	event, err := currentEvent(ctx, store, recipeID)
	if err != nil {
		return Eligibility{}, err
	}
	decisions, err := loadDecisions(ctx, store, event.Evidence)
	if err != nil {
		return Eligibility{}, err
	}
	return Eligibility{Status: event.To, Published: true, Refusal: refusal(decisions, recipeID)}, nil
}

// refusal returns the reason of the decision among decisions that refused
// subject, or nothing.
func refusal(decisions []recipe.Decision, subject artifact.ID) string {
	for _, decision := range decisions {
		if decision.Subject == subject && decision.Outcome == recipe.DecisionRefused {
			return decision.Reason
		}
	}
	return ""
}

func currentEvent(ctx context.Context, store artifact.Reader, recipeID artifact.ID) (recipe.LifecycleEvent, error) {
	eventID, ok, err := artifact.ResolveAlias(ctx, store, statusAlias(recipeID))
	if err != nil {
		return recipe.LifecycleEvent{}, err
	}
	if !ok {
		return recipe.LifecycleEvent{}, errors.New("model recipe: lifecycle status is absent")
	}
	event, ok, err := recipe.ReadLifecycleEvent(ctx, store, eventID)
	if err != nil {
		return recipe.LifecycleEvent{}, err
	}
	if !ok {
		return recipe.LifecycleEvent{}, errors.New("model recipe: lifecycle content is absent or incompatible")
	}
	return event, nil
}

func findDecision(
	ctx context.Context,
	store artifact.Reader,
	subject artifact.ID,
	outcome recipe.DecisionOutcome,
	evidence []artifact.ID,
	pending []artifact.Content,
) (recipe.Decision, bool, error) {
	pendingByID := make(map[artifact.ID]artifact.Content, len(pending))
	for _, content := range pending {
		pendingByID[content.Descriptor.ID] = content
	}
	for _, id := range evidence {
		if content, ok := pendingByID[id]; ok {
			if content.Descriptor.MediaType != recipe.DecisionMediaType || content.Descriptor.Schema != recipe.DecisionSchema {
				continue
			}
			decision, err := recipe.ParseDecision(content.Data)
			if err != nil {
				return recipe.Decision{}, false, err
			}
			if decision.ID != id {
				return recipe.Decision{}, false, errors.New("model recipe: pending decision identity mismatch")
			}
			if decision.Subject == subject && decision.Outcome == outcome {
				return decision, true, nil
			}
			continue
		}
		content, ok, err := artifact.ReadContent(ctx, store, id)
		if err != nil {
			return recipe.Decision{}, false, err
		}
		if !ok || content.Descriptor.MediaType != recipe.DecisionMediaType ||
			content.Descriptor.Schema != recipe.DecisionSchema {
			continue
		}
		decision, err := recipe.ParseDecision(content.Data)
		if err != nil {
			return recipe.Decision{}, false, err
		}
		if decision.Subject == subject && decision.Outcome == outcome {
			return decision, true, nil
		}
	}
	return recipe.Decision{}, false, nil
}

func loadDecisions(ctx context.Context, store artifact.Reader, ids []artifact.ID) ([]recipe.Decision, error) {
	decisions := make([]recipe.Decision, 0)
	collect := func(content artifact.Content, id artifact.ID) error {
		if content.Descriptor.MediaType != recipe.DecisionMediaType ||
			content.Descriptor.Schema != recipe.DecisionSchema {
			return nil
		}
		decision, err := recipe.ParseDecision(content.Data)
		if err != nil {
			return err
		}
		if decision.ID != id {
			return errors.New("model recipe: decision identity mismatch")
		}
		decisions = append(decisions, decision)
		return nil
	}
	// Evidence lists mix decisions with runs and identity-only facts, so
	// absence is tolerated; with a presence-capable store the whole list
	// resolves in one acquisition plus one batched read.
	if presence, batched := store.(artifact.ContentPresence); batched {
		present, err := presence.PresentContents(ctx, ids)
		if err != nil {
			return nil, err
		}
		if err := artifact.ReadContents(ctx, store, present, func(content artifact.Content) error {
			return collect(content, content.Descriptor.ID)
		}); err != nil {
			return nil, err
		}
		return decisions, nil
	}
	for _, id := range ids {
		content, ok, err := artifact.ReadContent(ctx, store, id)
		if err != nil {
			return nil, err
		}
		if !ok {
			continue
		}
		if err := collect(content, id); err != nil {
			return nil, err
		}
	}
	return decisions, nil
}

func statusAlias(recipeID artifact.ID) string {
	return "recipe.status." + recipeID.String()
}

// activeAliasPrefix opens every activation alias; ParseActiveAlias inverts it.
const activeAliasPrefix = "recipe.active."

func activeAlias(modelID artifact.ID, task recipe.Task) string {
	return activeAliasPrefix + string(task) + "." + modelID.String()
}

// ActiveAliasPrefix opens every activation alias of one task; ParseActiveAlias
// inverts the names it opens.
func ActiveAliasPrefix(task recipe.Task) string {
	return activeAliasPrefix + string(task) + "."
}
