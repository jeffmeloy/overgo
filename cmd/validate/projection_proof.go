package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

// A projection proof is the verification its activation accepted. Its
// re-acquisition runs again, at the running commit, a verification its recipe
// passed, and re-verifies the active recipe on what that run records, as a
// training run's Observer.Verify does. Two kinds ground one, each run by
// recipe verify -reverify: an exact verification names the suite it ran
// through its plan's dataset, which the committed suite's cases identify, and
// a protocol acceptance names the protocol input it sent by its sha256. A
// verification the E4B serving producer published before its cases became a
// protocol input names the native oracle they were drawn from instead.
const (
	projectionProof = "projection-proof"
	exactPlan       = "contract=exact;plan="
	protocolInput   = "fixtures/e4b_protocol/cases.json"
	protocolInputs  = "input="
	protocolOracle  = "fixtures/e4b_multimodal_golden.json"
	protocolNames   = "contract=e4b-http-modalities;oracle_sha256="
)

// projectionSuites are the committed exact projection suites, each byte for
// byte the suite an exact verification of its recipe ran, with the media its
// cases name beside it.
var projectionSuites = []string{
	"docs/verification/fixtures/qwen27/suite.json", "docs/verification/fixtures/unlimited-ocr/suite.json",
	"docs/verification/fixtures/gemma-4-12b/suite.json",
}

// groundProjection gives each projection cell, in place, the committed suite
// or protocol input that grounds a succeeded verification of its recipe, an
// exact suite before the protocol since any projection recipe runs one, and
// the projector its active recipe binds, as a judge's calibration has it. A
// projector whose bytes are absent stays unnamed, and the cell's command says
// so. Cells none of which runs a projection are grounded by no suite, and none
// is read.
func groundProjection(ctx context.Context, root string, store *overgodb.Store, cells []ModelValidation) error {
	if !slices.ContainsFunc(cells, func(cell ModelValidation) bool {
		return cell.Validation == projectionProof || cell.Validation == judgeCalibration
	}) {
		return nil
	}
	grounds := append(slices.Clone(projectionSuites), protocolInput)
	names := make([]string, len(grounds))
	for index, path := range grounds {
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(path)))
		if err != nil {
			return err
		}
		names[index] = fmt.Sprintf("%x", sha256.Sum256(data))
		if path == protocolInput {
			continue
		}
		// CompileExact identifies an exact suite's dataset by its cases.
		var suite evaluation.ExactSuite
		dataset := artifact.ID{}
		if err = json.Unmarshal(data, &suite); err == nil {
			dataset, err = artifact.JSONID(artifact.KindDataset, suite.Cases)
		}
		if err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		names[index] = dataset.String()
	}
	oracle, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(protocolOracle)))
	if err != nil {
		return err
	}
	return discovery.Remembered(ctx, store, func(memo *discovery.Memo) error {
		for index, cell := range cells {
			switch {
			case cell.Validation == judgeCalibration:
				// A judge's calibration runs on the projector its active recipe binds, as a projection proof does.
			case cell.Validation != projectionProof || !cell.Recipe.Valid():
				continue
			default:
				passed, err := passedVerifications(ctx, store, cell.Recipe)
				if err != nil {
					return err
				}
				// The protocol's cases were drawn from the oracle a verification published before names.
				passed[names[len(names)-1]] = passed[names[len(names)-1]] || passed[fmt.Sprintf("%x", sha256.Sum256(oracle))]
				if at := slices.IndexFunc(names, func(name string) bool { return passed[name] }); at >= 0 {
					cells[index].Grounding = grounds[at]
				}
				if cells[index].Grounding == "" {
					continue
				}
			}
			// A projector with no bytes on disk is no projector this machine proves with.
			switch projector, found, err := discovery.ActiveProjector(ctx, store, cell.Model, memo); {
			case errors.Is(err, discovery.ErrNoBytesOnDisk):
			case err != nil:
				return err
			case found:
				cells[index].Projector = projector
			}
		}
		return nil
	})
}

// passedVerifications names what each succeeded verification of a recipe
// ran: an exact verification its plan's dataset, a protocol acceptance its
// input's sha256, and the E4B serving producer's its oracle's.
func passedVerifications(ctx context.Context, store *overgodb.Store, recipeID artifact.ID) (map[string]bool, error) {
	edges, err := store.Children(ctx, recipeID)
	if err != nil {
		return nil, err
	}
	passed := map[string]bool{}
	for _, edge := range edges {
		if edge.Relation != artifact.RelationDependsOn || edge.Child.Kind() != artifact.KindEvidence {
			continue
		}
		content, found, err := artifact.ReadContent(ctx, store, edge.Child)
		if err != nil {
			return nil, err
		}
		if !found || content.Descriptor.MediaType != runrecord.GateMediaType || content.Descriptor.Schema != runrecord.GateSchema {
			continue
		}
		gate, err := runrecord.ParseGateResult(content.Data)
		if err != nil {
			return nil, err
		}
		if gate.Recipe != recipeID || gate.Outcome != runrecord.OutcomeSucceeded || len(gate.Steps) != 1 {
			continue
		}
		evidence := gate.Steps[0].Evidence
		if oracle, protocol := strings.CutPrefix(evidence, protocolNames); protocol {
			oracle, _, _ = strings.Cut(oracle, ";")
			passed[oracle] = true
		}
		for field := range strings.SplitSeq(evidence, ";") {
			if input, named := strings.CutPrefix(strings.TrimSpace(field), protocolInputs); named && strings.HasPrefix(evidence, "contract=protocol;") {
				passed[input] = true
			}
		}
		named, exact := strings.CutPrefix(evidence, exactPlan)
		if !exact {
			continue
		}
		named, _, _ = strings.Cut(named, ";")
		planID, err := artifact.ParseID(named)
		if err != nil {
			return nil, err
		}
		planContent, found, err := artifact.ReadContent(ctx, store, planID)
		if err != nil || !found {
			return nil, errors.Join(err, fmt.Errorf("validate: exact verification %s names absent plan %s", gate.ID, planID))
		}
		plan, err := evaluation.ParsePlan(planContent.Data)
		if err != nil {
			return nil, err
		}
		passed[plan.Dataset().String()] = true
	}
	return passed, nil
}

// projectionRun is the command that re-verifies a projection cell's active
// recipe into store, through recipe verify -reverify over its exact suite or
// its protocol input against the projector the recipe binds. It says why when
// nothing grounds the cell or an input is missing.
func projectionRun(cell ModelValidation) (args []string, err error) {
	switch {
	case cell.Grounding == "":
		return nil, errors.New("no committed exact suite or protocol input grounds a verification its recipe passed")
	case cell.Location == "" || cell.Projector == "":
		return nil, errors.New("a projection proof runs on the model's weights and the projector bytes its active recipe binds")
	}
	args = []string{"run", "./cmd/recipe", "verify", "-task", string(recipe.TaskProjection)}
	if cell.Grounding == protocolInput {
		args = append(args, "-protocol")
	}
	return append(args, "-projector", cell.Projector, "-input-file", cell.Grounding, "-reverify", cell.Location), nil
}
