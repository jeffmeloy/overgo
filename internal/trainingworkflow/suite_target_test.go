package trainingworkflow

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingprogram"
)

// The suite consists of private fixture files. Only their registered digests
// assign roles. Neither the audit nor development files reach the processor.
func TestTrainingTargetRequiresDeclaredPartitionAndBudget(t *testing.T) {
	t.Parallel()
	for change, want := range map[string]string{
		"valid": "", "no declaration": "no declared partition",
		"no partition": "both partition", "no grant": "both partition",
		"relabel development": "content assignment", "relabel audit": "content assignment",
		"foreign suite": "differs from the objective", "other split": "finite confirmation",
		"wrong grant": "finite confirmation", "unlimited": "finite confirmation",
		"five groups": "5 groups", "blinded": "blinded", "spent": "exhausted",
		"closed": "stale attempt", "other command": "stale attempt",
		"no attempt": "no approved attempt", "changed at scoring": "stale attempt",
		"audit observed": "blinded", "old grant": "prior exposure",
		"changed during baseline": "stale attempt", "same candidate": "repeated confirmation",
		"changed revision": "stale attempt", "record cap": "5 groups",
	} {
		t.Run(change, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			roots, store := overgodbtest.DataRoot(t)
			derived := derivedIdentity(t, "suite-test/")
			commit := func(batch artifact.Batch) {
				t.Helper()
				testcheck.Must(artifact.CommitBatch(ctx, store, batch))(t)
			}
			dir := filepath.Join(roots.Datasets, "fixture")
			testcheck.NoError(t, os.MkdirAll(dir, 0755))
			var files []string
			counts := map[string]int{}
			// One repeated file leaves five independent promotion families.
			for i := 0; len(files) < 9; i++ {
				data := []byte(fmt.Sprintf("A private example number %d.", i))
				digest := BytesItem("file", data).Digest
				role := testcheck.Must(dataset.FamilyView(digest))(t)
				goal := 1
				if role == dataset.SliceViewComparison {
					goal = 6
				}
				if counts[role] >= goal {
					continue
				}
				add := func() {
					testcheck.NoError(t, os.WriteFile(filepath.Join(dir, fmt.Sprintf("%02d.txt", len(files))), data, 0600))
					files = append(files, digest)
					counts[role]++
				}
				add()
				if change == "five groups" && role == dataset.SliceViewComparison && counts[role] == 1 {
					add()
				}
			}
			source := testcheck.Must(dataset.RegisterDirectoryDatasetAs(ctx, store, "private", dir, ""))(t).Dataset
			parts := map[string][]dataset.Record{}
			for i, digest := range files {
				role := testcheck.Must(dataset.FamilyView(digest))(t)
				id := dataset.RecordID(source, dataset.InventoryAssetName, uint64(i))
				parts[role] = append(parts[role], dataset.Record{ID: id, Group: digest})
			}
			fit, promotion := parts[dataset.SliceViewFit], parts[dataset.SliceViewComparison]
			dev, audit := parts[dataset.SliceViewDevelopment], parts[dataset.SliceViewAudit]
			switch change {
			case "relabel development":
				dev[0].ID = promotion[0].ID
			case "relabel audit":
				audit[0].Group = fit[0].Group
			}
			paired := testcheck.Must(dataset.SplitOf(source, 0, []dataset.PartitionRecords{
				{Name: "heldout", Records: promotion}, {Name: "train", Records: fit},
			}))(t)
			commit(testcheck.Must(paired.PublicationBatch("pair", nil))(t))
			heldout, training := paired.Memberships[0], paired.Memberships[1]
			publish := func(role string, records []dataset.Record) artifact.ID {
				m := testcheck.Must(dataset.NewMembership(source, 0, role, records))(t)
				commit(artifact.Batch{Key: role, Contents: []artifact.Content{testcheck.Must(m.Content())(t)}, Lineage: []artifact.Lineage{m.Lineage()}})
				return m.ID
			}
			partition := runrecord.SplitPartition{
				Version: 1, Dataset: source, Selection: training.ID, Promotion: heldout.ID,
				Development: publish(dataset.SliceViewDevelopment, dev), Audit: publish(dataset.SliceViewAudit, audit),
				Proposer: derived(artifact.KindEvidence, "proposer"),
			}
			if change == "foreign suite" {
				partition.Dataset = derived(artifact.KindDataset, "elsewhere")
			}
			contract := artifact.DocumentContract{Kind: artifact.KindEvidence, Schema: runrecord.SplitPartitionSchema, MediaType: runrecord.SplitPartitionMediaType}
			content := testcheck.Must(contract.ContentBytes(testcheck.Must(json.Marshal(partition))(t)))(t)
			commit(artifact.Batch{Key: "partition", Contents: []artifact.Content{content}, Artifacts: []artifact.Descriptor{{ID: partition.Proposer}}})
			partition = testcheck.Must(runrecord.ParseSplitPartition(content.Data))(t)
			split, authority, issued := heldout.ID, partition.ID, uint64(2)
			switch change {
			case "other split":
				split = partition.Audit
			case "wrong grant":
				authority = partition.Proposer
			case "unlimited":
				issued = ^uint64(0)
			}
			grant := testcheck.Must(runrecord.NewBudget("confirmation", split, issued, authority))(t)
			commit(testcheck.Must(grant.Batch("grant"))(t))
			if change == "spent" || change == "blinded" || change == "old grant" || change == "audit observed" {
				consumer := partition.ID
				if change == "blinded" || change == "audit observed" {
					consumer = partition.Proposer
				}
				previous := grant
				if change == "old grant" || change == "audit observed" {
					if change == "audit observed" {
						split = partition.Audit
					}
					previous = testcheck.Must(runrecord.NewBudget("confirmation", split, 1, authority))(t)
					commit(testcheck.Must(previous.Batch("previous grant"))(t))
				}
				charge := testcheck.Must(runrecord.NewBudgetCharge(previous.ID, previous.Issued, consumer, "previous"))(t)
				commit(testcheck.Must(charge.Batch("previous"))(t))
			}
			spec := trainingprogram.ObjectiveSpec{
				Name: "fixture", Kind: trainingprogram.ObjectiveTokenPrediction, Signature: textSignature,
				Dataset: source, Split: training.ID, Processors: []artifact.ID{derived(artifact.KindProfile, "processor")},
				Loss: derived(artifact.KindProfile, "loss"), Evaluation: derived(artifact.KindProfile, "evaluation"),
				Metric: trainingprogram.MetricTokenAccuracy, Evidence: []artifact.ID{partition.ID, grant.ID},
				Authority: trainingprogram.ObjectiveDeclared,
			}
			switch change {
			case "no declaration":
				spec.Evidence = []artifact.ID{partition.Proposer}
			case "no partition":
				spec.Evidence = []artifact.ID{grant.ID}
			case "no grant":
				spec.Evidence = []artifact.ID{partition.ID}
			case "record cap":
				spec.HeldoutRecords = 5
			}
			objective := testcheck.Must(trainingprogram.NewObjective(spec))(t)
			const alias = "objective.registered.fixture"
			modelPath, model := registerObjective(t, ctx, store, roots.Models, objective, alias)
			out := filepath.Join(roots.Checkpoints, "attempt")
			args := []string{"-objective", alias, "-model", roots.Models, "-out", out, "-steps", "1", "-seq", "8", "-order-seed", "1", "-freeze-lexical", "-max-wall", "1m", "-measure=false"}
			revision := strings.Repeat("a", 40)
			ctx = atCodeRevision(ctx, revision, nil)
			const key = "fixture-suite"
			start, _ := processcontrol.ProcessStart(os.Getpid())
			attempt := testcheck.Must(runrecord.BeginTrainingAttempt(ctx, store, runrecord.TrainingAttempt{
				Target: key, Model: model, Objective: objective.ID, Approval: "fixture/attempt", OS: "linux",
				Arguments: args, Output: out, Process: os.Getpid(), ProcessStart: start, CodeCommit: revision, StartedUnixNS: 1,
			}))(t)
			if change == "closed" {
				testcheck.Must(runrecord.EndTrainingAttempt(ctx, store, key, 2))(t)
			}
			if change == "other command" {
				args = append(args, "-proof")
			}
			if change == "changed revision" {
				ctx = atCodeRevision(ctx, strings.Repeat("b", 40), nil)
			}
			if change != "no attempt" {
				ctx = handingOffTo(ctx, "OVERGO_TRAINING_TARGET", key)
			}
			ctx = WithCommand(ctx, func() RunCommand { return RunCommand{Command: RecordedCommand{Args: args}} })
			data := testcheck.Must(ObjectiveExamples(ctx, store, objective, []byte("text"), recipecontract.ModalityText,
				trainingdata.Passthrough(trainingdata.RoleInput, recipecontract.ModalityText, "utf-8"),
				func(record trainingdata.Example) (HeldoutExample, error) {
					return HeldoutExample{Target: []float64{1}}, nil
				}))(t)
			var trained, recipeID artifact.ID
			var scored int
			mayTrain := want == "" || change == "changed at scoring" || change == "same candidate"
			run := HeldoutRun{
				Alias: alias, ModelPath: modelPath, Host: true, Data: data,
				Train: func(ctx context.Context, id artifact.ID, shown []HeldoutExample) (trainingprogram.Checkpoint, error) {
					if !mayTrain || len(shown) != 1 || shown[0].Record != fit[0].ID || trained.Valid() {
						t.Fatal("unauthorized training")
					}
					checkpoint := recordedCheckpoint(t, store, model, source, training.ID)
					trained, recipeID = checkpoint.ID(), id
					if change == "changed at scoring" {
						testcheck.Must(runrecord.EndTrainingAttempt(ctx, store, key, 2))(t)
					}
					if change == "same candidate" {
						charge := testcheck.Must(runrecord.NewBudgetCharge(grant.ID, 1, partition.ID, trained.String()))(t)
						commit(testcheck.Must(charge.Batch("already confirmed"))(t))
					}
					return checkpoint, nil
				},
				Predict: func(example HeldoutExample) (HeldoutPrediction, error) {
					if !trained.Valid() {
						if change == "changed during baseline" {
							if example.Record == heldout.Records[0].ID {
								// The launcher closes from a separate handle. The training
								// process must refresh its own before it updates any weights.
								launcher := overgodbtest.Open(t, roots.Store)
								testcheck.Must(runrecord.EndTrainingAttempt(ctx, launcher, key, 2))(t)
							}
						} else if !mayTrain {
							t.Fatal("unauthorized base read")
						}
						return HeldoutPrediction{Values: []float64{0}}, nil
					}
					_, charges, err := runrecord.BudgetCharges(ctx, store, grant.ID)
					if err != nil || len(charges) != 1 || charges[0].Consumer != attempt.ID || charges[0].Purpose != trained.String() || charges[0].Amount != 1 {
						t.Fatalf("candidate read before exact charge: %v %v", charges, err)
					}
					scored++
					return HeldoutPrediction{Values: slices.Clone(example.Target)}, nil
				},
			}
			result, err := RunHeldout(ctx, store, run)
			if want != "" {
				if err == nil || !strings.Contains(err.Error(), want) || scored != 0 {
					t.Fatalf("got %v, scored %d, want refusal %q before scoring", err, scored, want)
				}
				_, charges, err := runrecord.BudgetCharges(ctx, store, grant.ID)
				testcheck.NoError(t, err)
				for _, charge := range charges {
					if charge.Consumer == attempt.ID {
						t.Fatalf("refused attempt consumed a confirmation: %+v", charge)
					}
				}
				return
			}
			testcheck.NoError(t, err)
			if !result.Passed || result.Reads != 1 || scored != len(promotion) || result.Gain.Signs.Pairs != 6 {
				t.Fatalf("target result %+v, scored %d", result, scored)
			}
			if state := testcheck.Must(modelrecipe.RecipeEligibility(ctx, store, recipeID))(t); state.Status == recipe.StatusActive {
				t.Fatal("target activated its own recipe")
			}
			if _, err := RunHeldout(ctx, store, run); err == nil || !strings.Contains(err.Error(), "repeated confirmation") {
				t.Fatalf("repeat on a grant with one unit left: %v", err)
			}
		})
	}
}
