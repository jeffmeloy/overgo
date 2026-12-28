package main

import (
	"context"
	"fmt"
	"io"
	"path/filepath"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/trainingworkflow"
)

// objectiveRun is cmd/train's -objective mode: train a text model on the
// registered objective's training split, publish the trained model at Out,
// and publish the held-out verdict that binds it. A proof run re-verifies
// the recipe by training alone and publishes no verdict. Table and forecast
// objectives train through their routes.
type objectiveRun struct {
	Alias, Model, Out          string
	Recipe                     string
	Steps, Sequence            int
	Host, FreezeLexical, Proof bool
	MaxWall                    time.Duration
	// LoRA, when set, trains an adapter over the frozen model instead of the
	// model, on the host.
	LoRA *trainingworkflow.LoRA
	// Average, when positive, is the decay of a moving average of the weights
	// the run publishes as the trained model, on the host.
	Average float64
	// SaveEvery, when positive, saves a checkpoint beside Out after every that many
	// updates but the last, Keep of the newest kept, and ResumeRun names one to
	// continue from, all on the host.
	SaveEvery, Keep int
	ResumeRun       string
	// Order, when not zero, seeds the order the run reads its training records in.
	Order uint64
}

// loraFlags are the -lora flags as parsed.
type loraFlags struct {
	Rank    int
	Alpha   float64
	Targets string
	Seed    uint64
	From    string
	RSLoRA  bool
	Plus    float64
	// Quantized keeps the adapted projections of a GGUF base as the file stores them.
	Quantized bool
}

// loraRequest is the LoRA run the -lora flags ask for: none when they ask for
// none, an adapter of the given rank otherwise, or the one in the PEFT
// directory from. Alpha defaults to trainingworkflow.LoRAAlphaPerRank times the rank; targets
// are comma-separated projection names, all linear projections when empty.
func loraRequest(flags loraFlags) *trainingworkflow.LoRA {
	if flags.Rank <= 0 && flags.From == "" {
		return nil
	}
	if flags.Alpha == 0 {
		flags.Alpha = float64(flags.Rank * trainingworkflow.LoRAAlphaPerRank)
	}
	var names []string
	for name := range strings.SplitSeq(flags.Targets, ",") {
		if name = strings.TrimSpace(name); name != "" {
			names = append(names, name)
		}
	}
	if flags.From != "" {
		// A continued adapter brings its own rank, alpha, targets and scaling; whether to keep its base quantized is the run's.
		return &trainingworkflow.LoRA{From: flags.From, Quantized: flags.Quantized}
	}
	return &trainingworkflow.LoRA{Rank: flags.Rank, Alpha: flags.Alpha, Targets: names, Seed: flags.Seed, RSLoRA: flags.RSLoRA, UpRate: flags.Plus, Quantized: flags.Quantized}
}

// objectiveConflictingFlags are the flags an -objective run cannot honour,
// sorted: the objective's registered dataset and split replace the raw
// dataset and raw session inputs. A selected recipe must bind that objective.
var objectiveConflictingFlags = []string{
	"audio-manifest", "bootstrap-recipe", "dataset", "objective-scale",
	"preference-margin", "preference-mode", "preview-dataset", "reference", "resume",
}

// objectiveModeConflicts names, sorted, the flags in set that an -objective
// run cannot honour.
func objectiveModeConflicts(set map[string]bool) []string {
	var conflicts []string
	for _, name := range objectiveConflictingFlags {
		if set[name] {
			conflicts = append(conflicts, "-"+name)
		}
	}
	return conflicts
}

func runObjectiveMode(ctx context.Context, store *overgodb.Store, run objectiveRun, set map[string]bool, output io.Writer) error {
	if conflicts := objectiveModeConflicts(set); len(conflicts) != 0 {
		return fmt.Errorf("train: -objective trains on the objective's registered split and publishes a verdict; it cannot be combined with %s", strings.Join(conflicts, ", "))
	}
	if run.Model == "" || run.Out == "" || run.Steps <= 0 {
		return fmt.Errorf("train: -objective requires -model, -out and positive -steps")
	}
	var recipeID artifact.ID
	if run.Recipe != "" {
		var err error
		if recipeID, err = artifact.ParseID(run.Recipe); err != nil {
			return fmt.Errorf("training recipe: %w", err)
		}
	}
	result, err := trainingworkflow.RunTextHeldout(ctx, store, trainingworkflow.TextHeldoutRequest{
		Alias: run.Alias, Recipe: recipeID, ModelDirectory: run.Model, OutputDirectory: run.Out, Steps: run.Steps, MaximumSequence: run.Sequence,
		Host: run.Host || run.LoRA != nil || run.Average > 0 || run.SaveEvery > 0 || run.ResumeRun != "", Device: denseDevice, FreezeLexical: run.FreezeLexical, MaxProjectedWall: run.MaxWall, Progress: output,
		Proof: run.Proof, LoRA: run.LoRA, Average: run.Average,
		CheckpointEvery: run.SaveEvery, CheckpointKeep: run.Keep, Resume: run.ResumeRun, Order: run.Order,
	})
	if err != nil {
		return err
	}
	if run.Proof {
		return reportProof(output, result)
	}
	if run.LoRA != nil {
		if _, err := fmt.Fprintf(output, "LoRA adapter written to %s as a PEFT directory\n", filepath.Join(run.Out, trainingworkflow.LoRAAdapterDirectory)); err != nil {
			return err
		}
	}
	return reportJudged(ctx, store, output, result)
}

// reportProof writes what a proof run published: its session and the model it
// trained, and no verdict.
func reportProof(output io.Writer, result trainingworkflow.HeldoutResult) error {
	_, err := fmt.Fprintf(output, "training proof observation=%s trained=%s; no held-out verdict published\n", result.Observation, result.Trained)
	return err
}

// reportJudged prints the published verdict alongside retention on the recorded suites.
func reportJudged(ctx context.Context, store *overgodb.Store, output io.Writer, result trainingworkflow.HeldoutResult) error {
	if err := reportVerdict(output, result); err != nil {
		return err
	}
	return reportRetention(ctx, store, output, result.Trained)
}

func reportVerdict(output io.Writer, result trainingworkflow.HeldoutResult) error {
	gain, signs := result.Gain, result.Gain.Signs
	_, err := fmt.Fprintf(output, "held-out verdict %s passed=%t gain=%g detectable=%g cases=%d reads=%d shared=%d groups=%d wins=%d losses=%d ties=%d sign_tail=%g %s observation=%s trained=%s view=%s plan=%s baseline=%s candidate=%s base_ns=%d base_reused=%t candidate_ns=%d reference_ns=%d\n",
		result.Verdict, result.Passed, gain.Gain, gain.Detectable, gain.Cases, result.Reads, result.Shared,
		signs.Pairs, signs.Wins, signs.Losses, signs.Ties, signs.Tail, evaluation.HeldoutPower(int(signs.Pairs), int(signs.Ties)).WinDesign(),
		result.Observation, result.Trained, result.View, result.Plan, result.Baseline, result.Candidate,
		result.Passes.BaseNS, result.Passes.BaseSource.Valid(), result.Passes.CandidateNS, result.Passes.ReferenceNS)
	return err
}

// A failure to read historical evidence leaves the published verdict alone.
func reportRetention(ctx context.Context, store *overgodb.Store, output io.Writer, checkpoint artifact.ID) error {
	reading, err := trainingworkflow.ReadRetention(ctx, store, checkpoint)
	if err != nil {
		_, err = fmt.Fprintf(output, "retention checkpoint=%s unknown=%q\n", checkpoint, err)
		return err
	}
	shared := "unknown"
	if reading.Shared != nil {
		shared = fmt.Sprintf("%d/%d", *reading.Shared, reading.Selected)
	}
	var report strings.Builder
	fmt.Fprintf(&report, "retention checkpoint=%s base=%s training_overlap=%s suites=%d\n", checkpoint, reading.Base, shared, len(reading.Suites))
	for _, r := range reading.Suites {
		fmt.Fprintf(&report, "retention name=%q suite=%s protocol=%s baseline=%s candidate=%s", r.Name, r.Suite, r.Protocol, r.Baseline, r.Candidate)
		if r.Verdict.Valid() {
			fmt.Fprintf(&report, " verdict=%s", r.Verdict)
		} else {
			fmt.Fprintf(&report, " prompting=%q", r.Prompting)
		}
		if r.Lost+r.Gained+r.Tied+r.BaseOnly+r.CandidateOnly+r.Neither != 0 {
			fmt.Fprintf(&report, " paired=%d lost=%d gained=%d tied=%d base_only=%d checkpoint_only=%d missing_both=%d", r.Lost+r.Gained+r.Tied, r.Lost, r.Gained, r.Tied, r.BaseOnly, r.CandidateOnly, r.Neither)
		}
		if r.UnitLosses.Pairs == 0 {
			fmt.Fprintf(&report, " units=unknown loss_tail=unknown least_detectable_loss_rate=unknown reason=%q\n", r.Unknown)
			continue
		}
		p := r.Power
		fmt.Fprintf(&report, " units=%d loss_tail=%g units_lost=%d units_gained=%d units_tied=%d alpha=%g power=%g", r.UnitLosses.Pairs, r.UnitLosses.Tail, r.UnitLosses.Wins, r.UnitLosses.Losses, r.UnitLosses.Ties, p.Alpha, p.Power)
		if p.Wins == 0 {
			fmt.Fprintf(&report, " least_detectable_loss_rate=unknown reason=%q\n", p.Reason)
		} else {
			fmt.Fprintf(&report, " least_detectable_loss_rate=%.8g\n", 0.5+p.MDE)
		}
	}
	_, err = io.WriteString(output, report.String())
	return err
}
