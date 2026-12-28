package main

import (
	"context"
	"errors"
	"fmt"
	"os"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/landing"
	"overgo/internal/modelcli"
	"overgo/internal/overgodb"
)

type lossyReading struct {
	evaluation.LossyInputs
	Reference, Candidate, Tokenizer artifact.ID
	Render                          string
	Tokens                          []artifact.ID
	Repeat, Change                  map[string]*inference.LossyDelta
}

func compareLossy(ctx context.Context, reference, candidate string) error {
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	inputs, err := evaluation.CheckedLossyInputs(ctx, store)
	if err = errors.Join(err, store.Close()); err != nil {
		return err
	}
	report := lossyReading{LossyInputs: inputs, Render: "verbatim/add-special/no-parse/v1", Repeat: map[string]*inference.LossyDelta{}, Change: map[string]*inference.LossyDelta{}}
	// Keep one set of host rows, never two models on the card together.
	rows := make([][]float32, len(inputs.Passages))
	read := func(path string, baseline bool) (err error) {
		runner, err := modelcli.OpenRunner(ctx, roots.Store, roots.ResolveModelPath(path), inference.OpenOptions{})
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, runner.Close()) }()
		vocab, err := runner.TokenizerID()
		if err != nil {
			return err
		}
		if baseline {
			report.Reference, report.Tokenizer = runner.ModelID(), vocab
		} else {
			if report.Tokenizer != vocab {
				return errors.New("evaluation: tokenizer differs from reference")
			}
			report.Candidate = runner.ModelID()
		}
		for i, p := range inputs.Passages {
			ids, err := runner.TokenizeText(p.Text, true, false)
			if err != nil {
				return err
			}
			digest, err := artifact.JSONID(artifact.KindEvidence, ids)
			if err != nil {
				return err
			}
			deltas := report.Change
			if baseline {
				report.Tokens = append(report.Tokens, digest)
				rows[i], err = runner.TeacherLogits(ctx, ids)
				if err != nil {
					return err
				}
				deltas = report.Repeat
			} else if digest != report.Tokens[i] {
				return fmt.Errorf("evaluation: tokens changed for %s", p.Digest)
			}
			other, err := runner.TeacherLogits(ctx, ids)
			if err != nil {
				return err
			}
			if deltas[p.Kind] == nil {
				deltas[p.Kind] = &inference.LossyDelta{}
			}
			if err := deltas[p.Kind].Observe(p.Digest, ids[1:], runner.VocabularyLen(), rows[i], other); err != nil {
				return err
			}
			if !baseline {
				rows[i] = nil
			}
		}
		return nil
	}
	if err := landing.HoldLaneTurn(ctx, "teacher-forced passage comparison", func() error {
		if err := read(reference, true); err != nil {
			return err
		}
		return read(candidate, false)
	}); err != nil {
		return err
	}
	return clioptions.WritePrettyJSON(os.Stdout, report)
}
