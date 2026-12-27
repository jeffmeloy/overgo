package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/landing"
	"overgo/internal/modelcli"
	"overgo/internal/overgodb"
	"overgo/internal/tokenizer"
)

type lossyReading struct {
	evaluation.LossyInputs
	Reference, Candidate, Tokenizer artifact.ID
	Render                          string
	Tokens                          []artifact.ID
	Repeat, Change                  map[string]*lossyDelta
}

type lossyDelta struct {
	Positions, Agreed     int
	MeanKL, MeanNLLChange float64
	FirstDifference       *greedyDifference `json:",omitempty"`
}

type greedyDifference struct {
	Passage                    artifact.ID
	Position, Reference, Other int
	ReferenceLead              float64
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
	report := lossyReading{LossyInputs: inputs, Render: "verbatim/add-special/no-parse/v1", Repeat: map[string]*lossyDelta{}, Change: map[string]*lossyDelta{}}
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
				deltas[p.Kind] = &lossyDelta{}
			}
			if err := deltas[p.Kind].observe(p.Digest, ids[1:], runner.VocabularyLen(), rows[i], other); err != nil {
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

// Position one predicts the second token from the first. Weight each
// position equally across passages of the same kind. KL is in nats from
// the reference to the other distribution.
func (d *lossyDelta) observe(passage artifact.ID, targets []tokenizer.TokenID, width int, reference, other []float32) error {
	if width < 2 || len(targets) == 0 || len(reference) != len(other) || len(reference)%width != 0 || len(reference)/width != len(targets) {
		return errors.New("evaluation: incomplete teacher logits")
	}
	for i, id := range targets {
		a, b := reference[i*width:(i+1)*width], other[i*width:(i+1)*width]
		za, err := inference.LogNormalizer(a)
		if err != nil {
			return err
		}
		zb, err := inference.LogNormalizer(b)
		if err != nil {
			return err
		}
		if id < 0 || int(id) >= width {
			return errors.New("evaluation: invalid passage token")
		}
		nll := (float64(a[id]) - za) - (float64(b[id]) - zb)
		var kl float64
		for j, x := range a {
			if math.IsInf(float64(x), -1) {
				continue
			}
			logp := float64(x) - za
			kl += math.Exp(logp) * (logp - (float64(b[j]) - zb))
		}
		if math.IsNaN(nll) || math.IsInf(nll, 0) || math.IsNaN(kl) || math.IsInf(kl, 0) {
			return errors.New("evaluation: nonfinite passage score")
		}
		d.Positions++
		d.MeanNLLChange += (nll - d.MeanNLLChange) / float64(d.Positions)
		d.MeanKL += (kl - d.MeanKL) / float64(d.Positions)
		top := slices.Index(a, slices.Max(a))
		pick := slices.Index(b, slices.Max(b))
		if top == pick {
			d.Agreed++
		} else if d.FirstDifference == nil {
			second := math.Inf(-1)
			for j, x := range a {
				if j != top {
					second = max(second, float64(x))
				}
			}
			d.FirstDifference = &greedyDifference{passage, i + 1, top, pick, float64(a[top]) - second}
		}
	}
	return nil
}
