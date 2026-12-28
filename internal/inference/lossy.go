package inference

import (
	"errors"
	"math"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/tokenizer"
)

// LossyDelta summarizes teacher-forced positions for one kind of passage.
type LossyDelta struct {
	Positions, Agreed     int
	MeanKL, MeanNLLChange float64
	FirstDifference       *GreedyDifference `json:",omitempty"`
}

type GreedyDifference struct {
	Passage                    artifact.ID
	Position, Reference, Other int
	ReferenceLead              float64
}

// Position one predicts the second token from the first. Weight each
// position equally across passages of the same kind. KL is in nats from
// the reference to the other distribution.
func (d *LossyDelta) Observe(passage artifact.ID, targets []tokenizer.TokenID, width int, reference, other []float32) error {
	if width < 2 || len(targets) == 0 || len(reference) != len(other) || len(reference)%width != 0 || len(reference)/width != len(targets) {
		return errors.New("evaluation: incomplete teacher logits")
	}
	for i, id := range targets {
		a, b := reference[i*width:(i+1)*width], other[i*width:(i+1)*width]
		za, err := LogNormalizer(a)
		if err != nil {
			return err
		}
		zb, err := LogNormalizer(b)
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
			d.FirstDifference = &GreedyDifference{passage, i + 1, top, pick, greedyLead(a, top)}
		}
	}
	return nil
}

func greedyLead(row []float32, top int) float64 {
	second := math.Inf(-1)
	for j, x := range row {
		if j != top {
			second = max(second, float64(x))
		}
	}
	return float64(row[top]) - second
}
