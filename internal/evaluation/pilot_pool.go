package evaluation

import (
	"context"
	"errors"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/composition"
)

// unrelatedTargets assigns whole family identities before permuting positions.
// Equal-sized and fragmented families use the same first-occurrence order.
func (rows pilotInputs) unrelatedTargets() ([]int, error) {
	ids := map[string]int{}
	groups := make([]int, len(rows.families))
	for i, name := range rows.families {
		if _, seen := ids[name]; !seen {
			ids[name] = len(ids)
		}
		groups[i] = ids[name]
	}
	return composition.UnrelatedPairing(groups)
}

func pilotAlphas() []float64 {
	return []float64{1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3}
}

// fitPool uses the fixed order already in the sealed protocol. A failed
// candidate keeps its place. None of the draws can affect the transforms.
func (p *PilotSolve) fitPool(ctx context.Context, store artifact.Repository, names []string, fit, dev pilotInputs) ([]artifact.ID, error) {
	if len(names) == 0 || len(p.Pool) != 0 {
		return nil, errors.New("evaluation: absent or already fitted pilot pool")
	}
	base, err := composition.FitThinRidge(fit.source, fit.target, nil)
	if err != nil {
		return nil, err
	}
	// Use the reference alpha grid for both ridge variants. The shuffled
	// control gets exactly the matched penalty so only the pairing differs.
	grid := pilotAlphas()
	ridge, err := dev.measure(base, base.TargetCenter, grid)
	if err != nil {
		return nil, err
	}
	p.Shuffle, err = fit.unrelatedTargets()
	if err != nil {
		return nil, err
	}
	var ids []artifact.ID
	seen := map[string]bool{}
	for i, name := range names {
		if seen[name] || (i == 0) != (name == "native") {
			return nil, errors.New("evaluation: repeated arm or misplaced native baseline")
		}
		seen[name] = true
		f, alphas := base, []float64{0}
		var arm PilotArm
		var failure error
		switch name {
		case "native":
			p.Pool = append(p.Pool, PilotArm{Name: name})
			continue
		case "donor-control":
			// No learned rotation. Project onto the supported source
			// span, copy coordinates in order and pad to the native width.
			f.Right = make([][]float64, len(base.Left))
			for j, row := range base.Left {
				f.Right[j] = make([]float64, len(base.TargetCenter))
				copy(f.Right[j], row)
			}
		case "shuffled-match":
			target := make([][]float64, len(p.Shuffle))
			for j, other := range p.Shuffle {
				target[j] = fit.target[other]
			}
			f, failure = composition.FitThinRidge(fit.source, target, nil)
			alphas = []float64{ridge.Trials[ridge.Best].Alpha}
		case "scaled-procrustes":
			f, failure = base.Procrustes()
		case "ridge":
			arm = ridge
		case "robust":
			f, failure = base.RobustRidge(fit.source, fit.target)
			alphas = grid
		default:
			return nil, errors.New("evaluation: unknown pilot arm")
		}
		if failure == nil && name != "ridge" {
			arm, failure = dev.measure(f, base.TargetCenter, alphas)
		}
		if failure != nil {
			p.Pool = append(p.Pool, PilotArm{Name: name, Failure: failure.Error()})
			continue
		}
		content, err := artifact.JSONContent(poolFactors, f)
		if err != nil {
			return nil, err
		}
		arm.Name, arm.Eligible = name, !composition.BridgeControl(name)
		arm.Factors, arm.Rank, arm.Scale = content.Descriptor.ID, len(f.Values), f.Scale
		p.Pool = append(p.Pool, arm)
		// The five real maps together exceed a store frame. Stage each
		// distinct payload under its own digest. Only the final receipt
		// publishes a pool, so an interruption exposes no partial result.
		if !slices.Contains(ids, arm.Factors) {
			if _, err := artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/pilot-map/" + arm.Factors.String(), Contents: []artifact.Content{content}}); err != nil {
				return nil, err
			}
			ids = append(ids, arm.Factors)
		}
	}
	return ids, nil
}

// checkPool binds replay to the complete ordered pool, its targets, every
// successful map and the original denominators, including per-family counts.
func (p PilotSolve) checkPool(ctx context.Context, store artifact.Reader, names []string, fit, dev pilotInputs, ids []artifact.ID) error {
	pairing, err := fit.unrelatedTargets()
	if err != nil || !slices.Equal(p.Shuffle, pairing) || len(names) != len(p.Pool) || p.Wall <= 0 || p.CPU < 0 {
		return errors.Join(err, errors.New("evaluation: stale pilot pool"))
	}
	counts := map[string]int{}
	for _, name := range dev.families {
		counts[name]++
	}
	checked := map[artifact.ID]bool{}
	for i, arm := range p.Pool {
		if names[i] != arm.Name || arm.Eligible != (i != 0 && arm.Failure == "" && !composition.BridgeControl(arm.Name)) {
			return errors.New("evaluation: changed candidate or eligibility")
		}
		if i == 0 || arm.Failure != "" {
			if arm.Factors.Valid() || len(arm.Trials)+len(arm.Families) != 0 || i == 0 && arm.Failure != "" {
				return errors.New("evaluation: spurious pilot score")
			}
			continue
		}
		if arm.Rank <= 0 || arm.Best < 0 || arm.Best >= len(arm.Trials) || len(arm.Families) != len(counts) {
			return errors.New("evaluation: missing pilot factors or selection")
		}
		for _, trial := range arm.Trials {
			if trial.Rows != len(dev.source) || trial.Score > arm.Trials[arm.Best].Score {
				return errors.New("evaluation: changed trial count or best fit")
			}
		}
		for name, n := range counts {
			if arm.Families[name].Rows != n {
				return errors.New("evaluation: changed family counts")
			}
		}
		if checked[arm.Factors] {
			continue
		}
		if len(ids) == 0 || ids[0] != arm.Factors {
			return errors.New("evaluation: missing or reordered factors")
		}
		factors, err := artifact.RequireTypedContent(ctx, store, arm.Factors)
		if err != nil {
			return err
		}
		if err := poolFactors.ValidateContent(factors, arm.Factors); err != nil {
			return err
		}
		checked[arm.Factors] = true
		ids = ids[1:]
	}
	if len(ids) != 0 {
		return errors.New("evaluation: extra factors")
	}
	return nil
}
