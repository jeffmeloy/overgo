package evaluation

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
	"overgo/internal/tensorstats"
)

// Retention describes case movement. Only independent units supply signs to
// the one-sided test for loss and samples to the fixed-look power design.
// A missing result is never a tie. Without unit identities the descriptive
// case counts still stand, but neither the tail nor power is known.
type Retention struct {
	Name, Prompting                      string
	Verdict                              artifact.ID
	Suite, Protocol, Baseline, Candidate artifact.ID
	Lost, Gained, Tied                   uint64
	BaseOnly, CandidateOnly, Neither     uint64
	UnitLosses                           tensorstats.PairedBinary
	Power                                AuditPower
	Unknown                              string
}

// For a retention loss the base is the first arm, so a win for it is a
// loss for the checkpoint. Power is for a strict loss on an independent unit.
func (r *Retention) lossTest(signs tensorstats.PairedBinary) {
	r.UnitLosses = tensorstats.ExactPairedBinary(signs.Losses, signs.Wins, signs.Ties)
	if r.Verdict.Valid() {
		r.Power = HeldoutPower(int(signs.Pairs), int(signs.Ties))
	} else {
		r.Power = SignPower(int(signs.Pairs))
	}
}

// The target reports have already been rescored against the same plan.
// Preserve the verdict's direction and its grouping of continuous scores.
func (v heldoutVerdict) retention(name string, base, candidate HeldoutReport) Retention {
	r := Retention{Name: name, Verdict: v.ID, Suite: v.View, Protocol: v.Plan, Baseline: v.Baseline, Candidate: v.Candidate}
	signs := v.ReadGain(base, candidate).Signs
	for i, before := range base.records {
		delta, _ := v.Direction.Advantage(candidate.records[i].Value, before.Value)
		switch {
		case delta == 0:
			r.Tied++
		case delta < 0:
			r.Lost++
		default:
			r.Gained++
		}
	}
	r.lossTest(signs)
	return r
}

// SuiteRetention reads the newest result of each model under each complete
// comparison contract. Keep unmatched records visible, including those whose
// execution cannot be reconstructed. A display label never pairs two runs.
func SuiteRetention(ctx context.Context, store *overgodb.Store, base, trained artifact.ID) ([]Retention, error) {
	owners := map[artifact.ID]artifact.ID{}
	for _, model := range []artifact.ID{base, trained} {
		edges, err := store.Children(ctx, model)
		if err != nil {
			return nil, err
		}
		for _, edge := range edges {
			if edge.Relation == artifact.RelationDependsOn && edge.Child.Kind() == artifact.KindEvaluation {
				owners[edge.Child] = model
			}
		}
	}
	if len(owners) == 0 {
		return nil, nil
	}
	type key struct{ suite, protocol artifact.ID }
	type pair struct{ before, after runrecord.Evaluation }
	pairs := map[key]*pair{}
	var rows []Retention
	scan := newEvaluationScan(store, nil)
	err := visitEvaluations(ctx, store, 0, func(record runrecord.Evaluation) error {
		model, found := owners[record.ID]
		if !found {
			return nil
		}
		summary, _ := scan.execution(ctx, record)
		k := key{record.Dataset, summary.Comparison}
		if !summary.ExecutionKnown || !k.protocol.Valid() {
			k.protocol = record.ID // unknowns never match
		}
		p := pairs[k]
		if p == nil {
			p = &pair{}
			pairs[k] = p
			rows = append(rows, Retention{Name: summary.Suite, Prompting: summary.Prompting, Suite: k.suite, Protocol: k.protocol})
		}
		if model == base && !p.before.ID.Valid() {
			p.before = record
		}
		if model == trained && !p.after.ID.Valid() {
			p.after = record
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	for i := range rows {
		r := &rows[i]
		p := pairs[key{r.Suite, r.Protocol}]
		r.Baseline, r.Candidate = p.before.ID, p.after.ID
		switch {
		case r.Protocol.Kind() != artifact.KindProfile:
			r.Protocol, r.Unknown = artifact.ID{}, "unknown execution protocol"
		case !r.Baseline.Valid():
			r.Unknown = "missing base result under this protocol"
		case !r.Candidate.Valid():
			r.Unknown = "missing checkpoint result under this protocol"
		default:
			if err := r.compare(ctx, store, p.before, p.after, base, trained); err != nil {
				r.Unknown = err.Error()
			}
		}
	}
	return rows, ctx.Err()
}

func (r *Retention) compare(ctx context.Context, store *overgodb.Store, base, trained runrecord.Evaluation, original, model artifact.ID) error {
	outcomes := func(record runrecord.Evaluation, owner artifact.ID) (map[string]scoredAnswer, error) {
		run, err := runrecord.RequireExactModelRun(ctx, store, record.Run, owner)
		if err != nil {
			return nil, err
		}
		return scoredRunAnswers(ctx, store, record.ID, run, record.Dataset)
	}
	before, err := outcomes(base, original)
	if err != nil {
		return fmt.Errorf("base outcomes: %w", err)
	}
	after, err := outcomes(trained, model)
	if err != nil {
		return fmt.Errorf("checkpoint outcomes: %w", err)
	}
	// The comparison binds the same dataset. CaseMedia validates a bound
	// membership against its cases. Never credit its legacy group fallback.
	declared, err := CaseMedia(ctx, store, base.ID)
	if err != nil {
		return err
	}
	for _, answers := range []map[string]scoredAnswer{before, after} {
		for name := range answers {
			if _, ok := declared[name]; !ok {
				return fmt.Errorf("undeclared case %q", name)
			}
		}
	}
	var counts pairedCount
	for name, unit := range declared {
		a, left := before[name]
		b, right := after[name]
		switch {
		case left && right:
			counts.binary(unit, a.right, b.right)
		case left:
			r.BaseOnly++
		case right:
			r.CandidateOnly++
		default:
			r.Neither++
		}
	}
	r.Lost, r.Gained, r.Tied = counts.losses, counts.wins, counts.ties
	if r.Lost+r.Gained+r.Tied == 0 {
		return errors.New("no shared answers")
	}
	if !base.Units.Valid() || base.Units != trained.Units {
		return errors.New("missing or incompatible independent units")
	}
	r.lossTest(groupSigns(counts.nets))
	return nil
}
