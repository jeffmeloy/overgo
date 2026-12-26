package evaluation

import (
	"cmp"
	"errors"
	"slices"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/sequencescore"
	"overgo/internal/trainingprogram"
)

const (
	preferenceTargetPlanMedia    = "application/vnd.overgo.preference-target-plan+json"
	preferenceTargetPlanSchema   = "overgo/preference-target-plan/v1"
	preferenceTargetReportMedia  = "application/vnd.overgo.preference-target-report+json"
	preferenceTargetReportSchema = "overgo/preference-target-report/v1"

	preferenceAccuracyMetric = "chosen-vs-rejected-accuracy"
	preferenceLossMetric     = "dpo-loss"
	preferenceMarginMetric   = "policy-reference-margin"
)

// preferenceTargetSuite declares the preference policy scored on the held-out view.
type preferenceTargetSuite struct {
	Policy trainingprogram.PreferencePolicy `json:"policy"`
}

// preferenceAuthorities are what a held-out preference plan, paired or unpaired, is judged under: its view, its
// objective and its held-out membership, in its document in that order.
type preferenceAuthorities struct {
	View      artifact.ID `json:"view"`
	Objective artifact.ID `json:"objective"`
	Heldout   artifact.ID `json:"heldout"`
}

// lineage is what a plan under these authorities depends on: them and its reference.
func (authorities preferenceAuthorities) lineage(reference artifact.ID) []artifact.ID {
	return []artifact.ID{authorities.View, authorities.Objective, authorities.Heldout, reference}
}

// preferenceTargetPlan binds a DPO objective, its held-out view, the policy, and held-out record ids.
type preferenceTargetPlan struct {
	ID      artifact.ID `json:"-"`
	Version uint16      `json:"version"`
	preferenceAuthorities
	Signature recipecontract.ModalitySignature `json:"signature"`
	Policy    trainingprogram.PreferencePolicy `json:"policy"`
	Records   []string                         `json:"records"`
}

// preferenceTargetObservation carries one record's policy and reference scores for chosen and rejected responses.
type preferenceTargetObservation struct {
	Record            string              `json:"record"`
	PolicyChosen      sequencescore.Score `json:"policy_chosen"`
	PolicyRejected    sequencescore.Score `json:"policy_rejected"`
	ReferenceChosen   sequencescore.Score `json:"reference_chosen"`
	ReferenceRejected sequencescore.Score `json:"reference_rejected"`
}

// preferenceRecordResult adds policy, reference, and relative log-probability margins, chosen win, and DPO loss to an observation.
type preferenceRecordResult struct {
	preferenceTargetObservation
	PolicyMargin    float64 `json:"policy_margin"`
	ReferenceMargin float64 `json:"reference_margin"`
	RelativeMargin  float64 `json:"relative_margin"`
	Chosen          bool    `json:"chosen"`
	Loss            float64 `json:"loss"`
}

// preferenceTargetReport holds per-record preference results and mean accuracy, DPO loss, and relative margin.
type preferenceTargetReport struct {
	ID      artifact.ID              `json:"-"`
	Version uint16                   `json:"version"`
	Plan    artifact.ID              `json:"plan"`
	Records []preferenceRecordResult `json:"records"`
	Metrics []runrecord.Metric       `json:"metrics"`
}

var (
	preferenceTargetPlanCodec = sync.OnceValue(func() artifact.DocumentCodec[preferenceTargetPlan] {
		return artifact.JSONDocumentCodec(
			"preference target plan", artifact.KindProfile, preferenceTargetPlanMedia, preferenceTargetPlanSchema,
			canonicalizePreferenceTargetPlan, func(value preferenceTargetPlan) artifact.ID { return value.ID },
			func(value *preferenceTargetPlan, id artifact.ID) { value.ID = id },
		)
	})
	preferenceTargetReportCodec = sync.OnceValue(func() artifact.DocumentCodec[preferenceTargetReport] {
		return artifact.JSONDocumentCodec(
			"preference target report", artifact.KindEvaluation, preferenceTargetReportMedia, preferenceTargetReportSchema,
			canonicalizePreferenceTargetReport, func(value preferenceTargetReport) artifact.ID { return value.ID },
			func(value *preferenceTargetReport, id artifact.ID) { value.ID = id },
		)
	})
)

// compilePreferenceTargetPlan binds preference evaluation authorities.
func compilePreferenceTargetPlan(
	objective trainingprogram.ObjectiveDocument,
	view SFTEvaluationView,
	suite preferenceTargetSuite,
) (preferenceTargetPlan, error) {
	if _, err := objective.Content(); err != nil {
		return preferenceTargetPlan{}, err
	}
	if _, err := view.Content(); err != nil {
		return preferenceTargetPlan{}, err
	}
	if objective.Kind != trainingprogram.ObjectiveDPO || objective.ID != view.Objective || suite.Policy.Validate() != nil {
		return preferenceTargetPlan{}, errors.New("evaluation: preference authority differs from DPO objective")
	}
	records := make([]string, len(view.Records))
	for index, record := range view.Records {
		records[index] = record.ID
	}
	return preferenceTargetPlanCodec().NewInitial(preferenceTargetPlan{
		preferenceAuthorities: preferenceAuthorities{View: view.ID, Objective: objective.ID, Heldout: view.HeldoutMembership},
		Signature:             view.Signature.Clone(), Policy: suite.Policy, Records: records,
	})
}

// Batch stages the plan with lineage to its view, objective, held-out membership, and reference.
func (plan preferenceTargetPlan) Batch(key string) (artifact.Batch, error) {
	return preferenceTargetPlanCodec().DependentBatch(key, plan, plan.lineage(plan.Policy.Reference)...)
}

// scorePreferenceTargets evaluates preference observations against frozen authorities.
func scorePreferenceTargets(plan preferenceTargetPlan, observations []preferenceTargetObservation) (preferenceTargetReport, error) {
	if err := preferenceTargetPlanCodec().ValidateIdentity(plan); err != nil || len(observations) != len(plan.Records) {
		return preferenceTargetReport{}, errors.Join(err, errors.New("evaluation: preference observations differ from plan"))
	}
	observations = slices.Clone(observations)
	slices.SortFunc(observations, func(a, b preferenceTargetObservation) int { return cmp.Compare(a.Record, b.Record) })
	report := preferenceTargetReport{
		Version: artifact.InitialDocumentVersion, Plan: plan.ID, Records: make([]preferenceRecordResult, len(plan.Records)),
	}
	var accuracy, loss, relativeMargin float64
	for index, observation := range observations {
		if observation.Record != plan.Records[index] {
			return preferenceTargetReport{}, errors.New("evaluation: preference record differs from plan")
		}
		scores := trainingprogram.PreferenceScores{
			PolicyChosen: observation.PolicyChosen, PolicyRejected: observation.PolicyRejected,
			ReferenceChosen: observation.ReferenceChosen, ReferenceRejected: observation.ReferenceRejected,
		}
		result, err := trainingprogram.DPOLoss(scores, plan.Policy.Scale)
		if err != nil {
			return preferenceTargetReport{}, err
		}
		policyMargin := observation.PolicyChosen.LogProbability - observation.PolicyRejected.LogProbability
		referenceMargin := observation.ReferenceChosen.LogProbability - observation.ReferenceRejected.LogProbability
		chosen := policyMargin > 0
		if chosen {
			accuracy++
		}
		loss += result.Loss
		relativeMargin += policyMargin - referenceMargin
		report.Records[index] = preferenceRecordResult{
			preferenceTargetObservation: observation, PolicyMargin: policyMargin, ReferenceMargin: referenceMargin,
			RelativeMargin: policyMargin - referenceMargin, Chosen: chosen, Loss: result.Loss,
		}
	}
	count := float64(len(report.Records))
	report.Metrics = []runrecord.Metric{
		{Name: preferenceAccuracyMetric, Value: accuracy / count, Direction: runrecord.DirectionMaximize},
		{Name: preferenceLossMetric, Value: loss / count, Direction: runrecord.DirectionMinimize},
		{Name: preferenceMarginMetric, Value: relativeMargin / count, Direction: runrecord.DirectionMaximize},
	}
	return preferenceTargetReportCodec().New(report)
}

// Batch stages the report with lineage to its plan.
func (report preferenceTargetReport) Batch(key string) (artifact.Batch, error) {
	return preferenceTargetReportCodec().DependentBatch(key, report, report.Plan)
}

// CompilePreferenceHeldoutPlan is the preference held-out slice: a DPO
// objective's held-out pairs, each scored by a model as policy against the
// frozen reference the policy names, at its scale.
func CompilePreferenceHeldoutPlan(objective trainingprogram.ObjectiveDocument, view SFTEvaluationView, policy trainingprogram.PreferencePolicy) (HeldoutPlan, error) {
	plan, err := compilePreferenceTargetPlan(objective, view, preferenceTargetSuite{Policy: policy})
	if err != nil {
		return HeldoutPlan{}, err
	}
	return HeldoutPlan{id: plan.ID, view: plan.View, records: slices.Clone(view.Records), batch: plan.Batch, score: func(observations []HeldoutObservation) (HeldoutReport, error) {
		scored := make([]preferenceTargetObservation, len(observations))
		for index, observation := range observations {
			scores := observation.Preference
			scored[index] = preferenceTargetObservation{
				Record: observation.Record, PolicyChosen: scores.PolicyChosen, PolicyRejected: scores.PolicyRejected,
				ReferenceChosen: scores.ReferenceChosen, ReferenceRejected: scores.ReferenceRejected,
			}
		}
		report, err := scorePreferenceTargets(plan, scored)
		if err != nil {
			return HeldoutReport{}, err
		}
		return report.heldout(), nil
	}}, nil
}

// heldout is the report as the held-out judge reads it.
func (report preferenceTargetReport) heldout() HeldoutReport {
	records := make([]RecordScore, len(report.Records))
	for index, record := range report.Records {
		records[index] = RecordScore{Record: record.Record, Value: record.Loss}
	}
	return HeldoutReport{id: report.ID, plan: report.Plan, metrics: report.Metrics, records: records, batch: report.Batch}
}

// rescore scores the sequence scores each of report's records retains under
// plan.
func (plan preferenceTargetPlan) rescore(report preferenceTargetReport) (HeldoutReport, error) {
	observations := make([]preferenceTargetObservation, len(report.Records))
	for index, record := range report.Records {
		observations[index] = record.preferenceTargetObservation
	}
	rescored, err := scorePreferenceTargets(plan, observations)
	return rescored.heldout(), err
}

func canonicalizePreferenceTargetPlan(plan *preferenceTargetPlan) error {
	if plan == nil || plan.Version != artifact.InitialDocumentVersion || plan.View.Kind() != artifact.KindProfile ||
		plan.Objective.Kind() != artifact.KindProfile || plan.Heldout.Kind() != artifact.KindDatasetShard ||
		plan.Policy.Validate() != nil || plan.Signature.Validate() != nil || len(plan.Signature.Outputs) != 1 ||
		plan.Signature.Outputs[0] != recipecontract.ModalityText || len(plan.Records) == 0 {
		return errors.New("evaluation: invalid preference target plan")
	}
	slices.Sort(plan.Records)
	for index, record := range plan.Records {
		if record == "" || index > 0 && plan.Records[index-1] == record {
			return errors.New("evaluation: invalid preference target record")
		}
	}
	return nil
}

func canonicalizePreferenceTargetReport(report *preferenceTargetReport) error {
	if report == nil || report.Version != artifact.InitialDocumentVersion || report.Plan.Kind() != artifact.KindProfile ||
		len(report.Records) == 0 || len(report.Metrics) != 3 {
		return errors.New("evaluation: invalid preference target report")
	}
	for index, record := range report.Records {
		if record.Record == "" || index > 0 && report.Records[index-1].Record >= record.Record ||
			!checked.Finite64(record.PolicyMargin) || !checked.Finite64(record.ReferenceMargin) || !checked.Finite64(record.RelativeMargin) ||
			!checked.Finite64(record.Loss) || record.RelativeMargin != record.PolicyMargin-record.ReferenceMargin {
			return errors.New("evaluation: invalid preference target result")
		}
	}
	for index, name := range []string{preferenceAccuracyMetric, preferenceLossMetric, preferenceMarginMetric} {
		if report.Metrics[index].Name != name || !checked.Finite64(report.Metrics[index].Value) {
			return errors.New("evaluation: invalid preference target metric")
		}
	}
	if report.Metrics[0].Direction != runrecord.DirectionMaximize || report.Metrics[1].Direction != runrecord.DirectionMinimize ||
		report.Metrics[2].Direction != runrecord.DirectionMaximize {
		return errors.New("evaluation: invalid preference metric direction")
	}
	return nil
}
