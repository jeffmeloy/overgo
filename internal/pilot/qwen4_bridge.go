package pilot

import (
	"context"
	"errors"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/evaluation"
)

// MatchedDonorResult binds the original matched 2B and 4B controls, their
// judge and all ten development requests before the Qwen4 experiment.
const MatchedDonorResult = "evidence:sha256:549516c4a36778224c53151d8eaf83529cad78b4ae5455c423d9437c5adb6e26"

// Keep the intermediate diagnostic fits on the host. Draw the two small
// controls from their original matrices on the same build as the new arms.
var qwen4Order = []string{"native", "matched-2b", "matched-4b", "content", "all", "weighted", "selected", "published-format", "cached-native"}

func (r TemplateCalibration) renders(name string) bool {
	return name != "weighted" && name != "selected" && (r.Bridge == nil || name != "content" && name != "all")
}

func (q QualifiedRelease) bridgeAudit(encoder artifact.ID, native PilotReading) (evaluation.BridgeAudit, error) {
	d := q.slice.Declaration
	if d.AuditReader != AuditReaderRefused || native.Arm != "native" || native.Failed != 0 || native.Failure != "" {
		return evaluation.BridgeAudit{}, errors.New("evaluation: missing native control or broken seal")
	}
	var open, sealed []string
	families := map[string]string{}
	for _, f := range d.Families {
		view, ok := f.View.Search()
		if !ok {
			sealed = append(sealed, f.Family)
			continue
		}
		open = append(open, f.Family)
		if view == composition.DevelopmentView {
			for _, id := range f.Cases {
				families[id.String()] = f.Family
			}
		}
	}
	answers := map[string]bool{}
	for _, c := range native.Cases {
		id := c.Case.String()
		if _, seen := answers[id]; seen || c.Failure != "" || c.Family == "" || families[id] != c.Family {
			return evaluation.BridgeAudit{}, errors.New("evaluation: foreign or failed native answer")
		}
		answers[id] = c.Spatial
	}
	return evaluation.Qwen4BridgeAudit(encoder, d.Native.Recipe, d.ID, open, sealed, answers, families)
}

func (q QualifiedRelease) bridgeControls(ctx context.Context, store artifact.Reader, report TemplateCalibration) (TemplateCalibration, error) {
	var zero TemplateCalibration
	if report.Parent.String() != MatchedDonorResult || report.Bridge == nil {
		return zero, errors.New("evaluation: missing matched donor witness")
	}
	parent, err := artifact.RequireJSON[TemplateResult](ctx, store, templateResult, report.Parent)
	if err != nil || parent.Search != report.Search || parent.Cap != report.Cap || parent.Overrun != 0 || parent.Cost.Failures != 0 || parent.Judged.Judge != q.native.Judge || parent.Donors == nil || len(parent.Controls) != 2 {
		return zero, errors.Join(err, errors.New("evaluation: changed matched controls"))
	}
	want, err := q.bridgeAudit(report.Bridge.Encoder, parent.Controls[0])
	if err != nil || want != *report.Bridge {
		return zero, errors.Join(err, errors.New("evaluation: changed audit policy"))
	}
	controls, err := artifact.RequireJSON[TemplateCalibration](ctx, store, templateReport, parent.Draws.Projection)
	if err != nil || controls.Requests != q.requests || controls.Search != report.Search || controls.Bridge != nil || !controls.Parent.Valid() {
		return zero, errors.Join(err, errors.New("evaluation: changed matched inputs"))
	}
	_, err = controls.rows()
	return controls, err
}

func (q QualifiedRelease) bridgeArms(ctx context.Context, store artifact.Reader, data pilotData, controls TemplateCalibration, emit func(string, [][]byte) error) (calibrationFit, error) {
	var none calibrationFit
	native, err := data.project(ctx, store, PilotArm{Name: "native"})
	if err != nil {
		return none, err
	}
	if err = emit("native", native); err != nil {
		return none, err
	}
	for _, control := range controls.Arms[1:] {
		rows, err := artifact.RequireJSON[[][]byte](ctx, store, projectionOutput, control.Rows)
		if err != nil {
			return none, err
		}
		if err = emit(control.Name, rows); err != nil {
			return none, err
		}
	}
	var projected [][]byte
	q.donorWidth = data.donor.Cost.Width
	fit, err := q.calibrateRidge(data, func(name string, rows [][]byte) error {
		if name == "published-format" {
			projected = rows
		}
		return emit(name, rows)
	})
	if err != nil {
		return fit, err
	}
	cached, err := data.cachedNative(projected)
	if err != nil {
		return fit, err
	}
	return fit, emit("cached-native", cached)
}

// bridgeScreen is development evidence only. A candidate must improve
// spatial accuracy without breaking a correct response, beat the small
// controls and retain the protected subset before spending a fresh family.
type bridgeScreen struct {
	Candidate string                   `json:"candidate"`
	Spatial   evaluation.PresetVerdict `json:"spatial"`
	Protected evaluation.PresetVerdict `json:"protected_spatial"`
	TIFA      map[string]int           `json:"tifa_correct"`
	Questions int                      `json:"questions_per_arm"`
	MayAudit  bool                     `json:"may_audit"`
}

func screenBridge(cases []SliceCase, arms []PilotReading, cost pilotCost) (bridgeScreen, error) {
	var result bridgeScreen
	if len(cases) == 0 || len(arms) != 5 {
		return result, errors.New("evaluation: missing bridge arms")
	}
	result.TIFA = map[string]int{}
	result.Questions = 2 * len(cases)
	for i, arm := range arms {
		if arm.Arm != [5]string{"native", "matched-2b", "matched-4b", "published-format", "cached-native"}[i] || len(arm.Cases) != len(cases) {
			return result, errors.New("evaluation: changed bridge arm")
		}
		result.TIFA[arm.Arm] = arm.Spatial + arm.Photo
	}
	native := arms[0]
	// Only the cached export is eligible. The bare export isolates cache effect.
	candidate := arms[len(arms)-1]
	result.Candidate = candidate.Arm
	var err error
	if result.Spatial, err = pairedPilotVerdict(cases, native, candidate, "swaps"); err != nil {
		return result, err
	}
	if result.Protected, err = pairedPilotVerdict(cases, native, candidate, "protected-spatial"); err != nil {
		return result, err
	}
	result.MayAudit = cost.Failures == 0 && result.Spatial.Wins > 0 && result.Spatial.Losses == 0 && result.Protected.Losses == 0 &&
		!slices.ContainsFunc(arms[:3], func(a PilotReading) bool { return a.Spatial >= candidate.Spatial })
	return result, nil
}
