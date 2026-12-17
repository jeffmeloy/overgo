package evaluation

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
)

// PilotCalibration records the development decision before an audit can spend a family.
type PilotCalibration struct {
	Receipt    artifact.ID `json:"receipt,omitzero"`
	Build      string      `json:"build"`
	Release    artifact.ID `json:"release"`
	Handoff    artifact.ID `json:"handoff"`
	Baseline   artifact.ID `json:"baseline"`
	Requests   artifact.ID `json:"requests"`
	Projection artifact.ID `json:"projection"`
	Search     artifact.ID `json:"search"`
	Profile    artifact.ID `json:"profile"`
	Fallback   artifact.ID `json:"fallback"`
	Matched    []string    `json:"verified_matrices"`
	Rows       int         `json:"positions_per_arm"`
	Decision   string      `json:"decision"`
}

var calibrationContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/pilot-calibration/v1"}

// checkProjections applies each explicit map from the qualified captures.
// Hash the entire ordered package, including the negative prompt and template rows.
func (data pilotData) checkProjections(ctx context.Context, store artifact.Reader, report PilotConditioning) ([]string, error) {
	if data.report.Input != report.Pool || len(data.report.Pool) != len(report.Arms) || len(report.Arms) == 0 {
		return nil, errors.New("evaluation: different calibration pool")
	}
	var matched []string
	for i, arm := range data.report.Pool {
		row := report.Arms[i]
		if row.Name != arm.Name || row.Failure != arm.Failure {
			return nil, errors.New("evaluation: changed calibration arm")
		}
		if arm.Failure != "" {
			continue
		}
		matrices, err := data.project(ctx, store, arm)
		if err != nil {
			return nil, err
		}
		content, err := artifact.JSONContent(projectionOutput, matrices)
		if err != nil || content.Descriptor.ID != row.Rows {
			return nil, errors.Join(err, fmt.Errorf("evaluation: explicit %s differs from the rendered matrices", arm.Name))
		}
		matched = append(matched, arm.Name)
	}
	return matched, nil
}

// CalibratePilots replays selection on qualified development inputs only.
// A surviving bridge must undergo separate packaging before spending an audit.
func (q QualifiedRelease) CalibratePilots(ctx context.Context, store artifact.Repository, roots dataroot.Roots, build string, receipt artifact.ID, replay pilotReplay, check projectionCheck) (PilotCalibration, error) {
	var result PilotCalibration
	p, pass, search, err := q.openSearch(ctx, store, roots, receipt, replay, check)
	if err != nil {
		return result, err
	}
	if build == "" || q.binding.Slice != search.Slice || q.binding.Kernels != q.slice.Declaration.Kernels || p.report.Requests != q.requests ||
		search.Fixed.Arm != "native" || search.Fixed != search.Combined || search.Fixed.Through != len(p.pool.Pool) {
		return result, errors.New("evaluation: different development inputs or candidate still needs packaging")
	}
	data, err := q.completedPool(ctx, store, p.pool.Input)
	if err != nil {
		return result, err
	}
	matched, err := data.checkProjections(ctx, store, p.report)
	if err != nil {
		return result, err
	}
	profile, err := q.binding.SealFallback(q.Handoff.Receipt, q.baseline, receipt, search.Pass, search.Cap, search.Fixed.Device, search.Fitness)
	if err != nil {
		return result, err
	}
	result = PilotCalibration{
		Build: build, Release: q.Handoff.Release, Handoff: q.Handoff.Receipt, Baseline: q.baseline, Requests: q.requests, Projection: pass.Draws.Projection,
		Search: receipt, Profile: profile.Descriptor.ID, Fallback: q.binding.Generator, Matched: matched, Rows: p.report.Positions,
		Decision: "no qualifying development bridge, retain native and keep audit sealed",
	}
	content, err := artifact.JSONContent(calibrationContract, result)
	if err != nil {
		return result, err
	}
	result.Receipt = content.Descriptor.ID
	edges := artifact.DependencyLineage(result.Profile, q.baseline, receipt, search.Pass)
	edges = append(edges, artifact.DependencyLineage(result.Receipt, result.Profile, result.Handoff, result.Requests, p.stage)...)
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/pilot-calibration/" + result.Receipt.String(), Contents: []artifact.Content{profile, content}, Lineage: edges})
	return result, err
}
