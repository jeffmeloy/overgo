package pilot

import (
	"context"
	"fmt"
	"reflect"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/representation"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestDevelopmentProbeBindsItsPairSitesAndRecovery exercises the actual stage and run receipts.
func TestDevelopmentProbeBindsItsPairSitesAndRecovery(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	q, req := pilotFixture(t)
	store, env := pilotStore(t, &q, req)
	p := drawPanel{recipe: q.slice.Declaration.Native.Recipe, branches: map[artifact.ID][]PilotPrompt{}}
	batch := artifact.Batch{Key: "probe-fixture"}
	put := func(kind artifact.Kind, name string) artifact.ID {
		id := testutil.ArtifactID(t, kind, name)
		batch.Artifacts = append(batch.Artifacts, artifact.Descriptor{ID: id})
		return id
	}
	p.stage = put(artifact.KindEvidence, "stage")
	p.report.Input = put(artifact.KindEvidence, "projection")
	search := put(artifact.KindEvidence, "search")
	pass := pilotPass{Draws: PilotDraws{Projection: p.report.Input, Witness: PilotDraw{Run: put(artifact.KindRun, "witness")}}}
	raw, _, _, err := media.EncodeUnitRGBPNG([]float32{0, 1, 0}, 1, 1)
	testcheck.NoError(t, err)
	image := testcheck.Must((artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: media.PNGMediaType, Schema: "test/png"}).ContentBytes(raw))(t)
	batch.Contents = append(batch.Contents, image)
	reading := PilotReading{Arm: "native"}
	for i, spatial := range []bool{true, true, false, true, false, true} {
		pair := req.Development[0]
		pair.Case = put(artifact.KindEvidence, fmt.Sprint("case", i))
		p.requests.Development = append(p.requests.Development, pair)
		request := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "test/request"), map[string]int{"prompt": i, "seed": i/2 + 1}))(t)
		batch.Contents = append(batch.Contents, request)
		d := PilotDraw{Arm: "native", Case: pair.Case, Seed: uint64(i/2 + 1), Run: put(artifact.KindRun, fmt.Sprint("run", i)), Request: request.Descriptor.ID, Image: image.Descriptor.ID}
		pass.Draws.Draws = append(pass.Draws.Draws, d)
		reading.Cases = append(reading.Cases, PilotVerdict{Case: d.Case, Run: d.Run, Family: fmt.Sprint("family", i/2), Spatial: spatial})
	}
	pass.Judged = PilotJudgments{Projection: p.report.Input, Arms: []PilotReading{reading}}
	p.report.Development = len(reading.Cases)
	for k, name := range []string{"native", "ridge", "shuffled-match"} {
		rows := put(artifact.KindOutput, name)
		p.report.Arms = append(p.report.Arms, projectionArm{Name: name, Rows: rows})
		for i := 0; i <= len(reading.Cases); i++ {
			p.branches[rows] = append(p.branches[rows], PilotPrompt{[]int{1, 2, 3}, []float32{-1, float32(k*10 + i), -2}})
		}
	}
	testcheck.Must(artifact.Publish(ctx, store, batch))(t)
	type panelBuilder interface {
		probePanel(context.Context, artifact.Repository, artifact.ID, pilotPass, [2]string) (drawPanel, []drawRequest, int, error)
	}
	builder, ok := any(p).(panelBuilder)
	if !ok {
		t.Fatal("no paired development probe from the frozen pass")
	}
	sites := [2]string{"text", "attention"}
	panel, requests, start, err := builder.probePanel(ctx, store, search, pass, sites)
	testcheck.NoError(t, err)
	if start != 2 || len(requests) != 2 || len(panel.report.Arms) != 5 {
		t.Fatal("did not select the first spatial miss and reverse", start)
	}
	calls := 0
	draw := func(_ context.Context, picture PilotPicture) (artifact.Content, uint64, time.Duration, error) {
		i := calls % 2
		if picture.Total != 10 || picture.Index != calls+1 || picture.Positive.Hidden[1] != float32(3+i) || picture.Negative.Hidden[1] != 0 {
			t.Fatal("changed request order or native conditioning", picture)
		}
		site, positions, donor, out := any(picture).(interface {
			Intervention() (string, []int, PilotPrompt, *representation.ProjectionReading)
		}).Intervention()
		if calls < 8 {
			if site != sites[calls/4] || !slices.Equal(positions, []int{1}) || donor.Hidden[1] != float32(3+i+10*(1+calls/2%2)) || out == nil {
				t.Fatal("changed transfer", site, positions, donor)
			}
			*out = representation.ProjectionReading{Site: site, Program: testutil.ArtifactID(t, artifact.KindProfile, site), Rows: 3, Inputs: 1, Outputs: 1, WeightBF16: []byte{0, 0}, Input: picture.Positive.Hidden, NativeOutput: picture.Positive.Hidden, DonorInput: donor.Hidden, DonorOutput: donor.Hidden, Output: donor.Hidden}
		} else if out != nil {
			t.Fatal("recovery still carries the edit")
		}
		calls++
		return image, 2, time.Nanosecond, nil
	}
	drawn := testcheck.Must(panel.render(ctx, store, planTestCommit, env, requests, draw))(t)
	replay := testcheck.Must(panel.render(ctx, store, planTestCommit, env, requests, nil))(t)
	if calls != 10 || !reflect.DeepEqual(drawn, replay) || len(drawn.Draws) != 10 || drawn.Projection != search {
		t.Fatal("probe was rerun or changed", calls, drawn)
	}
	for i, d := range drawn.Draws {
		run := testcheck.Must(runrecord.RequireExactRun(ctx, store, d.Run))(t)
		if d.Case != reading.Cases[start+i%2].Case || d.Image != image.Descriptor.ID || d.Failure != "" || len(run.Outputs) != map[bool]int{true: 3, false: 2}[i < 8] || slices.Contains(run.Inputs, p.stage) {
			t.Fatal("probe lost its operands or polluted the original search", i, d)
		}
	}
	probe := ProbeResult{Draws: drawn, Native: pass.Draws.Draws[start : start+2]}
	operands := testcheck.Must(probe.nativeOperands(ctx, store, sites[1]))(t)
	if len(operands) != 2 || !slices.Equal(operands[0].Input, []float32{-1, 3, -2}) || !slices.Equal(operands[1].Input, []float32{-1, 4, -2}) ||
		operands[0].Output != nil || operands[0].DonorInput != nil || operands[0].DonorOutput != nil || operands[0].NativeOutput != nil {
		t.Fatal("weight fit mixed in donor data or repeated a native input")
	}
	probe.Draws.Draws = slices.Clone(drawn.Draws)
	probe.Draws.Draws[6].Reading = drawn.Draws[7].Reading
	if _, err := probe.nativeOperands(ctx, store, sites[1]); err == nil {
		t.Fatal("accepted different native operands from the shuffled control")
	}
	requests[1].witness = testutil.ArtifactID(t, artifact.KindOutput, "other native image")
	if _, err := panel.render(ctx, store, planTestCommit, env, requests, nil); err == nil {
		t.Fatal("accepted a different recovery PNG")
	}
	for _, bad := range [][2]int{{1, -1}, {1, 0}, {1, 3}, {2, 1}} {
		broken := p
		broken.requests.Development = slices.Clone(p.requests.Development)
		pair := &broken.requests.Development[start]
		pair.Pairs = slices.Clone(pair.Pairs)
		pair.Pairs[1] = bad
		check := any(broken).(panelBuilder)
		if _, _, _, err := check.probePanel(ctx, store, search, pass, sites); err == nil {
			t.Fatal("accepted invalid aligned position", bad)
		}
	}
	reading.Cases[2].Case = req.Fit[0].Case
	if _, _, _, err := builder.probePanel(ctx, store, search, pass, sites); err == nil {
		t.Fatal("accepted a fit case in the development pair")
	}
}

// Intervention returns the selected rows, source and destination for an instrumented draw.
func (p PilotPicture) Intervention() (string, []int, PilotPrompt, *representation.ProjectionReading) {
	if v := p.probe; v != nil {
		return v.site, slices.Clone(v.positions), v.donor, &v.reading
	}
	return "", nil, PilotPrompt{}, nil
}
