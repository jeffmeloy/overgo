package pilot

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
)

type pendingDraw struct {
	stage        artifact.ID
	draw         PilotDraw
	index, total int
}

// Error identifies the first draw with no terminal outcome.
func (p *pendingDraw) Error() string {
	return fmt.Sprintf("evaluation: pilot draw %d/%d has no terminal receipt (%s)", p.index, p.total, p.stage)
}

// lostDraw reads the adjacent terminal lines of a renderer that exited
// after metering a draw but before publishing its image and full expense.
func lostDraw(log string) (pendingDraw, error) {
	var p pendingDraw
	lines := strings.Split(strings.TrimSuffix(log, "\n"), "\n")
	if len(lines) < 2 {
		return p, errors.New("evaluation: missing terminal draw log")
	}
	meter, stop := lines[len(lines)-2], lines[len(lines)-1]
	var duration, stage string
	var size int
	_, err := fmt.Sscanf(meter, "pilot image %d/%d, device %s peak %d", &p.index, &p.total, &duration, &p.draw.Peak)
	device, parse := time.ParseDuration(strings.TrimSuffix(duration, ","))
	if err != nil || parse != nil || p.index <= 1 || p.index > p.total || device <= 0 || p.draw.Peak == 0 ||
		meter != fmt.Sprintf("pilot image %d/%d, device %s, peak %d bytes, error <nil>", p.index, p.total, device, p.draw.Peak) {
		return p, errors.New("evaluation: missing measured development draw")
	}
	_, err = fmt.Sscanf(strings.TrimPrefix(stop, overgodb.ErrStaleContent.Error()+": "), "%s read 0 of %d bytes", &stage, &size)
	p.stage, parse = artifact.ParseID(strings.TrimSuffix(stage, ":"))
	if err != nil || parse != nil || p.stage.Kind() != artifact.KindEvidence || size <= 0 ||
		stop != fmt.Sprintf("%s: %s: read 0 of %d bytes", overgodb.ErrStaleContent, p.stage, size) {
		return p, errors.New("evaluation: expected terminal stale stage read")
	}
	p.draw.Device, p.draw.Wall = device, device
	p.draw.Failure = meter + "\n" + stop + "\nimage lost before publication, wall and CPU are lower bounds (only device time and peak survived)"
	return p, nil
}

// RecoverPilotDraw closes a lost development image as a failure. The log
// must name the first unfinished stage of the original build, in order.
// A newer build cannot render the missing image or replace an outcome.
func (q QualifiedRelease) RecoverPilotDraw(ctx context.Context, store artifact.Repository, log string, check projectionCheck) (PilotDraw, error) {
	p, err := lostDraw(log)
	if err != nil {
		return PilotDraw{}, err
	}
	read := func(id artifact.ID) (runrecord.StageReceipt, error) {
		body, err := artifact.RequireTypedContent(ctx, store, id)
		if err != nil {
			return runrecord.StageReceipt{}, err
		}
		return runrecord.ParseStageReceipt(body.Data)
	}
	stage, err := read(p.stage)
	if err != nil || stage.ID != p.stage || stage.Node != drawNode || stage.State != runrecord.StageRunning || stage.Recipe != q.slice.Declaration.Native.Recipe {
		return PilotDraw{}, errors.Join(err, errors.New("evaluation: wrong interrupted draw"))
	}
	source, err := artifact.RequireJSON[drawSource](ctx, store, drawInput, stage.Operation)
	if err != nil {
		return PilotDraw{}, err
	}
	projection, err := read(source.Projection)
	if err != nil || projection.Node != projectionNode || projection.ID != source.Projection {
		return PilotDraw{}, errors.Join(err, errors.New("evaluation: wrong interrupted projection"))
	}
	env, err := runrecord.RequireEnvironment(ctx, store, source.Environment)
	if err != nil {
		return PilotDraw{}, err
	}
	replayed, err := q.DrawPilots(ctx, store, source.Build, env, projection.Operation, check, nil)
	return p.closeLost(ctx, store, stage, source, replayed, err)
}

func (p pendingDraw) closeLost(ctx context.Context, store artifact.Repository, stage runrecord.StageReceipt, source drawSource, replayed PilotDraws, err error) (PilotDraw, error) {
	if p.index-2 < len(replayed.Draws) {
		prior := replayed.Draws[p.index-2]
		if prior.pilotExpense == p.draw.pilotExpense && prior.Case == source.Case && prior.Request == source.Request {
			return prior, nil
		}
	}
	var pending *pendingDraw
	if !errors.As(err, &pending) || pending.stage != p.stage || pending.index != p.index || pending.total != p.total {
		return PilotDraw{}, errors.Join(err, errors.New("evaluation: terminal log does not match the unfinished development draw"))
	}
	d := pending.draw
	d.pilotExpense = p.draw.pilotExpense
	inputs := evaluation.UniqueArtifactIDs([]artifact.ID{stage.Operation, source.Projection, source.Rows, source.Request})
	return d.finish(ctx, store, stage, source, inputs, artifact.Content{}, artifact.Content{}, errors.New(d.Failure))
}
