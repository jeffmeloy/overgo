package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/latentimage"
	"overgo/internal/overgodb"
	"overgo/internal/pilot"
	"overgo/internal/processcontrol"
)

func replayPilotImages(store *overgodb.Store, drawn pilot.PilotDraws, judge evaluation.MediaRuntime) judgedRuntime {
	files := make(map[string]boundMedia, len(drawn.Draws))
	for _, d := range drawn.Draws {
		if d.Failure == "" {
			files["run:"+d.Run.DigestHex()] = boundMedia{input: evaluation.MediaInput{Content: d.Image, Producer: d.Run, Request: d.Request}}
		}
	}
	return judgedRuntime{projectionRuntime: projectionRuntime{identity: judge, mediaFiles: &mediaFiles{files: files}}, store: store}
}

func pilotReplayer(store *overgodb.Store) func(pilot.PilotDraws, evaluation.MediaRuntime) evaluation.Runtime {
	return func(draws pilot.PilotDraws, judge evaluation.MediaRuntime) evaluation.Runtime {
		return replayPilotImages(store, draws, judge)
	}
}

func (o pilotOptions) judgePilotImages(ctx context.Context, store *overgodb.Store, roots dataroot.Roots, q pilot.QualifiedRelease, build string, drawn pilot.PilotDraws, judged pilot.PilotJudgments, native *latentimage.ConditioningEncoder, comparison *pilot.PilotComparison) (err error) {
	replay := replayPilotImages(store, drawn, judged.Judge)
	if o.search != "" {
		search, err := q.SearchPilots(ctx, store, roots, build, replay, drawn, judged, native.CheckRows)
		if err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(search)
	}
	read, err := readAnswerer(ctx, store, o.judge)
	if err != nil {
		return err
	}
	ordinal := device.DefaultOrdinal()
	value := manifest{Repository: roots.Store, Device: ordinal, CodeCommit: build}
	runtime := lazyProjection(ctx, store, value.Repository, o.judge, o.projector, "", ordinal, read)
	defer func() { err = errors.Join(err, runtime.projected.Close()) }()
	judge := judgedRuntime{projectionRuntime: runtime, store: store}
	judge.files = replay.files
	session, err := judgeSession(store, store, value, read, runtime, processReading())
	if err != nil {
		return err
	}
	card, err := driver.CardTurnOf(ordinal)
	if err != nil {
		return err
	}
	// A completed judgment skips the turn entirely. Reuse the loaded
	// judge until another process is waiting for the card.
	meter := func(ctx context.Context, run func() error) (time.Duration, uint64, error) {
		if err := ctx.Err(); err != nil {
			return 0, 0, err
		}
		give, err := processcontrol.TakeCard(card, 0, processcontrol.CommandPurpose(), os.Stderr)
		if err != nil {
			return 0, 0, err
		}
		began := time.Now()
		err = run()
		// A fully cached suite never opens the model. The two allocations
		// can peak at different instants, so report their sum as a bound.
		var peak uint64
		if loaded, ok := runtime.projected.opened.(projectedModel); ok {
			language, languageErr := loaded.runner.DeviceMemoryStats()
			vision, visionErr := loaded.vision.DeviceMemoryStats(false)
			peak = language.PeakBytes + vision.PeakBytes
			err = errors.Join(err, languageErr, visionErr)
		}
		err = errors.Join(err, give())
		_, releaseErr := giveTheCardToAWaiter(ctx, func(context.Context) (int, error) {
			return 1, runtime.projected.Close()
		})
		err = errors.Join(err, releaseErr)
		elapsed := time.Since(began)
		fmt.Fprintf(os.Stderr, "pilot judgment, device %s, error %v\n", elapsed, err)
		return elapsed, peak, err
	}
	if o.judgeWeights != "" {
		preview := func(ctx context.Context, pic pilot.PilotPicture) (artifact.Content, uint64, time.Duration, error) {
			if err := runtime.projected.Close(); err != nil {
				return artifact.Content{}, 0, 0, err
			}
			give, err := processcontrol.TakeCard(card, 0, processcontrol.CommandPurpose(), os.Stderr)
			if err != nil {
				return artifact.Content{}, 0, 0, err
			}
			began := time.Now()
			driver.ResetStagePeakBytes()
			out, err := o.weightPreview(ctx, store, pic.Request, latentimage.DepthPreview)
			peak := driver.StagePeakBytes()
			err = errors.Join(err, processcontrol.TurnCount(pic.Index, pic.Total), give())
			elapsed := time.Since(began)
			fmt.Fprintf(os.Stderr, "depth preview %d/%d, device %s, peak %d bytes, error %v\n", pic.Index, pic.Total, elapsed, peak, err)
			return out, peak, elapsed, err
		}
		outcome, err := q.JudgeWeights(ctx, session.campaign.On(judge), drawn, o.weightPackage, o.depth, preview, meter)
		if err != nil {
			return err
		}
		fmt.Fprintln(os.Stderr, outcome.Summary())
		return json.NewEncoder(os.Stdout).Encode(outcome)
	}
	if o.judgeTemplate != "" {
		report, err := q.JudgeTemplateCalibration(ctx, roots, session.campaign.On(judge), drawn, pilotReplayer(store), native.CheckRows, meter)
		if err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(report)
	}
	if o.judgeProbes != "" {
		report, err := q.JudgeProbes(ctx, roots, session.campaign.On(judge), drawn, probeSites, pilotReplayer(store), native.CheckRows, meter)
		if err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(report)
	}
	if comparison != nil {
		report, err := comparison.Judge(ctx, session.campaign.On(judge), drawn, native.CheckRows, meter)
		if err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(report)
	}
	out, err := q.JudgePilots(ctx, roots, session.campaign.On(judge), drawn, native.CheckRows, meter)
	if err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(out)
}
