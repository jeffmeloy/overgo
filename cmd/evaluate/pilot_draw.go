package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/cudnn"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/devicelibraries"
	"overgo/internal/evaluation"
	"overgo/internal/latentimage"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
)

// forDraw includes the spatial decoder's library before looking up a PNG.
// Text-only work on the same card needs no convolution library.
func (reading deviceReading) forDraw(ordinal int, decoder func() (int, error)) (runrecord.Environment, error) {
	env, err := reading.onCard(ordinal)
	if err != nil {
		return env, err
	}
	build, err := decoder()
	if err != nil || build <= 0 || env.Libraries.CuDNN != 0 && env.Libraries.CuDNN != build {
		return env, errors.Join(err, errors.New("evaluate: missing or inconsistent decoder library"))
	}
	return env.On(devicelibraries.Libraries{CuDNN: build})
}

// drawPilotImages keeps the native generator across compatible draws, giving
// it back at picture boundaries when another process needs the device.
func drawPilotImages(ctx context.Context, store *overgodb.Store, q evaluation.QualifiedRelease, model string, profile latentimage.Profile, build string, id artifact.ID, native, donor *latentimage.ConditioningEncoder, comparison *evaluation.PilotComparison) (err error) {
	ordinal := device.DefaultOrdinal()
	env, err := processReading().forDraw(ordinal, cudnn.Version)
	if err != nil {
		return err
	}
	name, err := driver.CardTurnOf(ordinal)
	if err != nil {
		return err
	}
	var g *latentimage.Generator
	closeGenerator := func(ctx context.Context) (int, error) {
		if g == nil {
			return 0, nil
		}
		current := g
		g = nil
		return 1, current.Close(context.WithoutCancel(ctx))
	}
	defer func() { _, closeErr := closeGenerator(ctx); err = errors.Join(err, closeErr) }()
	draw := func(ctx context.Context, inputs evaluation.PilotPicture) (image artifact.Content, peak uint64, charge time.Duration, err error) {
		var request latentimage.Request
		if err = strictjson.DecodeBytes(inputs.Request, &request); err != nil {
			return image, peak, charge, err
		}
		if err = latentimage.Admit(request); err != nil {
			return image, peak, charge, err
		}
		// Take the same turn as the CUDA context, so waiting contributes
		// to wall time but only actual placement and execution cost GPU time.
		give, err := processcontrol.TakeCard(name, 0, processcontrol.CommandPurpose(), os.Stderr)
		if err != nil {
			return image, peak, charge, err
		}
		began := time.Now()
		defer func() {
			if g != nil {
				var statsErr error
				peak, statsErr = g.PeakDeviceBytes()
				err = errors.Join(err, statsErr)
			}
			err = errors.Join(err, processcontrol.TurnCount(inputs.Index, inputs.Total), give())
			if err != nil || inputs.Index == inputs.Total {
				_, closeErr := closeGenerator(ctx)
				err = errors.Join(err, closeErr)
			} else if _, releaseErr := giveTheCardToAWaiter(ctx, closeGenerator); releaseErr != nil {
				err = releaseErr
			}
			charge = time.Since(began)
			fmt.Fprintf(os.Stderr, "pilot image %d/%d, device %s, peak %d bytes, error %v\n", inputs.Index, inputs.Total, charge, peak, err)
		}()
		if g == nil {
			g, err = latentimage.LoadGenerator(ctx, model, profile, request)
		} else {
			err = g.Reset(ctx, request)
		}
		if err != nil {
			return image, peak, charge, err
		}
		picture, err := g.DrawProjected(ctx, latentimage.ProjectionRows(inputs.Positive), latentimage.ProjectionRows(inputs.Negative))
		if err != nil {
			return image, peak, charge, err
		}
		image, err = latentimage.PNGContent(picture)
		return image, peak, charge, err
	}
	var out evaluation.PilotDraws
	if comparison != nil {
		out, err = comparison.Draw(ctx, store, build, env, native.CheckRows, donor.Capture, native.Capture, draw)
	} else {
		out, err = q.DrawPilots(ctx, store, build, env, id, native.CheckRows, draw)
	}
	if err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(out)
}
