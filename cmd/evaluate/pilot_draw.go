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
	"overgo/internal/dataroot"
	"overgo/internal/devicelibraries"
	"overgo/internal/latentimage"
	"overgo/internal/overgodb"
	"overgo/internal/pilot"
	"overgo/internal/processcontrol"
	"overgo/internal/representation"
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

var probeSites = [2]string{latentimage.RotaryTextProjection, latentimage.RotaryAttentionProjection}

// drawPilotImages keeps the native generator across compatible draws, giving
// it back at picture boundaries when another process needs the device.
func (o pilotOptions) drawPilotImages(ctx context.Context, store *overgodb.Store, roots dataroot.Roots, q pilot.QualifiedRelease, profile latentimage.Profile, build string, id artifact.ID, native, donor *latentimage.ConditioningEncoder, comparison *pilot.PilotComparison) (err error) {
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
	draw := func(ctx context.Context, inputs pilot.PilotPicture) (image artifact.Content, peak uint64, charge time.Duration, err error) {
		var request latentimage.Request
		if err = strictjson.DecodeBytes(inputs.Request, &request); err != nil {
			return image, peak, charge, err
		}
		if err = latentimage.Admit(request); err != nil {
			return image, peak, charge, err
		}
		if o.weightPanel.Valid() {
			request, err = request.ReadPictures(ctx, store)
			if err != nil {
				return image, peak, charge, err
			}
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
			g, err = latentimage.LoadGenerator(ctx, o.model, profile, request)
		} else {
			err = g.Reset(ctx, request)
		}
		if err != nil {
			return image, peak, charge, err
		}
		positive, negative := latentimage.ProjectionRows(inputs.Positive), latentimage.ProjectionRows(inputs.Negative)
		var picture latentimage.EncodedImage
		if o.weightPanel.Valid() {
			picture, err = g.DrawNative(ctx)
		} else if site, positions, source, reading := inputs.Intervention(); reading != nil {
			transfer := latentimage.ProjectionTransfer{Native: positive, Negative: negative, Donor: latentimage.ProjectionRows(source), Positions: positions}
			picture, *reading, err = g.DrawProbed(ctx, representation.ProjectionEdit{Site: site}, &transfer)
		} else {
			picture, err = g.DrawProjected(ctx, positive, negative)
		}
		if err != nil {
			return image, peak, charge, err
		}
		image, err = latentimage.PNGContent(picture)
		return image, peak, charge, err
	}
	var out pilot.PilotDraws
	if o.weightPanel.Valid() {
		out, err = q.DrawWeights(ctx, store, build, env, o.weightPanel, id, o.depth, draw)
	} else if o.drawTemplate != "" {
		out, err = q.DrawTemplateCalibration(ctx, store, roots, build, env, id, pilotReplayer(store), native.CheckRows, draw)
	} else if o.probe != "" {
		out, err = q.DrawProbes(ctx, store, roots, build, env, id, probeSites, pilotReplayer(store), native.CheckRows, draw)
	} else if comparison != nil {
		out, err = comparison.Draw(ctx, store, build, env, native.CheckRows, donor.Capture, native.Capture, draw)
	} else {
		out, err = q.DrawPilots(ctx, store, build, env, id, native.CheckRows, draw)
	}
	if err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(out)
}
