package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"

	"overgo/internal/artifact"
	"overgo/internal/cuda/cudnn"
	"overgo/internal/cuda/device"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/jsonfile"
	"overgo/internal/latentimage"
	"overgo/internal/mediacapability"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/representation"
	"overgo/internal/runrecord"
)

// drawProjectionProbe emits one diagnostic, with no evaluation or scorecard credit.
func drawProjectionProbe(ctx context.Context, model, path string) (err error) {
	var input struct {
		Request  latentimage.Request             `json:"request"`
		Edit     representation.ProjectionEdit   `json:"edit"`
		Transfer *latentimage.ProjectionTransfer `json:"transfer,omitempty"`
	}
	if err := jsonfile.DecodeStrict(dataroot.ReadPath(path), &input); err != nil {
		return err
	}
	if err := latentimage.Admit(input.Request); err != nil {
		return err
	}
	build, err := runrecord.ExecutableCodeCommit(".")
	if err != nil {
		return err
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	source, err := discovery.Identified(ctx, store, model, mediacapability.Catalog()[recipe.TaskImageGen].Resolve)
	if err = errors.Join(err, store.Close()); err != nil {
		return err
	}
	profile, err := latentimage.ResolveProfile(model)
	if err != nil || profile.Rotary == nil {
		return errors.Join(err, errors.New("evaluate: no rotary generator"))
	}
	env, err := processReading().forDraw(device.DefaultOrdinal(), cudnn.Version)
	if err != nil {
		return err
	}
	g, err := latentimage.LoadGenerator(ctx, model, profile, input.Request)
	if err != nil {
		return err
	}
	picture, reading, err := g.DrawProbed(ctx, input.Edit, input.Transfer)
	if err = errors.Join(err, g.Close(context.WithoutCancel(ctx))); err != nil {
		return err
	}
	image, err := latentimage.PNGContent(picture)
	if err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(struct {
		Model       artifact.ID                      `json:"model"`
		Profile     artifact.ID                      `json:"profile"`
		Build       string                           `json:"build"`
		Environment runrecord.Environment            `json:"environment"`
		Request     latentimage.Request              `json:"request"`
		Edit        representation.ProjectionEdit    `json:"edit"`
		Transfer    *latentimage.ProjectionTransfer  `json:"transfer,omitempty"`
		Reading     representation.ProjectionReading `json:"reading"`
		Image       artifact.ID                      `json:"image"`
		PNG         []byte                           `json:"png"`
	}{source.Inventory.Manifest.ID, profile.ID, build, env, input.Request, input.Edit, input.Transfer, reading, image.Descriptor.ID, image.Data})
}
