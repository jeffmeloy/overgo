package latentvideo

import (
	"bytes"
	"context"
	"errors"
	"image"
	"io"
	"os"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/safetensors"
)

// A completed pass survives a later failure. The request owns its working
// files, the repository owns only complete, content-addressed copies.
type ref2vaRetry struct {
	store     artifact.Repository
	execution string
	selection artifact.ID
}

type ref2vaStage struct {
	Name, Execution string
	Selection       artifact.ID
	Model           string
	Canvas          image.Point
	Frames, Steps   int
	Seed            int64
	Denoise         float64
	Sigmas          []float32
	Drift           *[2][fl2vaChannels]float32
	Driving         string
	Inputs          []artifact.ID
}

var ref2vaCheckpoint = artifact.DocumentContract{
	Kind: artifact.KindCheckpoint, MediaType: "application/vnd.overgo.h3-latent", Schema: "overgo/h3-latent/v1",
}

// Bind conditions by the exact states, tags and reference tensors the
// transformer reads. Both passes read the previous tail, including its
// refined opening and sound. An upscale only reads the first clip.
func (r ref2vaRetry) latent(ctx context.Context, name, output string, pass Ref2VASample, tail string, run func(context.Context) error) error {
	if err := context.Cause(ctx); err != nil {
		return err
	}
	if r.store == nil || r.execution == "" || !r.selection.Valid() {
		return ref2vaPart(ctx, name, run)
	}
	k := ref2vaStage{Name: name, Execution: r.execution, Selection: r.selection, Canvas: image.Pt(pass.Width, pass.Height), Frames: pass.Frames,
		Steps: pass.Steps, Seed: pass.Seed, Denoise: pass.Denoise, Sigmas: pass.Sigmas, Drift: pass.Drift, Model: Ref2VA().Transformer}
	if name == "upscale" {
		k.Model = refUpscalerDigest
	}
	if pass.DrivingAudio != nil {
		k.Driving = media.SamplesSHA256(pass.DrivingAudio)
	}
	for _, path := range []string{pass.Condition, pass.Start, tail} {
		if path != "" {
			id, err := artifact.IdentifyFile(artifact.KindFile, path)
			if err != nil {
				return err
			}
			k.Inputs = append(k.Inputs, id)
		}
	}
	key, err := artifact.JSONID(artifact.KindProfile, k)
	if err != nil {
		return err
	}
	alias := "latentvideo/h3/" + key.DigestHex()
	id, hit, err := artifact.ResolveAlias(ctx, r.store, alias)
	if err != nil {
		return err
	}
	if hit {
		return ref2vaPart(ctx, "reuse "+name, func(ctx context.Context) error {
			content, err := artifact.RequireTypedContent(ctx, r.store, id)
			if err != nil {
				return err
			}
			raw, ok := bytes.CutPrefix(content.Data, []byte(alias))
			if !ok || len(raw) == 0 || content.Descriptor.Schema != ref2vaCheckpoint.Schema || content.Descriptor.MediaType != ref2vaCheckpoint.MediaType || id.Kind() != ref2vaCheckpoint.Kind {
				return errors.New("Ref2VA: checkpoint does not match the requested stage")
			}
			if err := context.Cause(ctx); err != nil {
				return err
			}
			f, err := os.OpenFile(output, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
			if err != nil {
				return err
			}
			_, err = f.Write(raw)
			return errors.Join(err, f.Close(), context.Cause(ctx))
		})
	}
	return ref2vaPart(ctx, name, func(ctx context.Context) error {
		if err := run(ctx); err != nil {
			return err
		}
		if err := context.Cause(ctx); err != nil {
			return err
		}
		info, err := os.Stat(output)
		if err != nil {
			return err
		}
		if info.Size() > artifact.MaxContentBytes-int64(len(alias)) {
			return nil
		}
		// Check the file index and payload bounds before publishing. The
		// store verifies the entire document digest on every later read.
		clip, err := safetensors.OpenFile(output)
		if err != nil {
			return err
		}
		if err := clip.Close(); err != nil {
			return err
		}
		f, err := os.Open(output)
		if err != nil {
			return err
		}
		data := make([]byte, int(info.Size())+len(alias))
		copy(data, alias)
		_, err = io.ReadFull(f, data[len(alias):])
		if err = errors.Join(err, f.Close()); err != nil {
			return err
		}
		content, err := ref2vaCheckpoint.OwnedContentBytes(data)
		if err != nil {
			return err
		}
		_, err = artifact.Publish(ctx, r.store, artifact.Batch{Key: alias, Contents: []artifact.Content{content}, Aliases: []artifact.AliasBinding{artifact.AliasMove(alias, content.Descriptor.ID, artifact.ID{})}})
		return err
	})
}
