package main

import (
	"context"
	"errors"
	"os"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
)

// The user can supply the new file through Studio's existing Stem or Guides.
// Never overwrite the recording or select a presenter on the user's behalf.
func writeVocalGuide(ctx context.Context, model, input, output string) error {
	data, err := artifact.ReadContentFile(input)
	if err != nil {
		return err
	}
	mix, _, err := media.DecodeAudio(ctx, data, 2*modelrecipe.VocalWindow)
	if err != nil {
		return err
	}
	guide, err := mediacapability.SeparateVocal(ctx, model, mix)
	if err != nil {
		return err
	}
	wav, err := media.EncodeWAVPCM16(guide.Samples, modelrecipe.VocalRate)
	if err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	f, err := os.OpenFile(output, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	_, err = f.Write(wav)
	if err = errors.Join(err, f.Close()); err != nil {
		return errors.Join(err, os.Remove(output))
	}
	return nil
}
