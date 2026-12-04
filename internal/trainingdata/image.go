//overgo:runtime-inputs caller

package trainingdata

import (
	"bytes"
	"context"
	"errors"
	"image"
	_ "image/jpeg"
	_ "image/png"

	"overgo/internal/binaryschema"
	"overgo/internal/recipecontract"
)

// ImageProcessor decodes one RGB image into normalized CHW values.
func ImageProcessor(role ValueRole) Processor {
	return func(_ context.Context, record RawRecord) (Example, error) {
		if !validRole(role) {
			return Example{}, errors.New("training data: invalid image role")
		}
		decoded, _, err := image.Decode(bytes.NewReader(record.Data))
		if err != nil {
			return Example{}, err
		}
		bounds := decoded.Bounds()
		width, height := bounds.Dx(), bounds.Dy()
		if width <= 0 || height <= 0 {
			return Example{}, errors.New("training data: empty image")
		}
		values := normalizedCHW(decoded)
		return Example{ID: record.ID, Group: record.Group, Values: []Value{{
			Role: role, Modality: recipecontract.ModalityImage, Encoding: EncodingFloat32LE,
			Shape: []int{3, height, width}, Data: binaryschema.LittleEndian.Float32s(values),
		}}}, nil
	}
}

func normalizedCHW(source image.Image) []float32 {
	bounds := source.Bounds()
	width, height := bounds.Dx(), bounds.Dy()
	values := make([]float32, 3*width*height)
	plane := width * height
	for y := range height {
		for x := range width {
			r, g, b, _ := source.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()
			index := y*width + x
			values[index] = float32(r)/32767.5 - 1
			values[plane+index] = float32(g)/32767.5 - 1
			values[2*plane+index] = float32(b)/32767.5 - 1
		}
	}
	return values
}
