package media

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"image"
)

// PixelDigest names a picture by its bounds and pixels: an RGBA or NRGBA picture's own bytes, a YCbCr picture's
// planes, and any other picture's colors read through At.
func PixelDigest(source image.Image) [sha256.Size]byte {
	digest := sha256.New()
	bounds := source.Bounds()
	fmt.Fprintf(digest, "%T %v\n", source, bounds)
	switch picture := source.(type) {
	case *image.RGBA:
		fmt.Fprintln(digest, picture.Stride)
		digest.Write(picture.Pix)
	case *image.NRGBA:
		fmt.Fprintln(digest, picture.Stride)
		digest.Write(picture.Pix)
	case *image.YCbCr:
		fmt.Fprintln(digest, picture.SubsampleRatio, picture.YStride, picture.CStride)
		digest.Write(picture.Y)
		digest.Write(picture.Cb)
		digest.Write(picture.Cr)
	default:
		var row []byte
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			row = row[:0]
			for x := bounds.Min.X; x < bounds.Max.X; x++ {
				r, g, b, a := source.At(x, y).RGBA()
				for _, channel := range [...]uint32{r, g, b, a} {
					row = binary.LittleEndian.AppendUint16(row, uint16(channel))
				}
			}
			digest.Write(row)
		}
	}
	var sum [sha256.Size]byte
	copy(sum[:], digest.Sum(nil))
	return sum
}
