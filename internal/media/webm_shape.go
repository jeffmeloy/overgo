package media

import (
	"errors"
	"math"
	"math/bits"
)

// WebMMediaType identifies Matroska's WebM profile.
const WebMMediaType = "video/webm"

var errWebM = errors.New("media: invalid WebM video track")

// webmUint reads an EBML variable-size integer, retaining its marker for
// element IDs (RFC 8794 sections 4 and 6).
func webmUint(data []byte, id bool) (uint64, int) {
	if len(data) == 0 || data[0] == 0 {
		return 0, 0
	}
	n := bits.LeadingZeros8(data[0]) + 1
	if n > len(data) {
		return 0, 0
	}
	v := uint64(data[0])
	if !id {
		v ^= 1 << (8 - n)
	}
	for _, b := range data[1:n] {
		v = v<<8 | uint64(b)
	}
	return v, n
}

// DecodeWebMShape reads the constant frame rate and counts video blocks
// in FFmpeg's WebM stream (RFC 9559). Only the Segment may be unbounded.
// Each VP9 frame occupies one unlaced block.
func DecodeWebMShape(data []byte) (MP4Shape, error) {
	// The emitted subset of the Matroska element tree. Checking the
	// parent bounds recursion and keeps track metadata out of blocks.
	const (
		header  = 0x1a45dfa3
		segment = 0x18538067
		tracks  = 0x1654ae6b
		entry   = 0xae
		video   = 0xe0
		cluster = 0x1f43b675
		group   = 0xa0
	)
	containers := map[uint64]uint64{
		header: 0, segment: 0, tracks: segment, entry: tracks,
		video: entry, cluster: segment, group: cluster,
	}
	var shape MP4Shape
	var webm bool
	var track uint64
	var walk func([]byte, uint64) error
	walk = func(data []byte, parent uint64) error {
		var number, kind, period uint64
		for len(data) > 0 {
			id, n := webmUint(data, true)
			size, m := webmUint(data[n:], false)
			if n == 0 || m == 0 {
				return errWebM
			}
			data = data[n+m:]
			if id == segment && size == 1<<(7*m)-1 {
				size = uint64(len(data))
			}
			if size > uint64(len(data)) {
				return errWebM
			}
			body := data[:size]
			data = data[size:]
			if expected, container := containers[id]; container {
				if expected != parent {
					return errWebM
				}
				if err := walk(body, id); err != nil {
					return err
				}
				continue
			}
			switch id {
			case 0x4282:
				webm = parent == header && string(body) == "webm"
			case 0xd7, 0x83, 0x23e383, 0xb0, 0xba:
				dimension := id == 0xb0 || id == 0xba
				if dimension && parent != video || !dimension && parent != entry {
					return errWebM
				}
				if len(body) == 0 || len(body) > 8 {
					return errWebM
				}
				var value uint64
				for _, b := range body {
					value = value<<8 | uint64(b)
				}
				switch id {
				case 0xd7:
					number = value
				case 0x83:
					kind = value
				case 0x23e383:
					period = value
				case 0xb0:
					shape.Width = int(value)
				case 0xba:
					shape.Height = int(value)
				}
			case 0xa3, 0xa1:
				if id == 0xa3 && parent != cluster || id == 0xa1 && parent != group {
					return errWebM
				}
				channel, k := webmUint(body, false)
				if k == 0 || len(body) <= k+3 {
					return errWebM
				}
				if channel == track && track != 0 {
					if body[k+2]&6 != 0 {
						return errWebM
					}
					shape.Frames++
				}
			}
		}
		if parent == entry && kind == 1 {
			if track != 0 || number == 0 || period == 0 {
				return errWebM
			}
			track = number
			shape.FPS = int(math.Round(1e9 / float64(period)))
		}
		return nil
	}
	if walk(data, 0) != nil || !webm || shape.Frames <= 0 || shape.Width <= 0 || shape.Height <= 0 || shape.FPS <= 0 {
		return MP4Shape{}, errWebM
	}
	return shape, nil
}
