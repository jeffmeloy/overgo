package media

import (
	"encoding/binary"
	"testing"
)

// TestMP4ShapeReadsSampleTablesAndFragments checks the sample clocks in
// ComfyUI's saved clips and in Overgo's fragmented streams.
func TestMP4ShapeReadsSampleTablesAndFragments(t *testing.T) {
	t.Parallel()
	box := func(kind string, body ...byte) []byte {
		data := binary.BigEndian.AppendUint32(nil, uint32(len(body)+8))
		return append(append(data, kind...), body...)
	}
	fields := func(kind string, words ...uint32) []byte {
		var data []byte
		for _, word := range words {
			data = binary.BigEndian.AppendUint32(data, word)
		}
		return box(kind, data...)
	}
	movie := func(table []byte) []byte {
		header := fields("tkhd", 832<<16, 480<<16)
		clock := fields("mdhd", 0, 0, 0, 16384)
		samples := box("minf", box("stbl", table...)...)
		track := append(header, box("mdia", append(clock, samples...)...)...)
		return box("moov", box("trak", track...)...)
	}
	check := func(data []byte) {
		t.Helper()
		want := MP4Shape{Width: 832, Height: 480, Frames: 81, FPS: 16}
		if got, err := DecodeMP4Shape(data); err != nil || got != want {
			t.Errorf("decoded %+v, %v, want %+v", got, err, want)
		}
	}
	check(movie(fields("stts", 0, 1, 81, 1024)))
	check(movie(fields("stts", 0, 2, 27, 512, 54, 1280)))
	fragment := append(fields("tfhd", tfhdDefaultDuration, 1, 1024), fields("trun", 0, 81)...)
	check(append(movie(fields("stts", 0, 0)), box("moof", box("traf", fragment...)...)...))
	for _, table := range [][]byte{
		fields("stts", 0, 0),
		fields("stts", 0, 2, 81, 1024),
		fields("stts", 0, 1, 81, 1024, 2, 256),
		fields("stts", 0, 2, 81, 1024, 0, 256),
		fields("stts", 0, 2, 81, 1024, 2, 0),
		fields("stts", 1<<24, 1, 81, 1024),
		fields("stts", 0, ^uint32(0)),
	} {
		if shape, err := DecodeMP4Shape(movie(table)); err == nil {
			t.Errorf("malformed table %x yielded %+v", table, shape)
		}
	}
}
