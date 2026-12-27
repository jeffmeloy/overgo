package media

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
)

// The ISO base media file format's box layout (ISO/IEC 14496-12, sections 4.2,
// 8.3.2, 8.4.2, 8.6.1.2, 8.8.3, 8.8.7 and 8.8.8), as far as a clip's shape reads it.
// The format fixes each value, so none is reconsidered.
const (
	mp4BoxHeader      = 8  // a box's 32-bit size and its type
	mp4LargeBoxHeader = 16 // a box's size marker, type and 64-bit size
	mp4LargeSize      = 1  // the size that says a 64-bit size follows the type
	mp4TypeOffset     = 4  // where a box's type starts
	mp4Field          = 4  // a 32-bit field, and a full box's version and flags
	mp4WideField      = 8  // a 64-bit field
	mp4FlagBits       = 24 // the low bits of a full box's first field that hold its flags
	mp4FixedPoint     = 16 // the fraction bits of a track header's 16.16 width and height

	tfhdBaseDataOffset     = 0x01  // tfhd carries a 64-bit base data offset
	tfhdDescriptionIndex   = 0x02  // tfhd carries a sample description index
	tfhdDefaultDuration    = 0x08  // tfhd carries a default sample duration
	trunDataOffset         = 0x01  // trun carries a data offset
	trunFirstSampleFlags   = 0x04  // trun carries the first sample's flags
	trunSampleDuration     = 0x100 // each trun sample carries its duration
	trunSampleSize         = 0x200 // each trun sample carries its size
	trunSampleFlags        = 0x400 // each trun sample carries its flags
	trunSampleCompositions = 0x800 // each trun sample carries its composition offset
)

// MP4Shape is what a clip says of its video track: its frame count,
// its display size and its frame rate, read from the file rather than a JSON
// copy.
type MP4Shape struct {
	Frames int
	Height int
	Width  int
	FPS    int
}

// DecodeMP4Shape reads the display size and sample clock of an MP4's video track.
// ComfyUI writes samples in the movie's time-to-sample table. Streamed
// clips start with an empty table and describe samples in fragment runs.
// The rate is the average over the track, rounded to a whole frame per second.
func DecodeMP4Shape(data []byte) (MP4Shape, error) {
	return new(mp4Walk).shape(data)
}

// MP4FileShape reads a saved movie's sample tables without loading its
// media payload. A chapter's PCM alone can be hundreds of megabytes.
func MP4FileShape(path string) (MP4Shape, error) {
	f, err := os.Open(path)
	if err != nil {
		return MP4Shape{}, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return MP4Shape{}, err
	}
	var walk mp4Walk
	var prefix [mp4LargeBoxHeader]byte
	for at := int64(0); at < info.Size(); {
		left := info.Size() - at
		data := prefix[:min(left, mp4LargeBoxHeader)]
		if _, err := f.ReadAt(data, at); err != nil {
			return MP4Shape{}, err
		}
		size, header, err := boxSize(data, uint64(left))
		if err != nil {
			return MP4Shape{}, err
		}
		switch string(data[mp4TypeOffset:mp4BoxHeader]) {
		case "moov", "moof":
			body, err := io.ReadAll(io.NewSectionReader(f, at+int64(header), int64(size-header)))
			if err != nil {
				return MP4Shape{}, err
			}
			if err := walk.boxes(body); err != nil {
				return MP4Shape{}, err
			}
		}
		at += int64(size)
	}
	return walk.shape(nil)
}

// MP4FrameGrid rejects clips whose masks cannot be sampled at a uniform
// integer frame rate. Ordinary playback may use the rounded average.
func MP4FrameGrid(data []byte) (MP4Shape, error) {
	var walk mp4Walk
	shape, err := walk.shape(data)
	if err == nil && (walk.variable || uint64(shape.FPS)*walk.delta != uint64(walk.timescale)) {
		return MP4Shape{}, errors.New("mask compositing requires a constant whole-number frame rate")
	}
	return shape, err
}

func (walk *mp4Walk) shape(data []byte) (MP4Shape, error) {
	if err := walk.boxes(data); err != nil {
		return MP4Shape{}, err
	}
	if walk.tracks != 1 || walk.frames == 0 || walk.duration == 0 || walk.timescale == 0 {
		return MP4Shape{}, fmt.Errorf("media: an MP4 of %d video tracks and %d samples lasting %d ticks of %d a second, want one track of timed samples",
			walk.tracks, walk.frames, walk.duration, walk.timescale)
	}
	shape := MP4Shape{
		Frames: int(walk.frames), Width: int(walk.width >> mp4FixedPoint), Height: int(walk.height >> mp4FixedPoint),
		FPS: int(math.Round(float64(walk.frames) * float64(walk.timescale) / float64(walk.duration))),
	}
	if shape.Width <= 0 || shape.Height <= 0 || shape.FPS <= 0 {
		return MP4Shape{}, fmt.Errorf("media: an MP4 track of %dx%d at %d frames a second", shape.Width, shape.Height, shape.FPS)
	}
	return shape, nil
}

// mp4Walk gathers a clip's shape from its boxes in file order: the track
// defaults precede the fragments, and a fragment's header precedes its runs.
type mp4Walk struct {
	handler                         string
	trackID                         uint32
	skipFragment                    bool
	tracks                          int
	width, height, timescale        uint32
	trackDuration, fragmentDuration uint32
	frames, duration                uint64
	delta                           uint64
	variable                        bool
}

func (w *mp4Walk) samples(count, delta uint64) {
	if count == 0 {
		return
	}
	w.variable = w.variable || w.frames != 0 && w.delta != delta
	w.delta = delta
	w.frames += count
	w.duration += count * delta
}

var errMP4Overrun = errors.New("media: an MP4 box overruns what holds it")

func boxSize(data []byte, available uint64) (uint64, uint64, error) {
	if len(data) < mp4BoxHeader {
		return 0, 0, errMP4Overrun
	}
	size, header := uint64(binary.BigEndian.Uint32(data)), uint64(mp4BoxHeader)
	switch size {
	case 0:
		size = available
	case mp4LargeSize:
		if len(data) < mp4LargeBoxHeader {
			return 0, 0, errMP4Overrun
		}
		size, header = binary.BigEndian.Uint64(data[mp4BoxHeader:]), mp4LargeBoxHeader
	}
	if size < header || size > available {
		return 0, 0, errMP4Overrun
	}
	return size, header, nil
}

// boxes walks the boxes data holds, one after another.
func (w *mp4Walk) boxes(data []byte) error {
	for len(data) > 0 {
		size, header, err := boxSize(data, uint64(len(data)))
		if err != nil {
			return err
		}
		if err := w.box(string(data[mp4TypeOffset:mp4BoxHeader]), data[header:size]); err != nil {
			return err
		}
		data = data[size:]
	}
	return nil
}

// box reads one box: a container is walked, and a box that holds part of the
// shape gives it.
func (w *mp4Walk) box(kind string, body []byte) error {
	switch kind {
	case "trak":
		var track mp4Walk
		if err := track.boxes(body); err != nil {
			return err
		}
		if track.handler != "" && track.handler != "vide" {
			return nil
		}
		track.tracks = w.tracks + 1
		*w = track
	case "hdlr":
		if len(body) < 3*mp4Field {
			return errMP4Overrun
		}
		// QuickTime MOV also puts a data handler under minf. It describes
		// where the bytes live and must not replace the track's media type.
		if string(body[mp4Field:2*mp4Field]) != "dhlr" {
			w.handler = string(body[2*mp4Field : 3*mp4Field])
		}
	case "moov", "mdia", "minf", "stbl", "mvex", "moof", "traf":
		return w.boxes(body)
	case "stts":
		// Timed text can end with a zero-duration sample to clear the
		// last cue. Only video sample deltas describe the frame clock.
		if w.handler != "" && w.handler != "vide" {
			return nil
		}
		return w.sampleTimes(body)
	case "tkhd":
		if len(body) < mp4WideField {
			return errMP4Overrun
		}
		w.width, w.height = binary.BigEndian.Uint32(body[len(body)-mp4WideField:]), binary.BigEndian.Uint32(body[len(body)-mp4Field:])
		// A complete track header also identifies its fragment runs.
		if len(body) > mp4WideField {
			times := mp4Field
			if body[0] == 1 {
				times = mp4WideField
			}
			return mp4Read(body, mp4Field+2*times, &w.trackID)
		}
	case "mdhd":
		times := mp4Field
		if len(body) > 0 && body[0] == 1 {
			times = mp4WideField
		}
		return mp4Read(body, mp4Field+times+times, &w.timescale)
	case "trex":
		if len(body) >= 2*mp4Field && w.trackID != 0 && binary.BigEndian.Uint32(body[mp4Field:]) != w.trackID {
			return nil
		}
		return mp4Read(body, mp4Field+mp4Field+mp4Field, &w.trackDuration)
	case "tfhd":
		if len(body) < 2*mp4Field {
			return errMP4Overrun
		}
		w.skipFragment = w.trackID != 0 && binary.BigEndian.Uint32(body[mp4Field:]) != w.trackID
		flags, offset := mp4Flags(body), mp4Field+mp4Field
		if flags&tfhdBaseDataOffset != 0 {
			offset += mp4WideField
		}
		if flags&tfhdDescriptionIndex != 0 {
			offset += mp4Field
		}
		w.fragmentDuration = w.trackDuration
		if flags&tfhdDefaultDuration != 0 {
			return mp4Read(body, offset, &w.fragmentDuration)
		}
	case "trun":
		if w.skipFragment {
			return nil
		}
		return w.run(body)
	}
	return nil
}

// sampleTimes sums the count and duration of each run of equal sample deltas.
func (w *mp4Walk) sampleTimes(body []byte) error {
	var entries uint32
	if err := mp4Read(body, mp4Field, &entries); err != nil {
		return err
	}
	const pair = 2 * mp4Field
	if binary.BigEndian.Uint32(body) != 0 || uint64(len(body)-pair) != uint64(entries)*pair {
		return errors.New("media: invalid MP4 time-to-sample table")
	}
	for body = body[pair:]; len(body) > 0; body = body[pair:] {
		count := uint64(binary.BigEndian.Uint32(body))
		delta := uint64(binary.BigEndian.Uint32(body[mp4Field:]))
		if count == 0 || delta == 0 || w.frames+count > math.MaxUint32 {
			return errors.New("media: invalid MP4 sample count or duration")
		}
		w.samples(count, delta)
	}
	return nil
}

// run counts a track run's samples and their durations.
func (w *mp4Walk) run(body []byte) error {
	var count uint32
	if err := mp4Read(body, mp4Field, &count); err != nil {
		return err
	}
	flags, offset := mp4Flags(body), mp4Field+mp4Field
	for _, present := range []uint32{trunDataOffset, trunFirstSampleFlags} {
		if flags&present != 0 {
			offset += mp4Field
		}
	}
	stride := 0
	for _, present := range []uint32{trunSampleDuration, trunSampleSize, trunSampleFlags, trunSampleCompositions} {
		if flags&present != 0 {
			stride += mp4Field
		}
	}
	if uint64(offset)+uint64(count)*uint64(stride) > uint64(len(body)) {
		return errMP4Overrun
	}
	if flags&trunSampleDuration == 0 {
		w.samples(uint64(count), uint64(w.fragmentDuration))
		return nil
	}
	for sample := range int(count) {
		w.samples(1, uint64(binary.BigEndian.Uint32(body[offset+sample*stride:])))
	}
	return nil
}

// mp4Flags is a full box's flags.
func mp4Flags(body []byte) uint32 {
	if len(body) < mp4Field {
		return 0
	}
	return binary.BigEndian.Uint32(body) & (1<<mp4FlagBits - 1)
}

// mp4Read reads the 32-bit field at offset into value, or refuses a box too
// short to hold it.
func mp4Read(body []byte, offset int, value *uint32) error {
	if len(body) < offset+mp4Field {
		return errMP4Overrun
	}
	*value = binary.BigEndian.Uint32(body[offset:])
	return nil
}
