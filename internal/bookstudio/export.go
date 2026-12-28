package bookstudio

import (
	"archive/zip"
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path"
	"path/filepath"
	"strings"

	"overgo/internal/artifact"
)

// The format Final Cut Pro 7 reads a timeline in, which Premiere and Resolve read too.
type (
	editRate struct {
		Timebase int    `xml:"timebase"`
		NTSC     string `xml:"ntsc"`
	}
	editFile struct {
		ID   string   `xml:"id,attr"`
		Name string   `xml:"name"`
		Path string   `xml:"pathurl"`
		Rate editRate `xml:"rate"`
	}
	editClip struct {
		ID    string   `xml:"id,attr"`
		Name  string   `xml:"name"`
		Rate  editRate `xml:"rate"`
		Start int      `xml:"start"`
		End   int      `xml:"end"`
		In    int      `xml:"in"`
		Out   int      `xml:"out"`
		File  editFile `xml:"file"`
	}
	editTrack struct {
		Clips []editClip `xml:"clipitem"`
	}
	editMarker struct {
		Name string `xml:"name"`
		In   int    `xml:"in"`
		Out  int    `xml:"out"`
	}
	editList struct {
		Markers  []editMarker `xml:"sequence>marker"`
		XMLName  xml.Name     `xml:"xmeml"`
		Version  string       `xml:"version,attr"`
		Name     string       `xml:"sequence>name"`
		Duration int          `xml:"sequence>duration"`
		Rate     editRate     `xml:"sequence>rate"`
		Width    int          `xml:"sequence>media>video>format>samplecharacteristics>width"`
		Height   int          `xml:"sequence>media>video>format>samplecharacteristics>height"`
		Video    []editTrack  `xml:"sequence>media>video>track"`
		Audio    []editTrack  `xml:"sequence>media>audio>track"`
	}
)

// Give lets a film's file be used: the film, its subtitles, or an export of it, which is there only meanwhile.
func (st *Studio) Give(ctx context.Context, id, part string, output *OutputRequest, use func(path string)) error {
	film, err := st.Film(ctx, id)
	if err != nil {
		return err
	}
	if err := film.allowTransfer(); err != nil {
		return err
	}
	if part == "export" {
		return st.stored(ctx, nil, func(folder string) error {
			archive, err := os.Create(filepath.Join(folder, id+".zip"))
			if err != nil {
				return err
			}
			if err := errors.Join(st.Export(ctx, id, archive, output), archive.Close()); err != nil {
				return err
			}
			use(archive.Name())
			return nil
		})
	}
	if film.Cut == nil {
		return fmt.Errorf("%s is not put together yet", id)
	}
	name, given := map[string]string{"film": film.Cut.Film, "subtitles": film.Cut.Subtitles}[part]
	if !given || name == "" {
		return fmt.Errorf("a film gives its film, its subtitles or its export, not %q", part)
	}
	return st.withCut(ctx, film, name, func(path string) error { use(path); return nil })
}

// Export writes a film for an editing program: a zip archive with its timeline, its subtitles, its clips and its
// recordings. A shot that is on screen together with the one before it is on another track.
func (st *Studio) Export(ctx context.Context, id string, to io.Writer, output *OutputRequest) error {
	view, err := st.State(ctx, id)
	if err != nil {
		return err
	}
	film := &view.Film
	if err := film.allowTransfer(); err != nil {
		return err
	}
	if view.SequenceError != "" {
		return errors.New(view.SequenceError)
	}
	edited := len(view.order) != 0
	var parts []part
	var selected *rendition
	if output != nil {
		if film.Production.Mode != movie {
			return errors.New("only movie timelines support a scoped editing archive")
		}
		selected, err = view.rendition(*output)
		if err != nil {
			return err
		}
		parts = selected.chapters
	} else if film.Production.Mode == movie {
		parts, err = film.timeline()
		if err != nil {
			return err
		}
	}
	now := limitsNow()
	rate := editRate{Timebase: now.FramesPerSecond.count(), NTSC: "FALSE"}
	const shotTracks = 2
	list := editList{Version: "5", Name: film.Script.Title, Rate: rate, Width: now.Width.count(), Height: now.Height.count(),
		Video: make([]editTrack, shotTracks), Audio: make([]editTrack, shotTracks+1)}
	if selected != nil {
		list.Width, list.Height = selected.Resolution.Width, selected.Height
		list.Duration = (selected.To - selected.From) / frameSamples()
	}
	archive := zip.NewWriter(to)
	add := func(name string, file artifact.ID, start, from, runs int, tracks ...*editTrack) error {
		if selected != nil {
			end := min(start+runs, list.Duration)
			from += max(0, -start)
			start = max(0, start)
			runs = end - start
			if runs <= 0 {
				return nil
			}
		}
		data, _, err := st.file(ctx, file)
		if err != nil {
			return err
		}
		into, err := archive.CreateHeader(&zip.FileHeader{Name: name, Method: zip.Store})
		if err != nil {
			return err
		}
		if _, err := into.Write(data); err != nil {
			return err
		}
		item := editClip{Name: path.Base(name), Rate: rate, Start: start, End: start + runs, In: from, Out: from + runs,
			File: editFile{ID: file.DigestHex(), Name: path.Base(name), Path: name, Rate: rate}}
		for n, track := range tracks {
			item.ID = fmt.Sprintf("%s-%d", path.Base(name), n+1)
			track.Clips = append(track.Clips, item)
		}
		return nil
	}
	start, track := 0, 0
	if selected != nil {
		start = -parts[0].from
	}
	for _, each := range parts {
		for _, shot := range each.shots {
			if shot.over > 0 {
				track = (track + 1) % shotTracks
			}
			tracks := []*editTrack{&list.Video[track], &list.Audio[track]}
			if shot.picture.Valid() {
				if err := add("clips/"+shot.id+"-alternate.mp4", shot.picture, start+shot.at, shot.from, shot.runs, tracks[0]); err != nil {
					return err
				}
				tracks = tracks[1:]
			}
			if err := add("clips/"+shot.id+".mp4", shot.clip, start+shot.at, shot.from, shot.runs, tracks...); err != nil {
				return err
			}
			for n, line := range shot.lines {
				at, runs := int(math.Round(line.at*now.FramesPerSecond.Value)), int(math.Ceil(line.runs*now.FramesPerSecond.Value))
				if err := add(fmt.Sprintf("recordings/%s-%d.wav", shot.id, n+1), line.recording, start+at, int(math.Round(line.from*now.FramesPerSecond.Value)), runs, &list.Audio[shotTracks]); err != nil {
					return err
				}
			}
		}
		start += each.runs
	}
	shown := cues(parts)
	if o := view.Output; o != nil && film.Production.Mode != movie {
		frame := func(sample int) int { return framesCovering(sample, o.Rate, rate.Timebase) }
		start = frame(o.Samples)
		full := rendition{OutputRequest: OutputRequest{To: o.Samples}, rate: o.Rate}
		shown = full.readerCues(view, view.Screens)
		// Preserve the continuous mix across speaker and chapter boundaries.
		if film.Production.Mode == followAudio && !edited {
			for i, p := range film.Soundtrack.Mix {
				if err := add(fmt.Sprintf("recordings/mix-%d.wav", i+1), p.File, frame(p.From), 0, frame(p.To)-frame(p.From), &list.Audio[0]); err != nil {
					return err
				}
			}
		}
		for _, screen := range view.Screens {
			at, end := frame(screen.At), screen.At+screen.Samples
			runs := frame(end) - at
			if runs <= 0 {
				continue
			}
			if screen.Clip.Valid() {
				if err := add(fmt.Sprintf("clips/reader-%d.mp4", screen.At), screen.Clip, at, frame(screen.Offset), runs, &list.Video[0]); err != nil {
					return err
				}
			}
			if edited || film.Production.Mode == readScript || strings.HasPrefix(screen.Shot, "rehearsal/") {
				if err := add(fmt.Sprintf("recordings/reader-%d.wav", screen.At), screen.Sound, at, frame(screen.SoundOffset), runs, &list.Audio[0]); err != nil {
					return err
				}
			}
		}
	}
	words := subtitles(shown)
	if selected != nil {
		words = selected.words
	} else {
		list.Duration = start
	}
	if o := view.Output; o != nil {
		markers := o.Chapters
		if selected != nil {
			markers = selected.markers
		}
		for _, c := range markers {
			at := framesCovering(c.At, o.Rate, rate.Timebase)
			if at < list.Duration {
				list.Markers = append(list.Markers, editMarker{Name: c.Title, In: at, Out: -1})
			}
		}
	}
	timeline, err := xml.MarshalIndent(list, "", " ")
	if err != nil {
		return err
	}
	for name, text := range map[string]string{"timeline.xml": xml.Header + "<!DOCTYPE xmeml>\n" + string(timeline), "subtitles.srt": words} {
		into, err := archive.Create(name)
		if err != nil {
			return err
		}
		if _, err := io.WriteString(into, text); err != nil {
			return err
		}
	}
	return errors.Join(archive.Close(), ctx.Err())
}
