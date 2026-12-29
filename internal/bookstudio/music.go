package bookstudio

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/media"
)

// MusicTrack plays once from the project or scene start. Only the music
// takes this percentage gain. The recording and the speech guides stay intact.
type MusicTrack struct {
	File  artifact.ID `json:"file"`
	Scene string      `json:"scene,omitzero"`
	Level int         `json:"level"`
}

func (st *Studio) checkMusic(ctx context.Context, f *Film, before Production) error {
	tracks := f.Production.Music
	if slices.Equal(tracks, before.Music) && (len(tracks) == 0 || f.Production.Mode == before.Mode) {
		return nil
	}
	seen := map[string]bool{}
	for _, track := range tracks {
		if !track.File.Valid() || track.Level < 1 || track.Level > 100 || seen[track.Scene] {
			return errors.New("choose one music track per destination and a level from 1 to 100 percent")
		}
		seen[track.Scene] = true
		if track.Scene != "" && (f.Production.Mode != movie || !slices.ContainsFunc(f.Script.Scenes, func(s Scene) bool { return s.ID == track.Scene })) {
			return fmt.Errorf("music needs movie scene %q", track.Scene)
		}
		if slices.ContainsFunc(before.Music, func(old MusicTrack) bool { return old.File == track.File }) {
			continue
		}
		data, kind, err := st.file(ctx, track.File)
		if err != nil {
			return err
		}
		if kind != media.WAVMediaType {
			return errors.New("choose a stored WAV for music")
		}
		audio, _, err := media.DecodeAudio(ctx, data, artifact.MaxContentBytes)
		if err != nil || len(audio.Samples) == 0 {
			return errors.Join(err, errors.New("music needs a nonempty recording"))
		}
	}
	f.Cut = nil
	return nil
}

// A span uses the output clock, so trimming the export or changing chapter
// never restarts the recording. Repeated visits to a scene start a new cue.
type musicSpan struct {
	MusicTrack
	From, To int
}

func (p Production) musicSpans(screens []Screen, end int) []musicSpan {
	var spans []musicSpan
	scenes := make(map[string]MusicTrack)
	for _, track := range p.Music {
		if track.Scene == "" {
			spans = append(spans, musicSpan{track, 0, end})
		} else {
			scenes[track.Scene] = track
		}
	}
	if len(scenes) == 0 {
		return spans
	}
	for i, s := range screens {
		track, ok := scenes[s.Scene]
		if !ok {
			continue
		}
		if i > 0 && screens[i-1].Scene == s.Scene {
			spans[len(spans)-1].To = s.At + s.Samples
		} else {
			spans = append(spans, musicSpan{track, s.At, s.At + s.Samples})
		}
	}
	return spans
}

func musicFiles(spans []musicSpan, from, to int) []artifact.ID {
	var files []artifact.ID
	for _, s := range spans {
		if s.From < to && s.To > from {
			files = append(files, s.File)
		}
	}
	return files
}

// The original track sets the output duration. Each intersecting cue
// contributes only its own samples, at the same offset in a range export.
func mixMusic(spans []musicSpan, from, to, rate int, sound string, input func(artifact.ID) int, add func(string, ...any)) string {
	var tracks []string
	for _, s := range spans {
		start, end := max(s.From, from), min(s.To, to)
		if start >= end {
			continue
		}
		index := input(s.File)
		add("[%d:a]aresample=%d,aformat=sample_fmts=fltp:channel_layouts=stereo,atrim=start_sample=%d:end_sample=%d,asetpts=PTS-STARTPTS,volume=%.2f,adelay=%dS:all=1[music%d]", index, rate, start-s.From, end-s.From, float64(s.Level)/100, start-from, index)
		tracks = append(tracks, fmt.Sprintf("[music%d]", index))
	}
	if len(tracks) == 0 {
		return sound
	}
	add("[%s]%samix=inputs=%d:duration=first:normalize=0[scored]", sound, strings.Join(tracks, ""), len(tracks)+1)
	return "scored"
}
