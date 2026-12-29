package bookstudio

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/fsatomic"
	"overgo/internal/media"
)

type layer struct {
	shot  string
	file  artifact.ID
	frame int
	hold  bool
}

type pictureRange struct {
	base, speaker layer
	inset, frames int
	intensity     int
}

// Each boundary belongs to the first output frame at or after that sample.
// Subtract two absolute frame numbers so fractional frames never accumulate.
// The source frame is evaluated at that same instant, even inside an insert.
func (r *rendition) place(screens []Screen) []Screen {
	fps := limitsNow().FramesPerSecond.count()
	frame := func(at int) int { return framesCovering(min(max(at, r.From), r.To)-r.From, r.rate, fps) }
	last := func(s Screen) layer {
		if !s.approved || !s.Clip.Valid() {
			return layer{}
		}
		// The final frame can start between the last two sample boundaries.
		// Keep the fractional phase of the take's start on the range clock.
		end := s.takeStart + s.Offset - s.guideSkip + s.Samples
		n := framesCovering(end, r.rate, fps) - framesCovering(s.takeStart, r.rate, fps)
		return layer{s.Shot, s.Clip, n - 1 + framesCovering(s.guideSkip, r.rate, fps), true}
	}
	var held layer
	// Reader screens are ordered and disjoint. Seek directly to the
	// selection, retaining the last approved picture across silent holds.
	first := sort.Search(len(screens), func(i int) bool { return screens[i].At+screens[i].Samples > r.From })
	previous := first - 1
	if previous >= 0 {
		previous -= screens[previous].holdBack
	}
	if previous >= 0 {
		held = last(screens[previous])
	} else {
		// Before the first recorded turn, Lip sync holds its opening
		// picture. A chapter or selection may end before the turn starts.
		// Only a leading run of holds has holdBack equal to i+1.
		i := sort.Search(len(screens), func(i int) bool { return screens[i].holdBack <= i })
		if i < len(screens) {
			s := screens[i]
			if s.approved && s.Clip.Valid() && strings.HasPrefix(s.Scene, "recording/") {
				start := (s.Offset-s.guideSkip)*fps/r.rate + framesCovering(s.guideSkip, r.rate, fps)
				held = layer{s.Shot, s.Clip, start, true}
			}
		}
	}
	end := sort.Search(len(screens), func(i int) bool { return screens[i].At >= r.To })
	screens = screens[first:end]
	put := func(from, to int, s Screen, cut *PictureCut) {
		start, end := frame(from), frame(to)
		if start >= end {
			return
		}
		source := func(file artifact.ID, offset int) layer {
			return layer{file: file, frame: (start*r.rate + (r.From-from+offset)*fps) / r.rate}
		}
		p := pictureRange{frames: end - start, base: held}
		if s.Clip.Valid() {
			// The guide may be a sample short of the exact opening.
			// Remove the held frames as frames, as joinLine does.
			p.base = source(s.Clip, s.Offset-s.guideSkip+from-s.At)
			p.base.shot = s.Shot
			p.base.frame += framesCovering(s.guideSkip, r.rate, fps)
		}
		if cut != nil {
			if cut.Inset > 0 && s.Clip.Valid() {
				p.speaker, p.inset = p.base, cut.Inset
			}
			p.base = source(cut.Picture, cut.Offset)
			p.intensity = cut.Intensity
		}
		r.pictures = append(r.pictures, p)
	}
	at := 0
	for _, s := range screens {
		put(at, s.At, Screen{}, nil)
		at = s.At
		if s.Speaker != "" && !s.Clip.Valid() {
			held = layer{} // Off-camera narration has no speaker picture.
		}
		for _, c := range s.Pictures {
			put(at, s.At+c.From, s, nil)
			put(s.At+c.From, s.At+c.To, s, &c)
			at = s.At + c.To
		}
		put(at, s.At+s.Samples, s, nil)
		at = s.At + s.Samples
		if s.Clip.Valid() {
			held = last(s)
		}
	}
	put(at, r.To, Screen{}, nil)
	return screens
}

func (p pictureRange) command(r *rendition) ([]artifact.ID, []string) {
	fps := limitsNow().FramesPerSecond.count()
	w, h := r.Resolution.Width, r.Resolution.Height
	var files []artifact.ID
	var args, graph []string
	add := func(l layer, label string, width, height int) {
		if !l.file.Valid() {
			graph = append(graph, fmt.Sprintf("color=black:s=%dx%d:r=%d[%s]", width, height, fps, label))
			return
		}
		args = append(args, "-i", l.file.DigestHex())
		trim := fmt.Sprintf("trim=start_frame=%d", l.frame)
		if l.hold {
			trim += fmt.Sprintf(":end_frame=%d,tpad=stop_mode=clone:stop=-1", l.frame+1)
		}
		// Convert each layer before overlay. A still and a generated take
		// can use different matrices even at the same output dimensions.
		graph = append(graph, fmt.Sprintf("[%d:v]tpad=stop_mode=clone:stop=-1,fps=%d,%s,setpts=PTS-STARTPTS,scale=%d:%d:force_original_aspect_ratio=decrease:out_color_matrix=bt709:out_range=tv,pad=%d:%d:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[%s]", len(files), fps, trim, width, height, width, height, label))
		files = append(files, l.file)
	}
	out := "base"
	add(p.base, out, w, h)
	if p.intensity > 0 && p.intensity < 100 {
		// Scale each YUV sample once around video black. Drawing a
		// translucent box blends the shared 4:2:0 chroma repeatedly.
		graph = append(graph, fmt.Sprintf("[base]lut=y=(val-16)*%.2[1]f+16:u=(val-128)*%.2[1]f+128:v=(val-128)*%.2[1]f+128[dim]", float64(p.intensity)/100))
		out = "dim"
	}
	if p.inset > 0 {
		add(p.speaker, "speaker", max(2, w*p.inset/200*2), max(2, h*p.inset/200*2))
		graph = append(graph, "[base][speaker]overlay=W-w:H-h[out]")
		out = "out"
	}
	// Every independently encoded range, including black gaps, is
	// concatenated without recoding. Keep the same SDR signal throughout.
	graph = append(graph, "["+out+"]setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709[video]")
	args = append(args, "-filter_complex", strings.Join(graph, ";"), "-map", "[video]", "-frames:v", strconv.Itoa(p.frames))
	args = append(args, videoEncoding(r.Quality == "draft")...)
	// A one-frame insert and a long performance must have the same decode
	// delay and an integral track duration when concatenated without recoding.
	return files, append(args, "-bf", "0", "-movie_timescale", strconv.Itoa(fps), "range.mp4")
}

func videoEncoding(draft bool) []string {
	if draft {
		return []string{"-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"}
	}
	return strings.Fields(encode)
}

// An interrupted or truncated file cannot stand in for the requested
// frames. Leave read failures other than a missing file visible.
func checkpointMatches(path string, size Resolution, frames int) (bool, error) {
	shape, err := media.MP4FileShape(path)
	if err != nil {
		var pathError *os.PathError
		if errors.As(err, &pathError) && !errors.Is(err, os.ErrNotExist) {
			return false, err
		}
		return false, nil
	}
	return shape.Frames == frames && shape.Width == size.Width && shape.Height == size.Height && shape.FPS == limitsNow().FramesPerSecond.count(), nil
}

// A finished, independently playable range is its own checkpoint. A stop
// during encoding only discards the temporary file in stored's work folder.
func (st *Studio) picture(ctx context.Context, home string, r *rendition, p pictureRange) (string, bool, error) {
	files, args := p.command(r)
	key, err := digest(args)
	if err != nil {
		return "", false, err
	}
	name := "range-" + key + ".mp4"
	path := filepath.Join(home, name)
	if ok, err := checkpointMatches(path, r.Resolution, p.frames); ok || err != nil {
		return name, ok, err
	}
	err = st.stored(ctx, files, func(folder string) error {
		if _, err := ffmpeg(ctx, folder, args...); err != nil {
			return err
		}
		temp := filepath.Join(folder, "range.mp4")
		if ok, err := checkpointMatches(temp, r.Resolution, p.frames); err != nil {
			return err
		} else if !ok {
			return errors.New("encoded picture does not cover the requested frames")
		}
		return fsatomic.Replace(temp, path)
	})
	return name, false, err
}

// Lay down just the original sound, once per accepted line or source piece.
// Resample before trimming a script selection so its first sample is the same
// as in the full production. Sparse gaps are the pauses in the script.
func (st *Studio) soundtrackFile(ctx context.Context, dir string, r *rendition) error {
	out, err := os.Create(filepath.Join(dir, "mix.f32"))
	if err != nil {
		return err
	}
	const stereoBytes = 2 * 4
	write := func() error {
		for _, piece := range r.sound {
			start, end := max(piece.From, r.From), min(piece.To, r.To)
			if _, err := out.Seek(int64(start-r.From)*stereoBytes, io.SeekStart); err != nil {
				return err
			}
			err := st.stored(ctx, []artifact.ID{piece.File}, func(folder string) error {
				filter := fmt.Sprintf("aresample=%d,atrim=start_sample=%d:end_sample=%d", r.rate, start-piece.From+piece.Offset, end-piece.From+piece.Offset)
				if _, err := ffmpeg(ctx, folder, "-i", piece.File.DigestHex(), "-map", "0:a:0", "-af", filter, "-ac", "2", "-f", "f32le", "part"); err != nil {
					return err
				}
				file, err := os.Open(filepath.Join(folder, "part"))
				if err != nil {
					return err
				}
				n, err := io.Copy(out, file)
				if err = errors.Join(err, file.Close()); err != nil {
					return err
				}
				if n != int64(end-start)*stereoBytes {
					return fmt.Errorf("sound at sample %d has %d samples, want %d", start, n/stereoBytes, end-start)
				}
				return nil
			})
			if err != nil {
				return err
			}
		}
		return out.Truncate(int64(r.To-r.From) * stereoBytes)
	}
	return errors.Join(write(), out.Close())
}

func (st *Studio) render(ctx context.Context, s *State, r *rendition, say func(string)) error {
	home := filepath.Join(st.Folder, s.ID)
	if err := os.MkdirAll(home, folderMode); err != nil {
		return err
	}
	pending, err := st.change(ctx, s.ID, func(now *Film) error {
		if now.Revision != s.Revision {
			return ErrChanged
		}
		now.Pending = &r.OutputRequest
		return nil
	}, (*Film).follows)
	if err != nil {
		return err
	}
	if r.Finish != nil {
		if err := st.finishOutput(ctx, r, say); err != nil {
			return err
		}
	}
	var list strings.Builder
	current := make(map[string]bool)
	kind, count := "picture", len(r.pictures)
	if len(r.chapters) > 0 {
		kind, count = "chapter", len(r.chapters)
	}
	for i := range count {
		if err := ctx.Err(); err != nil {
			return err
		}
		var name string
		var reused bool
		if len(r.chapters) > 0 {
			name, reused, err = st.chapter(ctx, home, r.chapters[i])
		} else {
			name, reused, err = st.picture(ctx, home, r, r.pictures[i])
		}
		if err != nil {
			return err
		}
		fmt.Fprintf(&list, "file '%s'\n", name)
		current[name] = true
		verb := "Rendered"
		if reused {
			verb = "Reused"
		}
		say(fmt.Sprintf("%s %s %d of %d", verb, kind, i+1, count))
	}
	var key string
	if len(r.chapters) > 0 {
		key, err = movieKey(list.String(), r.words, r.markers)
	} else {
		key, err = digest(list.String(), r.sound, r.From, r.To, r.rate, r.words, r.markers)
		if err == nil && len(r.music) > 0 {
			key, err = digest(key, r.music)
		}
	}
	if err != nil {
		return err
	}
	if prev := s.Cut; prev != nil && prev.Asked == key && prev.Output != nil {
		frames := framesCovering(r.To-r.From, r.rate, limitsNow().FramesPerSecond.count())
		ok, err := checkpointMatches(filepath.Join(home, prev.Film), r.Resolution, frames)
		if err != nil {
			return err
		}
		if ok && r.words != "" {
			data, err := os.ReadFile(filepath.Join(home, prev.Subtitles))
			if err != nil && !errors.Is(err, os.ErrNotExist) {
				return err
			}
			ok = string(data) == r.words
		}
		if ok {
			say("Reused MP4")
			return st.record(ctx, s.ID, func(now *Film) error {
				if now.Revision != pending.Revision {
					return ErrChanged
				}
				cut := *prev
				cut.Output = &r.OutputRequest
				now.Cut, now.Pending = &cut, nil
				return nil
			})
		}
	}
	say("Assembling the original sound")
	err = st.stored(ctx, musicFiles(r.music, r.From, r.To), func(dir string) error {
		dir, err := filepath.Abs(dir)
		if err != nil {
			return err
		}
		playlist, err := os.CreateTemp(home, "ranges-*.txt")
		if err != nil {
			return err
		}
		defer os.Remove(playlist.Name())
		_, err = io.WriteString(playlist, list.String())
		if err := errors.Join(err, playlist.Close()); err != nil {
			return err
		}
		args := []string{"-f", "concat", "-i", filepath.Base(playlist.Name())}
		streams := []string{"-map", "0:v"}
		textTrack := "1:s"
		if len(r.chapters) > 0 {
			mix, err := movieMix(ctx, home, args)
			if err != nil {
				return err
			}
			streams = append(streams, mix...)
		} else {
			if err := st.soundtrackFile(ctx, dir, r); err != nil {
				return err
			}
			args = append(args, "-f", "f32le", "-ar", strconv.Itoa(r.rate), "-ac", "2", "-i", filepath.Join(dir, "mix.f32"))
			index := 2
			var filters []string
			mixed := mixMusic(r.music, r.From, r.To, r.rate, "1:a", func(file artifact.ID) int {
				args = append(args, "-i", filepath.Join(dir, file.DigestHex()))
				index++
				return index - 1
			}, func(format string, values ...any) { filters = append(filters, fmt.Sprintf(format, values...)) })
			if len(filters) > 0 {
				streams = append(streams, "-filter_complex", strings.Join(filters, ";"))
				mixed = "[" + mixed + "]"
			}
			streams = append(streams, "-map", mixed)
			textTrack = strconv.Itoa(index) + ":s"
		}
		base := "output-" + key
		cut := &Cut{Output: &r.OutputRequest, Asked: key, Film: base + ".mp4", Seconds: float64(r.To-r.From) / float64(r.rate)}
		srt := filepath.Join(dir, "words.srt")
		if r.words != "" {
			cut.Subtitles = base + ".srt"
			if err := os.WriteFile(srt, []byte(r.words), 0600); err != nil {
				return err
			}
			args = append(args, "-i", srt)
			streams = append(streams, "-map", textTrack, "-c:s", "mov_text")
		}
		say("Writing MP4")
		current[cut.Film], current[cut.Subtitles] = true, true
		temp := filepath.Join(dir, "output.mp4")
		if err := writeMovie(ctx, home, args, streams, r.markers, r.To-r.From, r.rate, temp); err != nil {
			return err
		}
		info, err := os.Stat(temp)
		if err != nil {
			return err
		}
		cut.Bytes = info.Size()
		return st.record(ctx, s.ID, func(now *Film) error {
			if now.Revision != pending.Revision {
				return ErrChanged
			}
			if cut.Subtitles != "" {
				if err := fsatomic.Replace(srt, filepath.Join(home, cut.Subtitles)); err != nil {
					return err
				}
			}
			if err := fsatomic.Replace(temp, filepath.Join(home, cut.Film)); err != nil {
				return err
			}
			now.Cut, now.Pending = cut, nil
			return nil
		})
	})
	if err != nil {
		return err
	}
	// Retain the last published output. A clip or chapter can still need
	// the rest of the production's checkpoints when it is extended later.
	entries, err := os.ReadDir(home)
	for _, entry := range entries {
		name := entry.Name()
		if current[name] || entry.IsDir() {
			continue
		}
		old := s.Cut != nil && s.Cut.Output != nil && (name == s.Cut.Film || name == s.Cut.Subtitles)
		checkpoint := strings.HasPrefix(name, "range-") && strings.HasSuffix(name, ".mp4")
		if len(r.chapters) > 0 {
			checkpoint = strings.HasSuffix(name, ".mov") && r.Quality == "final"
		}
		if old || r.Scope == "production" && checkpoint {
			err = errors.Join(err, os.Remove(filepath.Join(home, name)))
		}
	}
	return err
}
