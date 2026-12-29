package bookstudio

import (
	"cmp"
	"context"
	_ "embed"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/fsatomic"
	"overgo/internal/strictjson"
)

// Cut is the finished film.
type Cut struct {
	Bytes     int64          `json:"bytes,omitzero"`
	Output    *OutputRequest `json:"output,omitzero"`
	Asked     string         `json:"asked"` // the digest of what it was put together from
	Film      string         `json:"film"`  // its file, and that of its subtitles, in the film's folder
	Subtitles string         `json:"subtitles"`
	Seconds   float64        `json:"seconds"`
}

//go:embed effects.json
var effectsRecord []byte

// effect is how a recorded voice reaches the ear, as a filter of FFmpeg.
type effect struct {
	Filter string `json:"filter"`
	Why    string `json:"why"`
}

var effectsNow = sync.OnceValue(func() map[string]effect {
	var read map[string]effect
	if err := strictjson.DecodeBytes(effectsRecord, &read); err != nil {
		panic(fmt.Errorf("effects.json, built into this program: %w", err))
	}
	return read
})

// effect is the key of a voice's effect. A voice that belongs to nobody and does not tell the story is a loudspeaker.
func (v *Voice) effect() string {
	if v.Heard == "" && v.Of == "" && !v.Tells {
		return "loudspeaker"
	}
	return cmp.Or(v.Heard, "close")
}

const (
	pcm    = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
	encode = "-c:v libx264 -preset medium -crf 16 -profile:v high -pix_fmt yuv420p"
	// A clip's own sound goes down while a recorded voice is heard over it.
	duck = "sidechaincompress=threshold=0.025:ratio=4:attack=25:release=250"
)

// assembly is the command that puts a chapter together, from files named by their digests.
type assembly struct {
	args  []string
	texts map[string]string // files with the words that are drawn, by name
	size  Resolution
}

func (p part) resolution() Resolution {
	now := limitsNow()
	return cmp.Or(p.size, Resolution{now.Width.count(), now.Height.count()})
}

func (p part) frames() int { return cmp.Or(p.to, p.runs) - p.from }

func (p part) shows(shot placed) bool {
	return shot.at < cmp.Or(p.to, p.runs) && shot.at+shot.runs > p.from
}

func (p part) hears(line placedLine) bool {
	rate := limitsNow().FramesPerSecond.Value
	return line.at*rate < float64(cmp.Or(p.to, p.runs)) && (line.at+line.runs)*rate > float64(p.from)
}

// assemble writes the command for a chapter. level gives the filter that brings a voice to its loudness, for one input
// between two times and after a filter.
func (p part) assemble(level func(file artifact.ID, from, runs float64, after string) (string, error)) (assembly, error) {
	now := limitsNow()
	rate, fade := now.FramesPerSecond.Value, now.FadeSeconds.Value/2 // half of it into black, half out of it
	size := p.resolution()
	made := assembly{texts: map[string]string{}, size: size}
	var graph, voices []string
	add := func(format string, args ...any) { graph = append(graph, fmt.Sprintf(format, args...)) }
	input := func(file artifact.ID) int {
		made.args = append(made.args, "-i", file.DigestHex())
		return len(made.args)/2 - 1
	}
	frame := fmt.Sprintf("%d:%d", size.Width, size.Height)
	samples := func(frames int) int { return frames * mixRate / now.FramesPerSecond.count() }
	picture, sound, runs := "", "", 0
	join := func(nextPicture, nextSound string, frames, over int, black bool) {
		name := strconv.Itoa(len(graph))
		switch {
		case picture == "":
			picture, sound, runs = nextPicture, nextSound, frames
			return
		case over > 0:
			kind := "fade"
			if black {
				kind = "fadeblack"
			}
			seconds := float64(over) / rate
			// Half a frame early, so that rounding cannot move the first mixed frame.
			add("[%s][%s]xfade=transition=%s:duration=%.6f:offset=%.6f,settb=AVTB[v%s]", picture, nextPicture, kind, seconds, (float64(runs-over)-0.5)/rate, name)
			add("[%s][%s]acrossfade=ns=%d:c1=tri:c2=tri[a%s]", sound, nextSound, samples(over), name)
		default:
			// A joint concat pads sound to the inferred video duration.
			// After a dissolve even a fraction of a frame moves the next word.
			add("[%s][%s]concat=n=2:v=1:a=0,settb=AVTB[v%s]", picture, nextPicture, name)
			add("[%s][%s]concat=n=2:v=0:a=1[a%s]", sound, nextSound, name)
		}
		picture, sound, runs = "v"+name, "a"+name, runs+frames-over
	}
	// Assemble the intersecting shots at their original lengths so that a
	// selection through a fade or dissolve starts at the same phase.
	origin := 0
	if len(p.titles) > 0 && p.from < p.shots[0].at {
		seconds := float64(p.shots[0].at) / rate
		words, err := made.words(p.titles, true)
		if err != nil {
			return made, err
		}
		add("color=c=black:s=%s:r=%g:d=%.6f,setsar=1,format=yuv420p%s,fade=t=in:d=%.3f,fade=t=out:st=%.3f:d=%.3f,settb=AVTB[tv]", strings.Replace(frame, ":", "x", 1), rate, seconds, words, fade, seconds-fade, fade)
		add("anullsrc=r=48000:cl=stereo,%s,atrim=end_sample=%d[ta]", pcm, samples(p.shots[0].at))
		join("tv", "ta", p.shots[0].at, 0, false)
	}
	for i, shot := range p.shots {
		if !p.shows(shot) {
			continue
		}
		if picture == "" {
			origin = shot.at
		}
		from, seconds := float64(shot.from)/rate, float64(shot.runs)/rate
		in := input(shot.clip)
		video := in
		if shot.picture.Valid() {
			video = input(shot.picture)
		}
		words, err := made.words(shot.shot.Readable, false)
		if err != nil {
			return made, err
		}
		gain := ""
		if len(shot.says) > 0 {
			if gain, err = level(shot.clip, from, seconds, pcm); err != nil {
				return made, err
			}
		}
		// The chapter opens out of black and closes into it, over the whole of a shot that is shorter than that. At a cut the
		// sound fades for a moment, so that nothing clicks.
		black, opens, closes := "", now.EdgeSeconds.Value, now.EdgeSeconds.Value
		if i == 0 {
			opens = min(fade, seconds)
			black += fmt.Sprintf(",fade=t=in:d=%.3f", opens)
		}
		if i == len(p.shots)-1 {
			closes = min(fade, seconds)
			black += fmt.Sprintf(",fade=t=out:st=%.3f:d=%.3f", seconds-closes, closes)
		}
		add("[%d:v]fps=%g,trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS,scale=%s:force_original_aspect_ratio=decrease,pad=%s:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p%s%s,settb=AVTB[c%d]",
			video, rate, shot.from, shot.from+shot.runs, frame, frame, words, black, i)
		source := fmt.Sprintf("c%d", i)
		for _, c := range shot.pictures {
			if float64(c.From) >= seconds*mixRate {
				continue
			}
			insert := input(c.Picture)
			start, end := float64(c.From)/mixRate, min(seconds, float64(c.To)/mixRate)
			// A still and a short movie both hold their last frame. Keep the
			// underlying take running and never route insert sound to the mix.
			back := fmt.Sprintf("b%d", insert)
			add("[%d:v]scale=%s:force_original_aspect_ratio=decrease,pad=%s:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,settb=AVTB,setpts=PTS-STARTPTS+(%.9f)/TB[%s]", insert, frame, frame, start-float64(c.Offset)/mixRate, back)
			if c.Inset > 0 {
				width := max(2, size.Width*c.Inset/100/2*2)
				add("[%s]split[base%d][original%d]", source, insert, insert)
				add("[original%d]scale=%d:-2[small%d]", insert, width, insert)
				source = fmt.Sprintf("base%d", insert)
			}
			enable := fmt.Sprintf("enable='gte(t,%.9f)*lt(t,%.9f)'", start, end)
			// A longer overlay must not extend a trimmed take on either side of a split.
			add("[%s][%s]overlay=%s,trim=end_frame=%d[cut%d]", source, back, enable, shot.runs, insert)
			source = fmt.Sprintf("cut%d", insert)
			if c.Inset > 0 {
				add("[%s][small%d]overlay=W-w:H-h:%s[inset%d]", source, insert, enable, insert)
				source = fmt.Sprintf("inset%d", insert)
			}
		}
		add("[%d:a]%s,atrim=start_sample=%d:end_sample=%d,asetpts=PTS-STARTPTS%s,apad,atrim=end_sample=%d,afade=t=in:d=%.3f,afade=t=out:st=%.3f:d=%.3f[s%d]",
			in, pcm, samples(shot.from), samples(shot.from+shot.runs), gain, samples(shot.runs), opens, seconds-closes, closes, i)
		join(source, fmt.Sprintf("s%d", i), shot.runs, shot.over, shot.shot.Opens == ByFade)
	}
	for _, shot := range p.shots {
		for _, line := range shot.lines {
			if !p.hears(line) {
				continue
			}
			heard, ok := effectsNow()[line.effect]
			if !ok {
				return made, fmt.Errorf("there is no way to hear a voice named %q: %v", line.effect, keys(effectsNow()))
			}
			filter := pcm + "," + heard.Filter
			gain, err := level(line.recording, line.from, line.runs, filter)
			if err != nil {
				return made, err
			}
			if line.trimmed {
				filter += fmt.Sprintf(",atrim=start_sample=%d:end_sample=%d,asetpts=PTS-STARTPTS",
					int(math.Round(line.from*mixRate)), int(math.Round((line.from+line.runs)*mixRate)))
			}
			in, delay := input(line.recording), int(math.Round(line.at*mixRate))-samples(origin)
			if delay < 0 {
				filter += fmt.Sprintf(",atrim=start_sample=%d,asetpts=PTS-STARTPTS", -delay)
				delay = 0
			}
			add("[%d:a]%s%s,adelay=%dS:all=1[l%d]", in, filter, gain, delay, in)
			voices = append(voices, fmt.Sprintf("[l%d]", in))
		}
	}
	if len(voices) > 0 {
		add("%samix=inputs=%d:duration=longest:normalize=0,apad,asplit=2[key][told]", strings.Join(voices, ""), len(voices))
		add("[%s][key]%s[under]", sound, duck)
		add("[under][told]amix=inputs=2:duration=first:normalize=0[mixed]")
		sound = "mixed"
	}
	from, to := p.from-origin, cmp.Or(p.to, p.runs)-origin
	if from != 0 || to != runs {
		add("[%s]trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS[range]", picture, from, to)
		picture = "range"
	}
	add("[%s]apad,atrim=start_sample=%d:end_sample=%d,asettb=1/%d,asetpts=N[whole]", sound, samples(from), samples(to), mixRate)
	mixed := mixMusic(p.music, p.start+samples(p.from), p.start+samples(cmp.Or(p.to, p.runs)), mixRate, "whole", input, add)
	made.args = append(made.args, "-filter_complex", strings.Join(graph, ";"), "-map", "["+picture+"]", "-map", "["+mixed+"]")
	made.args = append(append(made.args, videoEncoding(p.draft)...), "-c:a", "pcm_s16le", "-movie_timescale", strconv.Itoa(mixRate), "-f", "mov")
	return made, nil
}

// words draws lines of text: titles in the middle, the largest first, and what an audience has to read above the action.
func (a *assembly) words(lines []string, titles bool) (string, error) {
	now := limitsNow()
	const small = 0.6 // of a title's size: for the chapter's title below the film's, and for what is read in a shot
	size := now.TitleHeight.Value * float64(a.size.Height)
	var filter strings.Builder
	var rows []struct {
		text string
		size float64
	}
	for i, line := range lines {
		letters := size
		if i > 0 || !titles {
			letters *= small
		}
		// A letter is about half as wide as it is high, and the text fills four fifths of the picture.
		for _, row := range wrapped(line, int(float64(a.size.Width)*4/5/(letters/2))) {
			rows = append(rows, struct {
				text string
				size float64
			}{row, letters})
		}
	}
	const between = 1.4 // rows, in their size
	height := 0.0
	for _, row := range rows {
		height += row.size * between
	}
	at, box := float64(a.size.Height)/8, ":box=1:boxcolor=black@0.45:boxborderw=12"
	if titles {
		at, box = (float64(a.size.Height)-height)/2, ""
	}
	for _, row := range rows {
		name, err := digest(row.text)
		if err != nil {
			return "", err
		}
		a.texts[name] = row.text
		fmt.Fprintf(&filter, ",drawtext=font=Serif:textfile=%s:expansion=none:fontcolor=white:fontsize=%.0f:x=(w-text_w)/2:y=%.0f%s", name, row.size, at, box)
		at += row.size * between
	}
	return filter.String(), nil
}

// wrapped divides a text into rows of at most some letters.
func wrapped(text string, letters int) []string {
	var rows []string
	for word := range strings.FieldsSeq(text) {
		if last := len(rows) - 1; last >= 0 && len(rows[last])+1+len(word) <= letters {
			rows[last] += " " + word
		} else {
			rows = append(rows, word)
		}
	}
	return rows
}

// files are the clips and recordings of a chapter, each once.
func (p part) files() []artifact.ID {
	files := musicFiles(p.music, p.start+p.from*frameSamples(), p.start+cmp.Or(p.to, p.runs)*frameSamples())
	for _, shot := range p.shots {
		if p.shows(shot) {
			files = append(files, shot.clip)
			if shot.picture.Valid() {
				files = append(files, shot.picture)
			}
			for _, c := range shot.pictures {
				files = append(files, c.Picture)
			}
		}
		for _, line := range shot.lines {
			if p.hears(line) {
				files = append(files, line.recording)
			}
		}
	}
	slices.SortFunc(files, artifact.CompareID)
	return slices.Compact(files)
}

// unmeasured takes the place of a voice's level where only what a chapter is made of matters.
func unmeasured(artifact.ID, float64, float64, string) (string, error) {
	return levelFilter(0), nil
}

// cutting is the step that puts the film together, when it changed since it was last. While shots are missing it waits.
func (f *Film) cutting(missing bool) ([]Step, error) {
	if missing {
		return []Step{{Stage: Cutting, Name: f.Script.Title, Waits: "it waits for its shots"}}, nil
	}
	parts, err := f.timeline()
	if errors.Is(err, errSequenceSource) {
		return []Step{{Stage: Cutting, Name: f.Script.Title, Waits: err.Error()}}, nil
	}
	if err != nil {
		return nil, err
	}
	var list strings.Builder
	for _, each := range parts {
		name, err := each.name()
		if err != nil {
			return nil, err
		}
		fmt.Fprintf(&list, "file '%s'\n", name)
	}
	name, err := movieKey(list.String(), subtitles(cues(parts)), movieMarkers(parts))
	if err != nil || f.Cut != nil && f.Cut.Asked == name {
		return nil, err
	}
	return []Step{{Stage: Cutting, Name: f.Script.Title, key: Cutting + name, do: func(ctx context.Context, st *Studio, film *Film, _ func(string)) (func(*Film) error, error) {
		cut, err := st.cut(ctx, film, parts)
		cut.Asked = name
		return func(now *Film) error {
			now.Cut = &cut
			return nil
		}, err
	}}}, nil
}

const filmMeter = "ebur128=peak=true:framelog=verbose"

func movieTarget() string {
	now := limitsNow()
	return fmt.Sprintf("loudnorm=I=%g:TP=%g:LRA=11", now.Loudness.Value, now.LoudestPeak.Value)
}

// The automatic cut and an explicit final export share the same identity
// when they play the same chapters, mix and captions.
func movieMarkers(parts []part) []AudioChapter {
	var markers []AudioChapter
	at := 0
	for _, p := range parts {
		markers = append(markers, AudioChapter{at, p.marker})
		at += p.frames() * frameSamples()
	}
	return markers
}

func movieKey(list, words string, markers []AudioChapter) (string, error) {
	return digest(list, filmMeter, movieTarget(), mixRate, words, markers)
}

// A single dynamic pass changes the relative gain around a line and can
// miss the integrated target. Measure just the audio of the final playlist
// so loudnorm can use constant gain when the peak and range permit it.
func movieMix(ctx context.Context, home string, inputs []string) ([]string, error) {
	target := movieTarget()
	log, err := ffmpeg(ctx, home, append(inputs, "-map", "0:a", "-af", filmMeter, "-f", "null", "-")...)
	if err != nil {
		return nil, err
	}
	level, err := meterReading(log, " I:")
	if err != nil {
		return nil, err
	}
	filter := "anull"
	// Silence and clips shorter than an integration block have no
	// integrated reading. Never amplify the meter floor.
	if level > -70 {
		peak, peakErr := meterReading(log, " Peak:")
		spread, rangeErr := meterReading(log, " LRA:")
		threshold, thresholdErr := meterReading(log, " Threshold:")
		if err := errors.Join(peakErr, rangeErr, thresholdErr); err != nil {
			return nil, err
		}
		filter = fmt.Sprintf("%s:measured_I=%g:measured_TP=%g:measured_LRA=%g:measured_thresh=%g", target, level, peak, spread, threshold)
	}
	return []string{"-map", "0:a", "-af", filter, "-ar", strconv.Itoa(mixRate), "-ac", "2"}, nil
}

// name is a chapter's file: it is another one when anything in the chapter changes, or how chapters are put together.
func (p part) name() (string, error) {
	assembled, err := p.assemble(unmeasured)
	if err != nil {
		return "", err
	}
	name, err := digest(assembled.args, p.files())
	return name + ".mov", err
}

const folderMode = fs.FileMode(0o755)

func (st *Studio) chapter(ctx context.Context, home string, p part) (string, bool, error) {
	name, err := p.name()
	if err != nil {
		return "", false, err
	}
	path := filepath.Join(home, name)
	if ok, err := checkpointMatches(path, p.resolution(), p.frames()); ok || err != nil {
		return name, ok, err
	}
	return name, false, st.assemble(ctx, p, path)
}

// cut puts the film together in its folder. Chapters that did not change are taken as they are.
func (st *Studio) cut(ctx context.Context, film *Film, parts []part) (Cut, error) {
	now := limitsNow()
	title := slug(film.Script.Title)
	cut := Cut{Film: title + ".mp4", Subtitles: title + ".srt"}
	home := filepath.Join(st.Folder, film.ID)
	if err := os.MkdirAll(home, folderMode); err != nil {
		return cut, err
	}
	var list strings.Builder
	current := map[string]bool{cut.Film: true, cut.Subtitles: true}
	frames := 0
	for _, each := range parts {
		name, _, err := st.chapter(ctx, home, each)
		if err != nil {
			return cut, err
		}
		current[name] = true
		frames += each.runs
		fmt.Fprintf(&list, "file '%s'\n", name)
	}
	shown := cues(parts)
	// The subtitles come to their name with the film: written there first, they were another film's when it could not be put
	// together and the change was taken back.
	const chapters, unfinishedWords = "chapters.txt", "unfinished.srt"
	if err := errors.Join(os.WriteFile(filepath.Join(home, chapters), []byte(list.String()), 0o600),
		os.WriteFile(filepath.Join(home, unfinishedWords), []byte(subtitles(shown)), 0o600)); err != nil {
		return cut, err
	}
	const unfinished = "unfinished.mp4"
	args := []string{"-f", "concat", "-i", chapters}
	mix, err := movieMix(ctx, home, args)
	if err != nil {
		return cut, err
	}
	streams := append([]string{"-map", "0:v"}, mix...)
	if len(shown) > 0 {
		args, streams = append(args, "-i", unfinishedWords), append(streams, "-map", "1:s", "-c:s", "mov_text")
	}
	if err := writeMovie(ctx, home, args, streams, movieMarkers(parts), frames*frameSamples(), mixRate, unfinished); err != nil {
		return cut, err
	}
	if err := errors.Join(fsatomic.Replace(filepath.Join(home, unfinished), filepath.Join(home, cut.Film)),
		fsatomic.Replace(filepath.Join(home, unfinishedWords), filepath.Join(home, cut.Subtitles))); err != nil {
		return cut, err
	}
	cut.Seconds = float64(frames) / now.FramesPerSecond.Value
	// What an earlier film was put together from is of no more use.
	entries, err := os.ReadDir(home)
	for _, entry := range entries {
		if !current[entry.Name()] {
			err = errors.Join(err, os.Remove(filepath.Join(home, entry.Name())))
		}
	}
	return cut, err
}

// assemble puts one chapter together.
func (st *Studio) assemble(ctx context.Context, chapter part, file string) error {
	return st.stored(ctx, chapter.files(), func(folder string) error {
		assembled, err := chapter.assemble(func(input artifact.ID, from, runs float64, after string) (string, error) {
			return level(ctx, folder, input.DigestHex(), from, runs, after)
		})
		if err != nil {
			return err
		}
		for name, text := range assembled.texts {
			if err := os.WriteFile(filepath.Join(folder, name), []byte(text), 0o600); err != nil {
				return err
			}
		}
		const made = "chapter"
		if _, err := ffmpeg(ctx, folder, append(assembled.args, made)...); err != nil {
			return err
		}
		temp := filepath.Join(folder, made)
		if ok, err := checkpointMatches(temp, chapter.resolution(), chapter.frames()); err != nil {
			return err
		} else if !ok {
			return errors.New("encoded chapter does not cover the requested frames")
		}
		return fsatomic.Replace(temp, file)
	})
}

// level is the filter that brings a voice to the film's loudness, once a filter before it has run. Nothing for silence.
func level(ctx context.Context, folder, file string, from, runs float64, after string) (string, error) {
	log, err := ffmpeg(ctx, folder, "-ss", fmt.Sprintf("%.6f", from), "-t", fmt.Sprintf("%.6f", runs), "-i", file, "-vn", "-af", after+",ebur128=framelog=verbose", "-f", "null", "-")
	if err != nil {
		return "", err
	}
	loudness, err := meterReading(log, " I:")
	if err != nil {
		return "", fmt.Errorf("the loudness of %s was not measured: %w", file, err)
	}
	const silent = -60
	if loudness < silent {
		return "", nil
	}
	return levelFilter(loudness), nil
}

func meterReading(log, label string) (float64, error) {
	_, summary, _ := strings.Cut(log, "Summary:")
	_, value, _ := strings.Cut(summary, label)
	var db float64
	if _, err := fmt.Sscan(value, &db); err != nil {
		return 0, fmt.Errorf("EBU R128 reading for %q: %w", label, err)
	}
	if math.IsNaN(db) || math.IsInf(db, 1) {
		return 0, fmt.Errorf("invalid EBU R128 reading for %q", label)
	}
	return db, nil
}

func levelFilter(loudness float64) string {
	// Compensate for the limiter's lookahead. Otherwise every leveled
	// take starts five milliseconds late and loses the same time at its end.
	peak := math.Pow(10, limitsNow().LoudestPeak.Value/20)
	return fmt.Sprintf(",volume=%.2fdB,alimiter=limit=%.3f:level=false:latency=true", limitsNow().Loudness.Value-loudness, peak)
}

// Pipe chapter metadata as a separate input after the pictures, sound
// and optional subtitles. Keep their stream indices and clocks intact.
func writeMovie(ctx context.Context, home string, args, streams []string, markers []AudioChapter, samples, rate int, output string) error {
	var meta strings.Builder
	if len(markers) > 0 {
		meta.WriteString(";FFMETADATA1\n")
		escape := strings.NewReplacer("\\", "\\\\", "=", "\\=", ";", "\\;", "#", "\\#", "\r", " ", "\n", " ")
		for i, c := range markers {
			end := samples
			if i+1 < len(markers) {
				end = markers[i+1].At
			}
			if c.At < 0 || c.At >= end || end > samples {
				return errors.New("chapter falls outside the output clock")
			}
			fmt.Fprintf(&meta, "[CHAPTER]\nTIMEBASE=1/%d\nSTART=%d\nEND=%d\ntitle=%s\n", rate, c.At, end, escape.Replace(c.Title))
		}
		inputs := 0
		for _, arg := range args {
			if arg == "-i" {
				inputs++
			}
		}
		args = append(args, "-f", "ffmetadata", "-i", "pipe:0", "-map_chapters", strconv.Itoa(inputs))
	}
	args = append(args, streams...)
	_, err := ffmpegInput(ctx, home, strings.NewReader(meta.String()), append(args, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movie_timescale", strconv.Itoa(rate*limitsNow().FramesPerSecond.count()), "-movflags", "+faststart", output)...)
	return err
}
