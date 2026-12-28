package bookstudio

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/draw"
	"image/jpeg"
	"math"
	"mime/multipart"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/recipecontract"
	"overgo/internal/speechactivity"
)

var checks = map[string]string{
	"frames": "its cuts and stops",
	"look":   "what is seen in it",
	"listen": "what is said in it",
	"sound":  "what is heard in it",
}

// A new dialogue check also checks sound. Older takes may already have
// the dialogue check and need only the sound check.
func (f *Film) checks(shot *Shot, take *Take) []string {
	names := []string{"frames"}
	if f.Models.Look != "" {
		names = append(names, "look")
	}
	if f.Models.Listen != "" {
		if len(shot.says()) > 0 && !slices.Contains(take.Checked, "listen") {
			names = append(names, "listen")
		} else {
			names = append(names, "sound")
		}
	}
	return names
}

// stored gives files of the store to do, in a folder of their own, each named by its digest.
func (st *Studio) stored(ctx context.Context, files []artifact.ID, do func(folder string) error) (err error) {
	if err := os.MkdirAll(st.Folder, folderMode); err != nil {
		return err
	}
	folder, err := os.MkdirTemp(st.Folder, "work-")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(folder)) }()
	for _, id := range files {
		data, _, err := st.file(ctx, id)
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(folder, id.DigestHex()), data, 0o600); err != nil {
			return err
		}
	}
	return do(folder)
}

// shift is how much a frame differs from the one before it.
type shift struct {
	picture float64 // the mean difference of their pixels, of 1
	light   float64 // the largest change of a colour's mean, of 1
}

func shifts(frames []image.Image) []shift {
	const colours = 3
	var before []float64
	found := make([]shift, len(frames))
	for i, frame := range frames {
		var now []float64
		bounds := frame.Bounds()
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			for x := bounds.Min.X; x < bounds.Max.X; x++ {
				r, g, b, _ := frame.At(x, y).RGBA()
				now = append(now, float64(r)/math.MaxUint16, float64(g)/math.MaxUint16, float64(b)/math.MaxUint16)
			}
		}
		if i > 0 {
			var changed [colours]float64
			for p := range now {
				found[i].picture += math.Abs(now[p]-before[p]) / float64(len(now))
				changed[p%colours] += (now[p] - before[p]) * colours / float64(len(now))
			}
			for _, c := range changed {
				found[i].light = max(found[i].light, math.Abs(c))
			}
		}
		before = now
	}
	return found
}

// changeAt compares a single step with neighbouring motion. changes[0]
// has no predecessor inside the shot and never enters the median.
func changeAt(changes []shift, i int) frameChange {
	now := limitsNow()
	around := now.JumpAround.count()
	unusual := func(floor float64, of func(shift) float64) bool {
		if of(changes[i]) <= floor {
			return false
		}
		first, end := max(1, i-around), min(len(changes), i+1+around)
		values := make([]float64, 0, end-first-1)
		for n := first; n < end; n++ {
			if n != i {
				values = append(values, of(changes[n]))
			}
		}
		return of(changes[i]) > middle(values)*now.JumpTimes.Value
	}
	return frameChange{
		Frame: i, Picture: changes[i].picture, Light: changes[i].light,
		PictureJump: unusual(now.JumpPicture.Value, func(s shift) float64 { return s.picture }),
		LightJump:   unusual(now.JumpLight.Value, func(s shift) float64 { return s.light }),
	}
}

// middle is the median of some numbers.
func middle(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}
	slices.Sort(values)
	half := len(values) / 2
	if len(values)%2 == 1 {
		return values[half]
	}
	return (values[half-1] + values[half]) / 2
}

// watch finds cuts inside a clip, and a picture that stands still.
func watch(frames []image.Image) []Finding {
	now := limitsNow()
	seconds := func(frames int) float64 { return float64(frames) / now.FramesPerSecond.Value }
	report := readPictures(nil, shifts(frames), "")
	var found []Finding
	for _, at := range report.Jumps {
		found = append(found, Finding{Code: "jump", Detail: fmt.Sprintf("The picture or its light changes at once at %.1f seconds", seconds(at.Frame)), Fix: "Draw it again, unless the shot asks for it."})
	}
	if report.ReviewStill {
		found = append(found, Finding{Code: "still", Detail: fmt.Sprintf("The picture stands still for %.1f of %.1f seconds", seconds(report.Still), seconds(len(frames))), Fix: "Draw it again, or say what moves."})
	}
	return found
}

func checkFrames(ctx context.Context, st *Studio, film *Film, scene *Scene, n int, clip artifact.ID) (found []Finding, err error) {
	now := limitsNow()
	err = st.stored(ctx, []artifact.ID{clip}, func(folder string) error {
		frames, err := media.DecodeVideoFileAt(ctx, filepath.Join(folder, clip.DigestHex()), "", now.FramesPerSecond.Value, now.LongestClipFrames.count(), now.WatchedWidth.count(), now.WatchedHeight.count())
		if err == nil {
			found = watch(frames)
		}
		return err
	})
	return found, err
}

// faults are what a language model looks for in the frames of a take, with what helps.
var faults = map[string]string{
	"person":  "Draw it again. When it stays, draw their picture again.",
	"clothes": "Draw it again. When it stays, name the garments in the shot.",
	"doubled": "Draw it again, or say where everyone in the shot is.",
	"missing": "Say where they are at the first frame.",
	"place":   "Draw it again, or say more of the place in the layout.",
	"action":  "Draw it again. When it stays, give the shot less to show.",
	"body":    "Draw it again.",
	"letters": "Give the surface its shape and colour, and list its words as readable.",
}

type lookAnswer struct {
	Faults []struct {
		Kind  string `json:"kind" one:"faults"`
		Frame int    `json:"frame" in:"frames"`
		What  string `json:"what" max:"160"`
	} `json:"faults" max:"8"`
}

// checkLook has a language model compare frames of a take with the pictures it was drawn from.
func checkLook(ctx context.Context, st *Studio, film *Film, scene *Scene, n int, clip artifact.ID) (found []Finding, err error) {
	shot, now := &scene.Shots[n], limitsNow()
	take := find(film.Takes[shot.ID], func(t *Take) bool { return t.Clip == clip })
	brief, err := film.Script.Brief(scene, n)
	if err != nil {
		return nil, err
	}
	// The people come first in a brief, and the last picture is left for the frames.
	pictures := brief.Pictures[:min(len(brief.Pictures), now.AskedPictures.count()-1)]
	files, shows := []artifact.ID{clip}, make([]string, 0, len(pictures))
	for i, picture := range pictures {
		made, err := film.picture(picture)
		if err != nil {
			return nil, err
		}
		files = append(files, made.File)
		shows = append(shows, fmt.Sprintf("%d. %s", i+1, film.Script.pictureName(picture)))
	}
	// Asked for fewer frames a second, FFmpeg gives the last one of each stretch, and none for the end, where a take most
	// often goes wrong.
	rate := now.FramesPerSecond.Value
	spaces := max(1, int(math.Ceil(float64(take.Frames-1)/rate/now.LookEverySeconds.Value)))
	shown := make([]int, 0, spaces+1)
	for i := range spaces + 1 {
		shown = append(shown, (take.Frames-1)*i/spaces)
	}
	// A question holds only so many pictures, so frames that follow each other share one, each below the one before it.
	width, height := now.LookedWidth.count(), now.LookedHeight.count()
	left := now.AskedPictures.count() - len(pictures)
	together := (len(shown) + left - 1) / left
	var holds []string
	q := question[lookAnswer]{rules: lookRules, choices: map[string][]string{"faults": keys(faults)}}
	err = st.stored(ctx, files, func(folder string) error {
		for i := range files {
			// The pictures first, and the frames of the clip after them.
			file, frames := files[(i+1)%len(files)], []int{0}
			if file == clip {
				frames = shown
			}
			images, err := media.DecodeVideoFileAt(ctx, filepath.Join(folder, file.DigestHex()), "", rate, frames[len(frames)-1]+1, width, height)
			if err != nil {
				return err
			}
			if len(images) <= frames[len(frames)-1] {
				return fmt.Errorf("%s has %d frames, not %d", file, len(images), frames[len(frames)-1]+1)
			}
			for part := range slices.Chunk(frames, together) {
				sheet := image.NewRGBA(image.Rect(0, 0, width, height*len(part)))
				for row, frame := range part {
					draw.Draw(sheet, image.Rect(0, height*row, width, height*(row+1)), images[frame], images[frame].Bounds().Min, draw.Src)
				}
				var data bytes.Buffer
				if err := jpeg.Encode(&data, sheet, nil); err != nil {
					return err
				}
				q.pictures = append(q.pictures, dataURL("image/jpeg", data.Bytes()))
				if file == clip {
					from := len(holds)*together + 1
					holds = append(holds, fmt.Sprintf("picture %d has frames %d to %d", len(q.pictures), from, from+len(part)-1))
				}
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	q.about = fmt.Sprintf("REFERENCES\n%s\n\nFRAMES, from the top of a picture to its bottom: %s.\n\nTHE SHOT\n%s\nIt shows, in order: %s\nIt ends with: %s",
		strings.Join(shows, "\n"), strings.Join(holds, ", "), shot.Action, strings.Join(shot.Events, "; "), shot.Closes)
	q.spans = map[string][2]int{"frames": {1, len(shown)}}
	q.check = func(a *lookAnswer) error {
		for _, fault := range a.Faults {
			if fault.Frame < 1 || fault.Frame > len(shown) {
				return fmt.Errorf("a fault is in one of the frames 1 to %d", len(shown))
			}
		}
		return nil
	}
	answer, err := q.put(ctx, st.Chat(film.Models.Look))
	for _, fault := range answer.Faults {
		at := float64(shown[fault.Frame-1]) / rate
		found = append(found, Finding{Code: "look_" + fault.Kind, Detail: fmt.Sprintf("At %.1f seconds: %s", at, strings.TrimSuffix(fault.What, ".")), Fix: faults[fault.Kind]})
	}
	return found, err
}

// Dialogue and sound share one unprompted read. Narration is mixed later,
// so a narration-only shot expects no speech on the raw take.
func (st *Studio) inspectTake(ctx context.Context, name string, film *Film, scene *Scene, n int, clip artifact.ID) ([]Finding, []string, error) {
	checked := []string{name}
	switch name {
	case "frames":
		found, err := checkFrames(ctx, st, film, scene, n, clip)
		return found, checked, err
	case "look":
		found, err := checkLook(ctx, st, film, scene, n, clip)
		return found, checked, err
	case "listen":
		checked = append(checked, "sound")
	case "sound":
	default:
		return nil, nil, fmt.Errorf("unknown take check %q", name)
	}
	read, err := st.hearTake(ctx, clip, film.Models.Listen)
	if err != nil {
		return nil, nil, err
	}
	shot := &scene.Shots[n]
	lines := shot.says()
	found := read.Compare(lines).Found
	if name == "listen" && (plainWords(read.Text) != "" || read.Activity != nil && len(read.Activity) == 0) {
		found = append(checkWords(lines, read.Text), found...)
	}
	extra, measured := read.checkEvents(shot.Sound)
	return append(found, extra...), append(checked, measured...), nil
}

func (st *Studio) hearTake(ctx context.Context, clip artifact.ID, model string) (TakeSpeech, error) {
	var read TakeSpeech
	sound, err := st.sound(ctx, clip, "-ar", strconv.Itoa(limitsNow().ListenedRate.count()))
	if err != nil {
		return read, err
	}
	audio, _, err := media.DecodeAudio(ctx, sound, uint64(len(sound)))
	if err != nil {
		return read, err
	}
	read.Samples = uint64(len(audio.Samples))
	// Exact digital silence needs no inference and is refused by transcription admission.
	if !slices.ContainsFunc(audio.Samples, func(x float32) bool { return x != 0 }) {
		read.Activity = []recipecontract.SampleSpan{}
		read.Events = speechactivity.EventSegments{"music": nil, "singing": nil}
		return read, nil
	}
	var body bytes.Buffer
	form := multipart.NewWriter(&body)
	file, err := form.CreateFormFile("file", "take.wav")
	if err != nil {
		return read, err
	}
	if _, err := file.Write(sound); err != nil {
		return read, err
	}
	if err := errors.Join(form.WriteField("model", model), form.Close()); err != nil {
		return read, err
	}
	raw, _, err := st.send(ctx, "/v1/audio/transcriptions", form.FormDataContentType(), &body)
	if err != nil {
		return read, err
	}
	var heard struct {
		Text *string `json:"text"`
	}
	if err := json.Unmarshal(raw, &heard); err != nil {
		return read, fmt.Errorf("the answer of %s: %w", model, err)
	}
	if heard.Text == nil {
		return read, fmt.Errorf("the answer of %s has no transcript", model)
	}
	read.Text = *heard.Text
	id, err := artifact.IdentifyBytes(artifact.KindFile, sound)
	if err != nil {
		return read, err
	}
	if err := st.Store.Refresh(ctx); err != nil {
		return read, err
	}
	reader := st.Store.ReadAtHead()
	turns, activity, err := speechactivity.SavedAnalysis(ctx, reader, id, len(audio.Samples))
	if err != nil {
		return read, err
	}
	for _, segment := range activity {
		read.Activity = append(read.Activity, segment.Span)
	}
	for _, track := range turns {
		for _, turn := range track {
			read.Activity = append(read.Activity, turn.Span)
		}
	}
	read.Events, err = speechactivity.SavedEvents(ctx, reader, sound)
	if err != nil {
		return read, err
	}
	if speech, ok := read.Events["speech"]; ok && len(read.Activity) == 0 {
		read.Activity = make([]recipecontract.SampleSpan, len(speech))
		for i, segment := range speech {
			read.Activity[i] = segment.Span
		}
	}
	read.Words, err = speechactivity.SavedWordTimes(ctx, reader, id, read.Samples, read.Text)
	return read, err
}

func checkWords(lines []string, text string) []Finding {
	all := strings.Join(lines, " ")
	if share := wordsHeard(all, text); share < limitsNow().WordsHeard.Value {
		return []Finding{{Code: "words", Detail: fmt.Sprintf("Of the line %q only %.0f%% is heard: %q", all, share*100, text), Fix: "Draw it again. When it stays, make the line shorter."}}
	}
	var found []Finding
	for _, line := range lines {
		if times := timesHeard(line, text); times > timesHeard(line, all) {
			found = append(found, Finding{Code: "repeats", Detail: fmt.Sprintf("The line %q is heard %d times", line, times), Fix: "Draw it again. When it stays, make the shot shorter."})
		}
	}
	return found
}

// comparable are the words of a line and of what a recogniser wrote of it, in one form. It writes "tonight" for a book's
// "to-night", and "£200" for "two hundred pounds", so every amount is the word 0: that one is said is seen, not which.
func comparable(line, heard string) (string, string) {
	heard = plainWords(inFigures.ReplaceAllString(heard, " 0 "))
	line = hyphened.ReplaceAllStringFunc(line, func(word string) string {
		if joined := strings.ReplaceAll(word, "-", ""); strings.Contains(" "+heard+" ", " "+plainWords(joined)+" ") {
			return joined
		}
		return word
	})
	return plainWords(inFigures.ReplaceAllString(line, " 0 ")), heard
}

// wordsHeard is the share of a line's words that were heard, or that its paragraphs have, each as often as it is said.
func wordsHeard(line, heard string) float64 {
	line, heard = comparable(line, heard)
	left, said := strings.Fields(heard), strings.Fields(line)
	found := 0
	for _, word := range said {
		if at := slices.Index(left, word); at >= 0 {
			left = slices.Delete(left, at, at+1)
			found++
		}
	}
	if len(said) == 0 {
		return 1
	}
	return float64(found) / float64(len(said))
}

// timesHeard is how often a line is in what was heard.
func timesHeard(line, heard string) int {
	line, heard = comparable(line, heard)
	if line == "" {
		return 0
	}
	apart := func(s string) string { return " " + strings.ReplaceAll(s, " ", "  ") + " " }
	return strings.Count(apart(heard), apart(line))
}

// sound is what is heard in a stored clip or recording, as a WAV file of one channel, made with more of FFmpeg's options.
func (st *Studio) sound(ctx context.Context, of artifact.ID, options ...string) (data []byte, err error) {
	err = st.stored(ctx, []artifact.ID{of}, func(folder string) error {
		const wav = "sound.wav"
		// Without the date and the encoder's name in it, the same sound is the same file.
		args := append([]string{"-i", of.DigestHex(), "-vn", "-ac", "1", "-c:a", "pcm_s16le", "-map_metadata", "-1", "-fflags", "+bitexact"}, options...)
		if _, err := ffmpeg(ctx, folder, append(args, wav)...); err != nil {
			return err
		}
		data, err = os.ReadFile(filepath.Join(folder, wav))
		return err
	})
	return data, err
}

// voice is as much of a stored recording as a model takes for a voice, with one channel, since a model refuses two. A
// recording that has no more is sent as it is: the WAV file made of it is the same file.
func (st *Studio) voice(ctx context.Context, sha256 string, options ...string) (artifact.ID, error) {
	recording, err := artifact.ParseID("file:sha256:" + sha256)
	if err != nil {
		return recording, err
	}
	data, err := st.sound(ctx, recording, append(options, "-t", fmt.Sprint(limitsNow().VoiceSeconds.Value))...)
	if err != nil {
		return recording, err
	}
	return st.keepFile(ctx, data, "audio/wav")
}
