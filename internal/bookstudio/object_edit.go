package bookstudio

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/recipe"
)

type objectEdit struct {
	Preset      string                 `json:"preset,omitzero" says:"Image-to-image section for repainting a still selection at source resolution."`
	Strength    *float64               `json:"strength,omitzero" says:"Share of the denoising schedule for a repaint, above 0 through 1."`
	Detail      *int                   `json:"detail,omitzero" says:"Whole magnification around a saved still selection, from 1 (full image) to the largest that fits the mask."`
	Finish      string                 `json:"finish,omitzero" says:"Restyle the project image (restyle), keep a larger editor canvas (upscale) or refine an approved enhancement at exactly its size (refine)."`
	Extend      *media.CanvasExtension `json:"extend,omitzero" says:"Crop negative margins, then generate positive margins around the protected remainder."`
	Remove      bool                   `json:"remove,omitzero" says:"Clear the selection to the surrounding surface color before generation."`
	ColorOnly   bool                   `json:"color_only,omitzero" says:"Use a still editor on the first selected frame and transfer only its hue change to the tracked clip."`
	Recipe      artifact.ID            `json:"recipe,omitzero" says:"An image reference editor or source clip editor listed by /generation/capabilities."`
	Instruction string                 `json:"instruction,omitzero" says:"Describe the change, replacement or removal."`
	Replacement artifact.ID            `json:"replacement,omitzero" says:"Optional second image reference for a still, or a picture to place in the tracked box or background before video editing."`
	Seed        int                    `json:"seed,omitzero"`
}

func (e *objectEdit) wholeImage() bool {
	return e != nil && (e.Extend != nil || e.Finish != "")
}

// Use the same recipe ID for the shape lookup and the actual draw. A
// text-only generator cannot silently take the place of a missing editor.
func (st *Studio) editor(ctx context.Context, edit objectEdit, task recipe.Task) (map[string]media.Control, error) {
	if edit.Recipe.Kind() != artifact.KindRecipe || strings.TrimSpace(edit.Instruction) == "" || edit.Seed < 0 {
		return nil, errors.New("choose an editor, an instruction and a nonnegative seed")
	}
	raw, _, err := st.send(ctx, "/generation/capabilities", "", nil)
	if err != nil {
		return nil, err
	}
	var list []struct {
		Task     recipe.Task
		Recipe   artifact.ID
		Refusal  string
		Controls []media.Control
	}
	if err := json.Unmarshal(raw, &list); err != nil {
		return nil, err
	}
	for _, c := range list {
		if c.Recipe == edit.Recipe && c.Task == task && c.Refusal == "" {
			slots := make(map[string]media.Control, len(c.Controls))
			for _, v := range c.Controls {
				slots[v.Name] = v
			}
			return slots, nil
		}
	}
	return nil, errors.New("the selected editor is unavailable for this source")
}

func editImage(data []byte) (image.Image, error) {
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil || cfg.Height <= 0 || cfg.Width <= 0 || cfg.Width > artifact.MaxContentBytes/4/cfg.Height {
		return nil, errors.Join(err, errors.New("choose an image that fits in one decoded file"))
	}
	pic, _, err := image.Decode(bytes.NewReader(data))
	return pic, err
}

func pngPicture(pic image.Image) ([]byte, error) {
	var b bytes.Buffer
	err := png.Encode(&b, pic)
	return b.Bytes(), err
}

func (st *Studio) stillAlternate(ctx context.Context, original, edited []byte, selection *TrackedSelection, ask askAlternate, preview *alternatePreview) (artifact.ID, error) {
	edit := ask.Object
	before, err := editImage(original)
	if err != nil {
		return artifact.ID{}, err
	}
	var mask *image.Alpha
	detail, multiple := 1, 1
	var repaint pictureRequest
	var extend *media.CanvasExtension
	if edit != nil {
		extend = edit.Extend
		if edit.Preset != "" {
			repaint, multiple, err = st.repaintRequest(ctx, *edit)
			if err != nil {
				return artifact.ID{}, err
			}
		}
		if edit.Detail != nil {
			detail = *edit.Detail
		}
		if edit.Finish != "" {
			out, err := st.editPicture(ctx, *edit, before, ask.Source)
			if err != nil {
				return artifact.ID{}, err
			}
			return st.keepPicture(ctx, out)
		}
	}
	if extend == nil {
		size := before.Bounds().Size()
		mask, err = st.selectionMask(ctx, *selection, 0, size.X, size.Y)
		if err != nil {
			return artifact.ID{}, err
		}
	}
	generate := func(reference image.Image) (image.Image, error) {
		if edit == nil {
			cfg, _, err := image.DecodeConfig(bytes.NewReader(edited))
			if err != nil || image.Pt(cfg.Width, cfg.Height) != before.Bounds().Size() {
				return nil, errors.Join(err, errors.New("the edited picture must have the source dimensions"))
			}
			result, _, err := image.Decode(bytes.NewReader(edited))
			return result, err
		}
		if edit.Preset != "" {
			repaint.Width, repaint.Height = reference.Bounds().Dx(), reference.Bounds().Dy()
			id, err := st.keepPicture(ctx, reference)
			if err != nil {
				return nil, err
			}
			repaint.Image = id
			return st.renderEdit(ctx, repaint)
		}
		if edit.Remove {
			guide := image.NewNRGBA(before.Bounds())
			draw.Draw(guide, guide.Rect, before, guide.Rect.Min, draw.Src)
			if _, err := removalGuide(guide, mask, false); err != nil {
				return nil, err
			}
			reference = guide.SubImage(reference.Bounds())
		}
		return st.editPicture(ctx, *edit, reference, artifact.ID{})
	}
	var out image.Image
	if detail == 1 && multiple == 1 {
		out, err = media.MaskedComposite(before, mask, extend, generate)
	} else {
		out, err = media.MaskedCompositeAtDetail(before, mask, extend, detail, multiple, generate)
	}
	if err != nil {
		return artifact.ID{}, err
	}
	if preview != nil {
		if extend != nil {
			preview.Selection, err = st.frameSelection(ctx, selection, *extend, ask.Source, artifact.ID{}, nil)
		} else {
			stats, compareErr := media.RegionChange(before, out, mask)
			preview.Changes, err = &stats, compareErr
		}
		if err != nil {
			return artifact.ID{}, err
		}
	}
	return st.keepPicture(ctx, out)
}

func (st *Studio) readPicture(ctx context.Context, id artifact.ID) (image.Image, error) {
	data, _, err := st.file(ctx, id)
	if err != nil {
		return nil, err
	}
	return editImage(data)
}

func (st *Studio) savedRegionChange(ctx context.Context, a Alternate, selection TrackedSelection) (media.RegionStats, error) {
	before, err := st.readPicture(ctx, a.Source)
	if err != nil {
		return media.RegionStats{}, err
	}
	after, err := st.readPicture(ctx, a.Picture)
	if err != nil {
		return media.RegionStats{}, err
	}
	if a.Inputs.Request.Background {
		selection.Inverted = !selection.Inverted
	}
	size := before.Bounds().Size()
	mask, err := st.selectionMask(ctx, selection, 0, size.X, size.Y)
	if err != nil {
		return media.RegionStats{}, err
	}
	return media.RegionChange(before, after, mask)
}

func (st *Studio) keepPicture(ctx context.Context, out image.Image) (artifact.ID, error) {
	data, err := pngPicture(out)
	if err != nil {
		return artifact.ID{}, err
	}
	return st.keepFile(ctx, data, media.PNGMediaType)
}

func (st *Studio) repaintRequest(ctx context.Context, e objectEdit) (pictureRequest, int, error) {
	slots, err := st.editor(ctx, e, recipe.TaskImageGen)
	if err != nil {
		return pictureRequest{}, 0, err
	}
	preset := slots["preset"]
	shows := preset.Shows[e.Preset]
	multiple := preset.CanvasMultiples[e.Preset]
	w, h := slots["width"].Bounds, slots["height"].Bounds
	if !slices.Contains(preset.Choices, e.Preset) || !slices.Contains(shows, "image") || !slices.Contains(shows, "denoise") ||
		slots["image"].Type != media.ControlArtifact || slots["image"].Media != "image" || slots["denoise"].Type != media.ControlNumber ||
		slots["sharpen"].Type != media.ControlObject || w == nil || h == nil || w.Step <= 0 || w.Step != h.Step || multiple <= 0 || multiple%w.Step != 0 {
		return pictureRequest{}, 0, errors.New("choose a repaint section with a picture, denoise, sharpening and canvas alignment")
	}
	var settings struct{ Sharpen media.Sharpening }
	if err := json.Unmarshal(preset.Settings[e.Preset], &settings); err != nil {
		return pictureRequest{}, 0, err
	}
	settings.Sharpen.Alpha = 0
	if err := settings.Sharpen.Validate(); err != nil {
		return pictureRequest{}, 0, err
	}
	return pictureRequest{Model: e.Recipe.String(), Prompt: e.Instruction, Seed: int64(e.Seed), Preset: e.Preset, Denoise: *e.Strength, Sharpen: &settings.Sharpen}, multiple, nil
}

type askDifferenceMask struct {
	Source    artifact.ID `json:"source"`
	Picture   artifact.ID `json:"picture" says:"Whole-image edit at the original size."`
	Editor    objectEdit  `json:"editor" says:"Editor used for the resize-only control."`
	Threshold *float64    `json:"threshold,omitzero" says:"Select changes above this many channel levels after removing global drift. Omit to measure the resize floor."`
}

func (st *Studio) differenceMask(ctx context.Context, ask askDifferenceMask) (any, error) {
	before, err := st.readPicture(ctx, ask.Source)
	if err != nil {
		return nil, err
	}
	after, err := st.readPicture(ctx, ask.Picture)
	if err != nil {
		return nil, err
	}
	canvas := before.Bounds().Size()
	if ask.Threshold == nil {
		canvas, err = st.referenceCanvas(ctx, ask.Editor, canvas)
		if err != nil {
			return nil, err
		}
	}
	mask, threshold, err := media.DifferenceMask(before, after, canvas, ask.Threshold)
	if err != nil {
		return nil, err
	}
	id, err := st.keepPicture(ctx, mask)
	return struct {
		Raster    artifact.ID `json:"raster"`
		Threshold float64     `json:"threshold"`
	}{id, threshold}, err
}

func (st *Studio) referenceCanvas(ctx context.Context, e objectEdit, size image.Point) (image.Point, error) {
	slots, err := st.editor(ctx, e, recipe.TaskImageGen)
	if err != nil {
		return image.Point{}, err
	}
	w, h := slots["width"].Bounds, slots["height"].Bounds
	if slots["reference_1"].Media != "image" || e.Replacement.Valid() && slots["reference_2"].Media != "image" || w == nil || h == nil || w.Step != h.Step {
		return image.Point{}, errors.New("choose a picture editor with enough image reference slots and a declared canvas")
	}
	// Fit the entire first reference to the editor's native pixel budget.
	// The reference and the generated canvas must agree before sampling.
	area := w.Default * h.Default
	height, width, err := media.ResizeAligned(size.Y, size.X, w.Step, area, area)
	if err != nil {
		return image.Point{}, err
	}
	if width > artifact.MaxContentBytes/4/height {
		return image.Point{}, errors.New("reference canvas is too large")
	}
	return image.Pt(width, height), nil
}

func (st *Studio) editPicture(ctx context.Context, e objectEdit, source image.Image, original artifact.ID) (image.Image, error) {
	size := source.Bounds().Size()
	canvas, err := st.referenceCanvas(ctx, e, size)
	if err != nil {
		return nil, err
	}
	width, height := canvas.X, canvas.Y
	if e.Finish == "upscale" && (width <= size.X || height <= size.Y) {
		return nil, errors.New("choose an editor with a larger canvas to upscale this picture")
	}
	req := pictureRequest{Model: e.Recipe.String(), Prompt: e.Instruction, Width: width, Height: height, Seed: int64(e.Seed)}
	add := func(pic image.Image, label string) error {
		data, err := pngPicture(pic)
		if err != nil {
			return err
		}
		id, err := st.keepFile(ctx, data, media.PNGMediaType)
		if err != nil {
			return err
		}
		req.From = append(req.From, reference{Role: "identity_ref", Label: label, SHA256: id.DigestHex()})
		return nil
	}
	if e.Finish == "refine" {
		if size != image.Pt(width, height) || !original.Valid() {
			return nil, errors.New("choose a refinement editor that matches the enhanced image dimensions")
		}
		req.From = append(req.From, reference{Role: "identity_ref", Label: "source", SHA256: original.DigestHex()})
	} else {
		if size != image.Pt(width, height) {
			source = media.ResizeBicubic(source, width, height)
		}
		if err := add(source, "source"); err != nil {
			return nil, err
		}
	}
	if e.Replacement.Valid() {
		pic, err := st.readPicture(ctx, e.Replacement)
		if err != nil {
			return nil, err
		}
		if err := add(pic, "replacement"); err != nil {
			return nil, err
		}
	}
	out, err := st.renderEdit(ctx, req)
	if err != nil {
		return nil, err
	}
	if e.Finish == "upscale" || size == out.Bounds().Size() {
		return out, nil
	}
	return media.ResizeBicubic(out, size.X, size.Y), nil
}

func (st *Studio) renderEdit(ctx context.Context, req pictureRequest) (image.Image, error) {
	made, err := st.generate(ctx, "/v1/images/generations", req)
	if err != nil {
		return nil, err
	}
	out, err := st.readPicture(ctx, made.id)
	if err != nil || out.Bounds().Size() != image.Pt(req.Width, req.Height) {
		return nil, errors.Join(err, errors.New("editor changed the image canvas"))
	}
	return out, nil
}

func (s *TrackedSelection) visibleFrames(frames int) (int, int) {
	frame := func(at float64) int {
		return sort.Search(frames, func(i int) bool { return float64(i)/float64(frames) >= at })
	}
	start, end := frames, 0
	for i, k := range s.Keys {
		if k.Occluded {
			continue
		}
		until := s.To
		if i+1 < len(s.Keys) {
			until = s.Keys[i+1].At
		}
		if a, b := frame(k.At), frame(until); a < b {
			start = min(start, a)
			end = max(end, b)
		}
	}
	return start, end
}

// A still editor can give a clip one consistent hue without having to
// regenerate motion or rediscover the subject after each occlusion.
// Rotate the chroma of the original, keeping luma and local variation.
// The ordinary final mask still protects hands and unselected frames.
func (st *Studio) clipHue(ctx context.Context, e objectEdit, dir string, s *TrackedSelection, src media.MP4Shape) (string, error) {
	start, end := s.visibleFrames(src.Frames)
	if start >= end {
		return "", errors.New("select a visible source frame to recolor")
	}
	filter := fmt.Sprintf("trim=start_frame=%d:end_frame=%d", start, start+1)
	if _, err := ffmpeg(ctx, dir, "-i", "source.mp4", "-vf", filter, "-frames:v", "1", "reference.png"); err != nil {
		return "", err
	}
	raw, err := os.ReadFile(filepath.Join(dir, "reference.png"))
	if err != nil {
		return "", err
	}
	before, err := editImage(raw)
	if err != nil {
		return "", err
	}
	after, err := st.editPicture(ctx, e, before, artifact.ID{})
	if err != nil {
		return "", err
	}
	mask := s.MaskAt(float64(start)/float64(src.Frames), src.Width, src.Height)
	hue := func(pic image.Image) (float64, error) {
		var u, v int64
		for i, a := range mask.Pix {
			if a == 0 {
				continue
			}
			r, g, b, _ := pic.At(i%src.Width, i/src.Width).RGBA()
			_, cb, cr := color.RGBToYCbCr(uint8(r>>8), uint8(g>>8), uint8(b>>8))
			u += int64(cb) - 128
			v += int64(cr) - 128
		}
		if u == 0 && v == 0 {
			return 0, errors.New("choose a colored object and a colored result to transfer hue")
		}
		return math.Atan2(float64(v), float64(u)), nil
	}
	a, err := hue(before)
	if err != nil {
		return "", err
	}
	b, err := hue(after)
	if err != nil {
		return "", err
	}
	return "hue=H=" + strconv.FormatFloat(b-a, 'f', -1, 64) + ",", nil
}

// Spend the editor's resolution on the moving guide. One fixed crop keeps
// the source motion, even when part or all of the box is hidden. The union
// of key boxes contains their interpolations. A brush can paint beyond the
// box, so keep the full view for those tracks.
func (s *TrackedSelection) guideView(src media.MP4Shape) image.Rectangle {
	full := image.Rect(0, 0, src.Width, src.Height)
	pixel := func(p MaskPoint) MaskPoint {
		return MaskPoint{p.X * float64(src.Width), p.Y * float64(src.Height)}
	}
	var track image.Rectangle
	for _, k := range s.Keys {
		for _, stroke := range k.Strokes {
			switch stroke.Tool {
			case "paint":
				return full
			case "box":
				track = track.Union(rasterBox(pixel(stroke.Points[0]), pixel(stroke.Points[1])))
			}
		}
	}
	// Choose the largest whole zoom with room for a neighbouring 2x2
	// chroma sample on each side. Both crop and inverse sit on that grid.
	bounds := track.Inset(-2)
	zoom := min(src.Width/bounds.Dx(), src.Height/bounds.Dy())
	if zoom < 2 {
		return full
	}
	w, h := src.Width/zoom&^1, src.Height/zoom&^1
	x := min(src.Width-w, max(0, (track.Min.X+track.Max.X-w)/2)) &^ 1
	y := min(src.Height-h, max(0, (track.Min.Y+track.Max.Y-h)/2)) &^ 1
	return image.Rect(x, y, x+w, y+h)
}

// Feed exactly one model frame per selected source frame. Reclock by
// index in both directions so an editor with a lower FPS never drops a
// hand crossing. Only the last frame is repeated to complete a chunk.
func (st *Studio) editClip(ctx context.Context, e objectEdit, dir string, s *TrackedSelection, src media.MP4Shape) ([]byte, string, error) {
	slots, err := st.editor(ctx, e, recipe.TaskVideoGen)
	if err != nil {
		return nil, "", err
	}
	control := slots["source_artifact"]
	fit := control.Shape
	if control.Media != "video" || fit == nil || min(fit.Width, fit.Height, fit.Rate, fit.MinFrames, fit.Step) <= 0 {
		return nil, "", errors.New("choose a source clip editor with a declared frame grid")
	}
	start, end := s.visibleFrames(src.Frames)
	count := end - start
	if count < 1 || count > fit.MaxFrames {
		return nil, "", fmt.Errorf("select between one and %d source frames including intervening occlusions", fit.MaxFrames)
	}
	n := fit.MinFrames + (max(0, count-fit.MinFrames)+fit.Step-1)/fit.Step*fit.Step
	if n > fit.MaxFrames {
		return nil, "", errors.New("the selection does not fit a whole editor chunk")
	}
	full := image.Rect(0, 0, src.Width, src.Height)
	view := full
	guided := e.Replacement.Valid() || e.Remove
	// A small replacement needs detail. For removal preserve scene context
	// so the model sees which surface should continue under the mask.
	if e.Replacement.Valid() && !s.Inverted {
		view = s.guideView(src)
	}
	// Letterbox to the trained aspect. Keep the offsets and edges on
	// chroma boundaries so the exact inverse crop exists in 4:2:0.
	w, h := fit.Width, fit.Height
	if view.Dx()*h > view.Dy()*w {
		h = view.Dy() * w / view.Dx()
	} else {
		w = view.Dx() * h / view.Dy()
	}
	w, h = w&^1, h&^1
	if w == 0 || h == 0 {
		return nil, "", errors.New("the source aspect does not fit the editor")
	}
	left, top := (fit.Width-w)/2&^1, (fit.Height-h)/2&^1
	args := []string{"-i", "source.mp4"}
	graph := fmt.Sprintf("[0:v]trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS", start, end)
	var guide io.Reader
	if guided {
		if src.Width > artifact.MaxContentBytes/4/src.Height {
			return nil, "", errors.New("choose an RGBA canvas that fits one file")
		}
		stream := &maskStream{selection: s, shape: src, index: start, end: end}
		if e.Remove {
			frame := image.NewNRGBA(image.Rect(0, 0, src.Width, src.Height))
			stream.render = func(mask *image.Alpha, _ image.Rectangle) ([]byte, error) {
				return removalGuide(frame, mask, true)
			}
			closeInput := stream.withSource(ctx, dir, "rgba", frame.Pix)
			defer closeInput()
		} else {
			for _, k := range s.Keys {
				if !s.Inverted && !k.Occluded && k.Strokes[0].Tool != "box" {
					return nil, "", errors.New("start each visible mask with a box to position the replacement")
				}
			}
			data, _, err := st.file(ctx, e.Replacement)
			if err != nil {
				return nil, "", err
			}
			pic, err := editImage(data)
			if err != nil {
				return nil, "", err
			}
			stream.render = guideFrames(pic)
		}
		guide = stream
		args = append(args, "-f", "rawvideo", "-pix_fmt", "rgba", "-video_size", fmt.Sprintf("%dx%d", src.Width, src.Height), "-framerate", strconv.Itoa(src.FPS), "-i", "pipe:0")
		graph += "[base];[base][1:v]overlay=shortest=1"
		if view != full {
			graph += fmt.Sprintf(",crop=%d:%d:%d:%d", view.Dx(), view.Dy(), view.Min.X, view.Min.Y)
		}
	}
	// Drop the old frame duration on both clock changes. Otherwise a slow
	// source can make FFmpeg duplicate the final frame at the faster rate.
	graph += fmt.Sprintf(",scale=%d:%d%s,pad=%d:%d:%d:%d,setsar=1,tpad=stop_mode=clone:stop=%d,settb=1/%d,setpts=N:strip_fps=1[v]", w, h, media.ResizeSiting, fit.Width, fit.Height, left, top, n-count, fit.Rate)
	args = append(args, "-filter_complex", graph, "-map", "[v]", "-r", strconv.Itoa(fit.Rate), "-c:v", "libx264", "-crf", "0", "input.mp4")
	_, err = ffmpegInput(ctx, dir, guide, args...)
	if err != nil {
		return nil, "", err
	}
	want := media.MP4Shape{Width: fit.Width, Height: fit.Height, FPS: fit.Rate, Frames: n}
	check := func(data []byte) error {
		grid, err := media.MP4FrameGrid(data)
		if err != nil || grid != want {
			return errors.Join(err, fmt.Errorf("editor grid %+v, expected %+v", grid, want))
		}
		return nil
	}
	input, err := os.ReadFile(filepath.Join(dir, "input.mp4"))
	if err != nil {
		return nil, "", err
	}
	if err := check(input); err != nil {
		return nil, "", err
	}
	id, err := st.keepFile(ctx, input, media.MP4MediaType)
	if err != nil {
		return nil, "", err
	}
	made, err := st.generate(ctx, "/v1/videos/generations", map[string]any{"model": e.Recipe, "prompt": e.Instruction, "source_artifact": id, "seed": e.Seed, "format": "mp4"})
	if err != nil {
		return nil, "", err
	}
	data, kind, err := st.file(ctx, made.id)
	if err != nil || kind != media.MP4MediaType {
		return nil, "", errors.Join(err, errors.New("the editor must return an MP4"))
	}
	if err := check(data); err != nil {
		return nil, "", err
	}
	align := fmt.Sprintf("trim=end_frame=%d,crop=%d:%d:%d:%d,scale=%d:%d%s,", count, w, h, left, top, view.Dx(), view.Dy(), media.ResizeSiting)
	if view != full {
		align += fmt.Sprintf("pad=%d:%d:%d:%d,", src.Width, src.Height, view.Min.X, view.Min.Y)
	}
	align += fmt.Sprintf("tpad=start=%d:stop=%d,settb=1/%d,setpts=N:strip_fps=1,", start, src.Frames-end, src.FPS)
	return data, align, nil
}

// A source-only editor otherwise sees the object intact, with no indication
// of which instance to remove. Use the median just outside the mask so a
// narrow foreground crossing doesn't tint the entire guide. The editor
// still supplies every delivered pixel inside the selection.
func removalGuide(frame *image.NRGBA, mask *image.Alpha, overlay bool) ([]byte, error) {
	var histogram [3][256]int
	width := mask.Stride
	samples, selected := 0, 0
	for i, a := range mask.Pix {
		if a != 0 {
			selected++
			continue
		}
		if overlay {
			frame.Pix[4*i+3] = 0
		}
		if i >= width && mask.Pix[i-width] != 0 || i+width < len(mask.Pix) && mask.Pix[i+width] != 0 ||
			i%width > 0 && mask.Pix[i-1] != 0 || i%width < width-1 && mask.Pix[i+1] != 0 {
			for j := range histogram {
				histogram[j][frame.Pix[4*i+j]]++
			}
			samples++
		}
	}
	if selected == 0 {
		return frame.Pix, nil
	}
	if samples == 0 {
		return nil, errors.New("leave some surrounding background visible for guided removal")
	}
	fill := [4]byte{3: 255}
	for j := range histogram {
		count := 0
		for v, n := range histogram[j] {
			count += n
			if count > samples/2 {
				fill[j] = byte(v)
				break
			}
		}
	}
	for i, a := range mask.Pix {
		if a != 0 {
			copy(frame.Pix[4*i:], fill[:])
		}
	}
	return frame.Pix, nil
}

// A clip editor sees a single source. Place the replacement in that
// source under the moving mask, preserving alpha and holes in the mask.
func guideFrames(replacement image.Image) func(*image.Alpha, image.Rectangle) ([]byte, error) {
	var frame *image.NRGBA
	b := replacement.Bounds()
	return func(mask *image.Alpha, box image.Rectangle) ([]byte, error) {
		if frame == nil {
			frame = image.NewNRGBA(mask.Rect)
		} else {
			clear(frame.Pix)
		}
		for y := box.Min.Y; y < box.Max.Y; y++ {
			for x := box.Min.X; x < box.Max.X; x++ {
				if mask.AlphaAt(x, y).A != 0 {
					frame.Set(x, y, replacement.At(b.Min.X+(x-box.Min.X)*b.Dx()/box.Dx(), b.Min.Y+(y-box.Min.Y)*b.Dy()/box.Dy()))
				}
			}
		}
		return frame.Pix, nil
	}
}
