package bookstudio

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/png"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
)

// A candidate is an aligned output from an editor, not the portrait,
// garment or prop that guided it. Only pixels inside the saved mask enter
// the alternate. The decision to use the result is a separate project edit.
type askAlternate struct {
	Changes    bool                    `json:"changes,omitzero" says:"Include change counts for a masked still or the selection outcome for a framed still."`
	Film       string                  `json:"film"`
	Revision   int                     `json:"revision"`
	Source     artifact.ID             `json:"source"`
	Background bool                    `json:"background,omitzero" says:"Protect the selected subject and edit its surroundings. Foreground strokes and hidden frames stay protected."`
	Candidate  artifact.ID             `json:"candidate,omitzero" says:"An already aligned take."`
	Hold       bool                    `json:"hold,omitzero" says:"Carry the first visible selection through its tracked boxes, leaving the rest of the video in motion."`
	Enhance    *media.StillEnhancement `json:"enhance,omitzero" says:"Preview cleanup, enlargement or detail synthesis on the current project image."`
	Object     *objectEdit             `json:"object,omitzero" says:"Ask a local editor to change the selected object instead of supplying an aligned take."`
	Character  *characterEdit          `json:"character,omitzero" says:"Transfer a frontal performance to a saved presenter under the tracked mask."`
	Wardrobe   *wardrobeEdit           `json:"wardrobe,omitzero" says:"Fit a garment image to a tracked video mask. Protect hands and foreground with protect strokes."`
}

func (ask askAlternate) selection(p Production) (*TrackedSelection, error) {
	s := find(p.Selections, func(s *TrackedSelection) bool { return s.Source == ask.Source })
	choices := 0
	for _, supplied := range []bool{ask.Candidate.Valid(), ask.Object != nil, ask.Character != nil, ask.Wardrobe != nil, ask.Enhance != nil, ask.Hold} {
		if supplied {
			choices++
		}
	}
	if e := ask.Enhance; e != nil {
		if choices != 1 || ask.Background || !ask.Source.Valid() || ask.Source != p.Still {
			return nil, errors.New("choose a supported finish on the current project image alone")
		}
		return nil, validateEnhancement(*e)
	}
	whole := ask.Object.wholeImage()
	if ask.Background && (whole || ask.Character != nil || ask.Wardrobe != nil || ask.Hold) {
		return nil, errors.New("choose an aligned take or a masked object editor for the background")
	}
	if choices != 1 || ask.Candidate == ask.Source || (s == nil && !whole) {
		return nil, errors.New("choose a saved selection and one edit or aligned take")
	}
	if e := ask.Object; e != nil && (e.Preset != "" || e.Strength != nil) {
		if whole || !s.Still || e.Remove || e.Replacement.Valid() || e.Preset == "" || e.Strength == nil || !(*e.Strength > 0 && *e.Strength <= 1) {
			return nil, errors.New("choose a repaint preset and strength above 0 through 1 for a still selection without a replacement")
		}
	}
	if e := ask.Object; e != nil && e.Detail != nil && (whole || !s.Still || *e.Detail < 1) {
		return nil, errors.New("choose a positive whole detail for a still selection")
	}
	if whole {
		e := ask.Object
		if ask.Source != p.Still || e.Remove || e.Replacement.Valid() || e.ColorOnly ||
			e.Finish != "" && (e.Extend != nil || !slices.Contains([]string{"restyle", "upscale", "refine"}, e.Finish)) {
			return nil, errors.New("choose one of extend, restyle, upscale or refine for the project image")
		}
		if e.Finish == "refine" && !slices.ContainsFunc(p.Alternates, func(a Alternate) bool {
			return a.Kind == "still" && a.Picture == ask.Source && a.Inputs != nil && a.Inputs.Request.Enhance != nil
		}) {
			return nil, errors.New("approve an enhanced project image before refining it")
		}
	} else if err := s.check(); err != nil {
		return nil, err
	}
	if ask.Hold && (s.Still || slices.ContainsFunc(s.Keys, func(k MaskKeyframe) bool {
		return !k.Occluded && k.Strokes[0].Tool != "box"
	})) {
		return nil, errors.New("to hold a region, start each visible video mask with a box")
	}
	if e := ask.Object; e != nil && e.Remove && (e.ColorOnly || e.Replacement.Valid()) {
		return nil, errors.New("guided removal takes an editor without a replacement picture")
	}
	if whole || s.Still {
		if ask.Character != nil || ask.Wardrobe != nil {
			return nil, errors.New("choose a video performance for character or wardrobe replacement")
		}
		if ask.Object != nil && ask.Object.ColorOnly {
			return nil, errors.New("color transfer takes a tracked clip")
		}
	}
	return s, nil
}

func validateEnhancement(e media.StillEnhancement) error {
	if e.Scale < 1 || e.Scale > 4 {
		return errors.New("choose an image scale between 1× and 4×")
	}
	switch e.Method {
	case "lanczos":
		if e.Scale == 1 || e != (media.StillEnhancement{Method: "lanczos", Scale: e.Scale}) {
			return errors.New("choose Lanczos at 2×, 3× or 4× without RTX effects")
		}
	case "rtx":
		if e.Creativity != nil {
			return errors.New("creativity applies only to ImageSR")
		}
		if e.Scale == 1 && (e.UpscaleLevel != "" || e.Denoise == 0 && e.Deblur == 0) {
			return errors.New("at original size choose noise reduction or deblur without an upscale quality")
		}
	case "imagesr":
		_, err := e.ImageSRLevel()
		return err
	default:
		return errors.New("choose Lanczos, NVIDIA RTX or Kandinsky ImageSR")
	}
	return nil
}

// A standalone finish uses the same validated operation as a project
// alternate. Record the settings beside the output without promoting it.
type askStillFinish struct {
	Source  artifact.ID            `json:"source"`
	Enhance media.StillEnhancement `json:"enhance"`
}

func (st *Studio) finishStill(ctx context.Context, ask askStillFinish) (artifact.ID, error) {
	id := ask.Source
	if !id.Valid() || id.Kind() != artifact.KindFile && id.Kind() != artifact.KindOutput {
		return artifact.ID{}, errors.New("choose a saved picture")
	}
	if err := validateEnhancement(ask.Enhance); err != nil {
		return artifact.ID{}, err
	}
	data, kind, err := st.file(ctx, id)
	if err != nil {
		return artifact.ID{}, err
	}
	if kind != media.PNGMediaType && kind != "image/jpeg" {
		return artifact.ID{}, errors.New("choose a PNG or JPEG picture")
	}
	result, err := st.enhancedPicture(ctx, data, &ask.Enhance)
	if err != nil {
		return artifact.ID{}, err
	}
	if err := ctx.Err(); err != nil {
		return artifact.ID{}, err
	}
	file, err := st.attachment(ctx, result, media.PNGMediaType)
	if err != nil {
		return artifact.ID{}, err
	}
	picture := file.Descriptor.ID
	record, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindCheckpoint, MediaType: artifact.JSONMediaType, Schema: "overgo/still-finish/v1"}, struct {
		Request askStillFinish `json:"request"`
		Picture artifact.ID    `json:"picture"`
	}{ask, picture})
	if err != nil {
		return artifact.ID{}, err
	}
	return picture, st.publishFinish(ctx, "bookstudio/still-finish/"+record.Descriptor.ID.String(), id, file, record)
}

func (st *Studio) enhancedPicture(ctx context.Context, original []byte, e *media.StillEnhancement) ([]byte, error) {
	source, err := editImage(original)
	if err != nil {
		return nil, err
	}
	if e.Method != "lanczos" {
		if st.FinishStill == nil {
			if e.Method == "imagesr" {
				return nil, errors.New("the local Kandinsky ImageSR is unavailable on this server. Choose Lanczos to enlarge the image")
			}
			return nil, errors.New("NVIDIA RTX image effects are unavailable on this server. Choose Lanczos to enlarge the image")
		}
		return st.FinishStill(ctx, source, *e)
	}
	out, err := media.EnlargeLanczos(ctx, source, e.Scale)
	if err != nil {
		return nil, err
	}
	return pngPicture(out)
}

func (st *Studio) alternate(ctx context.Context, ask askAlternate) (artifact.ID, error) {
	return st.previewAlternate(ctx, ask, nil)
}

type alternatePreview struct {
	Picture   artifact.ID        `json:"picture"`
	Changes   *media.RegionStats `json:"changes,omitzero"`
	Selection string             `json:"selection,omitzero"`
}

func (st *Studio) previewAlternate(ctx context.Context, ask askAlternate, preview *alternatePreview) (artifact.ID, error) {
	f, err := st.Film(ctx, ask.Film)
	if err != nil {
		return artifact.ID{}, err
	}
	if f.Revision != ask.Revision {
		return artifact.ID{}, ErrChanged
	}
	s, err := ask.selection(f.Production)
	if err != nil {
		return artifact.ID{}, err
	}
	if preview != nil && (ask.Object == nil || ask.Object.Extend == nil) && (ask.Enhance != nil || ask.Object.wholeImage() || !s.Still) {
		return artifact.ID{}, errors.New("change details require a masked or framed still")
	}
	if ask.Background {
		// Keep the saved selection and the edit's input snapshot in subject
		// coordinates. Only this render uses the complement.
		background := *s
		background.Inverted = !s.Inverted
		s = &background
	}
	if ask.Enhance != nil {
		return st.finishStill(ctx, askStillFinish{ask.Source, *ask.Enhance})
	}
	original, _, err := st.file(ctx, ask.Source)
	if err != nil {
		return artifact.ID{}, err
	}
	var edited []byte
	var kind string
	if ask.Candidate.Valid() {
		edited, kind, err = st.file(ctx, ask.Candidate)
		if err != nil {
			return artifact.ID{}, err
		}
	}
	if ask.Object.wholeImage() || s.Still {
		return st.stillAlternate(ctx, original, edited, s, ask, preview)
	}
	shape, err := media.MP4FrameGrid(original)
	if err != nil {
		return artifact.ID{}, err
	}
	if ask.Candidate.Valid() {
		candidate, err := media.MP4FrameGrid(edited)
		if err != nil || kind != media.MP4MediaType || candidate != shape {
			return artifact.ID{}, errors.Join(err, errors.New("match the original MP4 size, frame rate and frame count"))
		}
	}
	if shape.Width > artifact.MaxContentBytes/shape.Height {
		return artifact.ID{}, errors.New("one mask frame exceeds the artifact size limit")
	}
	var result artifact.ID
	err = st.stored(ctx, nil, func(dir string) error {
		if err := os.WriteFile(filepath.Join(dir, "source.mp4"), original, 0600); err != nil {
			return err
		}
		var align string
		if ask.Object != nil {
			if ask.Object.ColorOnly {
				edited = original
				align, err = st.clipHue(ctx, *ask.Object, dir, s, shape)
			} else {
				edited, align, err = st.editClip(ctx, *ask.Object, dir, s, shape)
			}
			if err != nil {
				return err
			}
		}
		// Keep the browser's YUV420 video and original audio packets.
		// Change shared chroma only under a fully selected 2x2 block.
		masks := &maskStream{selection: s, shape: shape, end: shape.Frames}
		args := []string{"-i", "source.mp4"}
		format, inputs := "gray", "[1:v]"+align+"format=yuv420p[b];[2:v]"
		if ask.Character != nil || ask.Wardrobe != nil || ask.Hold {
			if shape.Width > artifact.MaxContentBytes/4/shape.Height {
				return errors.New("choose an RGBA canvas that fits one file")
			}
			var closeInput func()
			if ask.Hold {
				err = masks.hold(ctx, dir)
			} else if ask.Character != nil {
				closeInput, err = st.characterFrames(ctx, f, dir, *ask.Character, masks)
			} else {
				closeInput, err = st.wardrobeFrames(ctx, dir, *ask.Wardrobe, masks)
			}
			if err != nil {
				return err
			}
			if closeInput != nil {
				defer closeInput()
			}
			format, inputs = "rgba", "[1:v]split[pic][alpha];[pic]format=yuv420p[b];[alpha]alphaextract,"
		} else {
			if err := os.WriteFile(filepath.Join(dir, "edited.mp4"), edited, 0600); err != nil {
				return err
			}
			args = append(args, "-i", "edited.mp4")
		}
		const half = "scale=iw/2:ih/2:flags=area,format=gray"
		chroma := half + ",lut=y='if(eq(val,255),255,0)'"
		if ask.Hold {
			// Match the soft luma edge only where all four pixels are selected.
			chroma = "split[alpha][cover];[alpha]" + half + "[soft];[cover]lut=y='if(gt(val,0),255,0)'," + half + "[covered];[soft][covered]blend=all_expr='if(eq(B,255),A,0)'"
		}
		graph := "[0:v]format=yuv420p[a];" + inputs + "split[full][half];[half]" + chroma + "[chroma];[full][chroma]mergeplanes=0x001010:yuv420p[m];[a][b][m]maskedmerge[v]"
		args = append(args, "-f", "rawvideo", "-pix_fmt", format, "-video_size", fmt.Sprintf("%dx%d", shape.Width, shape.Height), "-framerate", strconv.Itoa(shape.FPS), "-i", "pipe:0", "-filter_complex", graph, "-map", "[v]", "-map", "0:a?", "-c:a", "copy", "-c:v", "libx264", "-crf", "0", "alternate.mp4")
		_, err := ffmpegInput(ctx, dir, masks, args...)
		if err != nil {
			return err
		}
		data, err := os.ReadFile(filepath.Join(dir, "alternate.mp4"))
		if err != nil {
			return err
		}
		got, err := media.MP4FrameGrid(data)
		if err != nil || got != shape {
			return errors.Join(err, errors.New("the mask changed the original video clock or dimensions"))
		}
		result, err = st.keepFile(ctx, data, media.MP4MediaType)
		return err
	})
	return result, err
}

// FFmpeg pulls one raster at a time, including empty masks during occlusions.
type maskStream struct {
	selection  *TrackedSelection
	shape      media.MP4Shape
	index, end int
	pixels     []byte
	render     func(*image.Alpha, image.Rectangle) ([]byte, error)
}

func (m *maskStream) Read(p []byte) (int, error) {
	if len(m.pixels) == 0 {
		if m.index == m.end {
			return 0, io.EOF
		}
		mask, box := m.selection.raster(float64(m.index)/float64(m.shape.Frames), m.shape.Width, m.shape.Height)
		m.pixels = mask.Pix
		if m.render != nil {
			var err error
			m.pixels, err = m.render(mask, box)
			if err != nil {
				return 0, err
			}
		}
		m.index++
	}
	n := copy(p, m.pixels)
	m.pixels = m.pixels[n:]
	return n, nil
}

// Use one frame of the same take. Neither a protected hand in the source
// nor a later foreground stroke may become part of the held picture.
func (m *maskStream) hold(ctx context.Context, dir string) error {
	g := m.shape
	first, end := m.selection.visibleFrames(g.Frames)
	if first+1 >= end {
		return errors.New("select at least two visible frames to hold")
	}
	mask, box := m.selection.raster(float64(first)/float64(g.Frames), g.Width, g.Height)
	if box.Empty() {
		return errors.New("choose a visible box on the first frame")
	}
	filter := fmt.Sprintf("select=eq(n\\,%d),format=rgba,crop=%d:%d:%d:%d", first, box.Dx(), box.Dy(), box.Min.X, box.Min.Y)
	var raw bytes.Buffer
	if err := decodeSource(ctx, dir, &raw, filter, 1, "rgba", 4*box.Dx()*box.Dy()); err != nil {
		return err
	}
	patch := &image.RGBA{Pix: raw.Bytes(), Stride: 4 * box.Dx(), Rect: box.Sub(box.Min)}
	for y := range box.Dy() {
		for x := range box.Dx() {
			if mask.AlphaAt(box.Min.X+x, box.Min.Y+y).A == 0 {
				i := patch.PixOffset(x, y)
				clear(patch.Pix[i : i+4])
			}
		}
	}
	out := image.NewNRGBA(mask.Rect)
	used := false
	m.render = func(mask *image.Alpha, target image.Rectangle) ([]byte, error) {
		clear(out.Pix)
		if m.index > first {
			w, h := target.Dx(), target.Dy()
			// Fade the outer sixth into moving skin, inside the selection.
			border := max(1, min(w, h)/6)
			for y := range h {
				for x := range w {
					at := target.Min.Add(image.Pt(x, y))
					if mask.AlphaAt(at.X, at.Y).A == 0 {
						continue
					}
					c := sampleCutout(patch, (float64(x)+media.RasterSampleCenter)/float64(w), (float64(y)+media.RasterSampleCenter)/float64(h))
					edge := min(x, y, w-1-x, h-1-y)
					c.A = uint8(int(c.A) * min(edge, border) / border)
					out.SetNRGBA(at.X, at.Y, c)
					used = used || c.A != 0
				}
			}
		}
		if !used && m.index+1 == end {
			return nil, errors.New("select a visible region to hold across frames")
		}
		return out.Pix, nil
	}
	return nil
}

func (stream *maskStream) decodePerformance(ctx context.Context, dir string, sink io.Writer, filter string, count int) error {
	return decodeSource(ctx, dir, sink, filter, count, "gray", stream.shape.Width*stream.shape.Height)
}

func decodeSource(ctx context.Context, dir string, sink io.Writer, filter string, count int, format string, frameBytes int) error {
	path, err := media.FFmpeg()
	if err != nil {
		return err
	}

	var log processcontrol.TailWriter
	r, err := processcontrol.Run(ctx, processcontrol.Command{Path: path, Dir: dir, Stdout: sink, Stderr: &log,
		Args: []string{"-v", "error", "-i", "source.mp4", "-vf", filter, "-frames:v", strconv.Itoa(count), "-fps_mode", "passthrough", "-pix_fmt", format, "-f", "rawvideo", "pipe:1"}})
	if err != nil || r.ExitCode != 0 || r.StdoutBytes != int64(count)*int64(frameBytes) {
		return errors.Join(err, fmt.Errorf("failed to read %d source frames: %s", count, log.Tail()))
	}
	return nil
}

// Read one source frame per mask, including empty masks during occlusions.
func (stream *maskStream) withSource(ctx context.Context, dir, format string, pixels []byte) func() {
	filter := fmt.Sprintf("trim=start_frame=%d:end_frame=%d", stream.index, stream.end)
	count := stream.end - stream.index
	read, write := io.Pipe()
	ctx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = write.CloseWithError(decodeSource(ctx, dir, write, filter, count, format, len(pixels)))
	}()
	render := stream.render
	stream.render = func(mask *image.Alpha, box image.Rectangle) ([]byte, error) {
		if _, err := io.ReadFull(read, pixels); err != nil {
			return nil, errors.Join(err, errors.New("incomplete source frame"))
		}
		// An exit failure after the last complete plane is still a failure.
		if stream.index+1 == stream.end {
			if _, err := io.Copy(io.Discard, read); err != nil {
				return nil, err
			}
		}
		return render(mask, box)
	}
	return func() { cancel(); _ = read.Close(); <-done }
}

func (stream *maskStream) performance(ctx context.Context, dir string, paint func(*image.NRGBA, *image.Gray, *image.Alpha, image.Rectangle) error) func() {
	grid := stream.shape
	out := image.NewNRGBA(image.Rect(0, 0, grid.Width, grid.Height))
	current := image.NewGray(out.Rect)
	painted := false
	stream.render = func(mask *image.Alpha, box image.Rectangle) ([]byte, error) {
		clear(out.Pix)
		if bytes.IndexByte(mask.Pix, 255) >= 0 {
			if err := paint(out, current, mask, box); err != nil {
				return nil, err
			}
			painted = true
		} else if !painted && stream.index+1 == grid.Frames {
			return nil, errors.New("select a visible mask on at least one video frame")
		}
		return out.Pix, nil
	}
	return stream.withSource(ctx, dir, "gray", current.Pix)
}

// Alternate applies only to one use of one source. A retake or another
// shot using the same source keeps its own picture. A blank shot keeps an
// edited upload in the project library without changing the timeline.
type Alternate struct {
	Inputs  *alternateInputs `json:"inputs,omitzero"`
	Source  artifact.ID      `json:"source"`
	Picture artifact.ID      `json:"picture"`
	Kind    string           `json:"kind" says:"Person, object, background or wardrobe for a masked take, still for a reviewed project image."`
	Name    string           `json:"name"`
	Shot    string           `json:"shot,omitzero"`
}

type alternateInputs struct {
	Changes  *media.RegionStats `json:"changes,omitzero"`
	Request  askAlternate       `json:"request"`
	Mask     TrackedSelection   `json:"mask,omitzero"`
	Portrait artifact.ID        `json:"portrait,omitzero"`
}

type pictureUse struct {
	shot   string
	source artifact.ID
}

func (p Production) picturesByUse() map[pictureUse]artifact.ID {
	byUse := make(map[pictureUse]artifact.ID, len(p.Alternates))
	for _, a := range p.Alternates {
		if a.Shot != "" {
			byUse[pictureUse{a.Shot, a.Source}] = a.Picture
		}
	}
	return byUse
}

func (s *State) applyPictures() {
	attachPictures(s.Screens, s.Production.Cuts)
	if len(s.Production.Alternates) == 0 {
		return
	}
	byUse := s.Production.picturesByUse()
	for i := range s.Screens {
		screen := &s.Screens[i]
		if id, ok := byUse[pictureUse{screen.Shot, screen.Clip}]; ok {
			screen.OriginalClip, screen.Clip = screen.Clip, id
		}
		for j := range screen.Pictures {
			c := &screen.Pictures[j]
			if id, ok := byUse[pictureUse{screen.Shot, c.Picture}]; ok {
				c.Original, c.Picture = c.Picture, id
			}
		}
	}
}

func (st *Studio) checkAlternates(ctx context.Context, f *Film, prior Production) error {
	before := prior.Alternates
	edits := f.Production.Alternates
	if reflect.DeepEqual(edits, before) {
		return nil
	}
	seen := map[pictureUse]bool{}
	known := map[artifact.ID]artifact.ID{}
	for _, a := range before {
		if a.Kind != "still" {
			known[a.Picture] = a.Source
		}
	}
	for _, a := range edits {
		if !a.Picture.Valid() || !a.Source.Valid() || a.Picture == a.Source || strings.TrimSpace(a.Name) == "" {
			return errors.New("choose a named alternate different from the source")
		}
		// Project versions can branch from the same crop and change size.
		// They never replace aligned alternates on the timeline.
		version := a.Kind == "still"
		if version {
			if slices.ContainsFunc(before, func(old Alternate) bool { return reflect.DeepEqual(old, a) }) {
				continue
			}
			if a.Shot != "" || a.Inputs == nil || a.Source != prior.Still || a.Picture != f.Production.Still {
				return errors.New("approve a project image from the current still")
			}
		} else {
			k := pictureUse{a.Shot, a.Source}
			if a.Shot != "" && seen[k] || (a.Kind != "object" && a.Kind != "person" && a.Kind != "wardrobe" && a.Kind != "background") {
				return errors.New("choose one named person, object, background or wardrobe alternate per source and shot")
			}
			if (a.Kind == "background") != (a.Inputs != nil && a.Inputs.Request.Background) {
				return errors.New("a background edit must protect the selected subject")
			}
			seen[k] = true
		}
		if inputs := a.Inputs; inputs != nil && (version || find(before, func(old *Alternate) bool {
			return old.Kind != "still" && old.Picture == a.Picture && old.Source == a.Source && reflect.DeepEqual(old.Inputs, inputs)
		}) == nil) {
			// Snapshot the reviewed source before this change. The selection
			// may change later, and full-image edits can have no mask.
			ask := inputs.Request
			if ask.Source != a.Source || ask.Film != f.ID || ask.Revision != f.Revision || !version && (ask.Object.wholeImage() || ask.Enhance != nil) {
				return ErrChanged
			}
			mask, err := ask.selection(prior)
			if err != nil {
				return err
			}
			if e := ask.Object; e != nil && e.Extend != nil {
				if _, err := st.frameSelection(ctx, mask, *e.Extend, a.Source, a.Picture, &f.Production); err != nil {
					return err
				}
			}
			inputs.Mask = TrackedSelection{}
			inputs.Changes = nil
			if mask != nil {
				inputs.Mask = *mask
				if mask.Still && !ask.Object.wholeImage() && ask.Enhance == nil {
					// Measure the accepted files. A client cannot supply
					// a different count or a different selection.
					stats, err := st.savedRegionChange(ctx, a, *mask)
					if err != nil {
						return err
					}
					inputs.Changes = &stats
				}
			}
			if ask.Character != nil {
				portrait, err := f.characterPortrait(*ask.Character)
				if err != nil {
					return err
				}
				inputs.Portrait = portrait
			}
		}
		// checkProduction validates the new project image itself.
		if version {
			continue
		}
		if known[a.Picture] == a.Source {
			continue
		}
		b, kind, err := st.file(ctx, a.Picture)
		if err != nil {
			return err
		}
		base, sourceKind, err := st.file(ctx, a.Source)
		if err != nil {
			return err
		}
		switch {
		case kind == media.MP4MediaType && sourceKind == kind:
			x, err := media.MP4FrameGrid(base)
			if err != nil {
				return err
			}
			if y, err := media.MP4FrameGrid(b); err != nil || x != y {
				return errors.Join(err, errors.New("alternate must keep the source video clock and dimensions"))
			}
		case kind == media.PNGMediaType && (sourceKind == kind || sourceKind == "image/jpeg"):
			x, _, err := image.DecodeConfig(bytes.NewReader(base))
			if err != nil {
				return err
			}
			if y, err := png.DecodeConfig(bytes.NewReader(b)); err != nil || x.Width != y.Width || x.Height != y.Height {
				return errors.Join(err, errors.New("alternate must keep the source dimensions"))
			}
		default:
			return errors.New("choose a matching picture or video")
		}
		known[a.Picture] = a.Source
	}
	return nil
}
