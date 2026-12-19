package main

import (
	"bytes"
	"context"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/evaluation"
	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
)

// TestMediaPathStaysInsideItsRoot holds a case's media name to the media root:
// a file of the root resolves, and a name that climbs out of it, is absolute,
// or names no file does not.
func TestMediaPathStaysInsideItsRoot(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "clip.mp4"), []byte("clip"), 0o600))
	if path, err := mediaPath(root, "clip.mp4"); err != nil || path != filepath.Join(root, "clip.mp4") {
		t.Fatalf("clip.mp4 resolved to (%q, %v)", path, err)
	}
	for name, media := range map[string]string{
		"a climbing name": "../clip.mp4",
		"an absolute":     filepath.Join(root, "clip.mp4"),
		"a missing file":  "other.mp4",
		"an empty name":   "",
	} {
		if path, err := mediaPath(root, media); err == nil {
			t.Errorf("%s resolved to %q", name, path)
		}
	}
	if path, err := mediaPath("", "clip.mp4"); err == nil {
		t.Errorf("a name resolved to %q with no media root", path)
	}
}

// TestProjectionRuntimeAnswersOnlyAQuestionAboutNamedMedia holds the runtime
// to its contract: a prompt that names no video is refused, and no continuation
// likelihood is scored, before any model is asked.
func TestProjectionRuntimeAnswersOnlyAQuestionAboutNamedMedia(t *testing.T) {
	t.Parallel()
	var runtime projectionRuntime
	if _, _, err := runtime.Generate(t.Context(), "Which description matches?", modelapi.GenerateOptions{}); err == nil {
		t.Error("a prompt that names no video was answered")
	}
	if _, _, err := runtime.Generate(t.Context(), "<overgo-media kind=video name=../clip.mp4>\nWhich?", modelapi.GenerateOptions{}); err == nil {
		t.Error("a video outside the media root was answered")
	}
	if _, err := runtime.ScoreContinuations(t.Context(), "prompt", []string{"candidate"}); err == nil {
		t.Error("a projection evaluation scored a continuation")
	}
}

// widthsProjector keeps the widths of the pictures a several-picture prompt was built of, and its text.
type widthsProjector struct {
	modelapi.ProjectorSession
	capabilities modelapi.ProjectorCapabilities
	widths       []int
	text         []string
}

func (p *widthsProjector) Capabilities() modelapi.ProjectorCapabilities { return p.capabilities }

func (p *widthsProjector) BuildImagesPrompt(_ context.Context, _ modelapi.ImageTokenizer, pictures []image.Image, text []string, _ modelapi.PromptOptions) (modelapi.MultimodalPrompt, error) {
	for _, picture := range pictures {
		p.widths = append(p.widths, picture.Bounds().Dx())
	}
	p.text = text
	return modelapi.MultimodalPrompt{}, nil
}

// TestSeveralPicturesReachTheProjectorInOrder holds a question about several pictures to the order its case names them,
// the question after the last, and refuses what the projector does not read: several pictures, a picture with a
// recording, and a clip among several media.
func TestSeveralPicturesReachTheProjectorInOrder(t *testing.T) {
	t.Parallel()
	files := &mediaFiles{root: t.TempDir()}
	named := make([]evaluation.NamedMedia, 3)
	for index, width := range []int{5, 2, 9} {
		var encoded bytes.Buffer
		testcheck.NoError(t, png.Encode(&encoded, image.NewGray(image.Rect(0, 0, width, 1))))
		path := filepath.Join(files.root, string(rune('a'+index))+".png")
		testcheck.NoError(t, os.WriteFile(path, encoded.Bytes(), 0o600))
		bound := testcheck.Must(files.bind(path, evaluation.MediaInput{Decode: evaluation.MediaDecode{Format: "image"}}))(t)
		named[index] = evaluation.NamedMedia{Kind: evaluation.MediaImage, Name: testcheck.Must(bound.Reference())(t)}
	}
	vision := &widthsProjector{capabilities: modelapi.ProjectorCapabilities{Image: true, MultiImage: true}}
	model := projectedModel{vision: vision, files: files}
	if _, err := model.several(t.Context(), named, "Which?"); err != nil || !slices.Equal(vision.widths, []int{5, 2, 9}) || !slices.Equal(vision.text, []string{"", "", "", "Which?"}) {
		t.Fatalf("the projector read pictures %v and text %q: %v", vision.widths, vision.text, err)
	}
	vision.capabilities.MultiImage = false
	if _, err := model.several(t.Context(), named, "Which?"); err == nil {
		t.Error("a projector of one picture was asked about several")
	}
	for _, kind := range []evaluation.MediaKind{evaluation.MediaAudio, evaluation.MediaVideo} {
		other := slices.Clone(named)
		other[1].Kind = kind
		if _, err := model.several(t.Context(), other, "Which?"); err == nil {
			t.Errorf("a picture was read as one of %s", kind)
		}
	}
}
