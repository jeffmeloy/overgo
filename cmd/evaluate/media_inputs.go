package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/media"
)

type boundMedia struct {
	path  string
	input evaluation.MediaInput
}

// mediaFiles resolves locators before evidence lookup and rechecks the consumed snapshot.
type mediaFiles struct {
	root   string
	files  map[string]boundMedia
	stored func(artifact.ID) (artifact.Content, error)
}

func (files *mediaFiles) bind(path string, input evaluation.MediaInput) (evaluation.MediaInput, error) {
	if !input.Content.Valid() {
		id, err := artifact.IdentifyFile(artifact.KindFile, path)
		if err != nil {
			return evaluation.MediaInput{}, err
		}
		input.Content = id
	}
	reference, err := input.Reference()
	if err != nil {
		return evaluation.MediaInput{}, err
	}
	if files.files == nil {
		files.files = map[string]boundMedia{}
	}
	files.files[reference] = boundMedia{path, input}
	return input, nil
}

func (files *mediaFiles) read(reference string) ([]byte, error) {
	if files == nil {
		return nil, errors.New("evaluate: media input was not bound")
	}
	bound, found := files.files[reference]
	if !found {
		return nil, errors.New("evaluate: media input was not bound")
	}
	var raw []byte
	var err error
	if bound.path == "" && files.stored != nil {
		var content artifact.Content
		content, err = files.stored(bound.input.Content)
		raw = content.Data
	} else {
		raw, err = os.ReadFile(dataroot.ReadPath(bound.path))
	}
	if err != nil {
		return nil, err
	}
	id, err := artifact.IdentifyBytes(bound.input.Content.Kind(), raw)
	if err != nil || id != bound.input.Content {
		return nil, errors.Join(err, errors.New("evaluate: media bytes changed after binding"))
	}
	return raw, nil
}

// ResolveMedia binds fixed media to its bytes, decoder and admitted answering runtime.
func (r projectionRuntime) ResolveMedia(ctx context.Context, kind evaluation.MediaKind, name string) (evaluation.MediaInput, error) {
	if r.mediaFiles == nil {
		return evaluation.MediaInput{}, errors.New("evaluate: media root is absent")
	}
	path, err := mediaPath(r.root, name)
	if err != nil {
		return evaluation.MediaInput{}, err
	}
	return r.bindMedia(ctx, kind, path, evaluation.MediaInput{})
}

func (r projectionRuntime) bindMedia(ctx context.Context, kind evaluation.MediaKind, path string, input evaluation.MediaInput) (evaluation.MediaInput, error) {
	if err := ctx.Err(); err != nil {
		return evaluation.MediaInput{}, err
	}
	input.Runtime = r.identity
	input.Decode = evaluation.MediaDecode{Format: string(kind)}
	if kind == evaluation.MediaVideo {
		video := r.policy.Interactive.Video
		decode, err := videoDecode(path, r.ffmpeg, video.FPS, video.MaxFrames)
		if err != nil {
			return evaluation.MediaInput{}, err
		}
		input.Decode = decode
	}
	return r.mediaFiles.bind(path, input)
}

// videoDecode is how the judge reads the clip at path, at fps and at most frames: a GIF by its own decoder, any other
// clip, an MP4 among them, through the FFmpeg configured names or media.ResolveFFmpeg finds, named by the digest of its
// bytes, so the answer is kept under the decoder that read it.
func videoDecode(path, configured string, fps float64, frames int) (evaluation.MediaDecode, error) {
	decode := evaluation.MediaDecode{Format: "gif", FPS: fps, Frames: frames}
	file, err := os.Open(dataroot.ReadPath(path))
	if err != nil {
		return evaluation.MediaDecode{}, err
	}
	var header [len("GIF87a")]byte
	_, readErr := io.ReadFull(file, header[:])
	if err := errors.Join(readErr, file.Close()); err != nil {
		return evaluation.MediaDecode{}, err
	}
	if string(header[:]) == "GIF87a" || string(header[:]) == "GIF89a" {
		return decode, nil
	}
	tool, err := media.ResolveFFmpeg(configured)
	if err != nil {
		return evaluation.MediaDecode{}, err
	}
	decode.Format = "ffmpeg"
	decode.Tool, err = artifact.IdentifyFile(artifact.KindFile, tool)
	return decode, err
}

// ResolveMedia retains a generated payload's exact request and original producing run.
func (r judgedRuntime) ResolveMedia(ctx context.Context, kind evaluation.MediaKind, name string) (evaluation.MediaInput, error) {
	// An in-store panel names each original producer before compilation
	// substitutes the content reference shared by identical pictures.
	if r.mediaFiles != nil && r.root == "" {
		bound, ok := r.files["run:"+name]
		input := bound.input
		if !ok || kind != evaluation.MediaImage || input.Producer.Kind() != artifact.KindRun || input.Producer.DigestHex() != name ||
			input.Content.Kind() != artifact.KindOutput || input.Request.Kind() != artifact.KindFile {
			return evaluation.MediaInput{}, errors.New("evaluate: missing pilot image producer")
		}
		r.stored = func(id artifact.ID) (artifact.Content, error) { return artifact.RequireTypedContent(ctx, r.store, id) }
		return r.bindMedia(ctx, kind, "", input)
	}
	held, err := verifyRendered(ctx, r.store, r.root, r.model, r.recipe, name)
	if err != nil {
		return evaluation.MediaInput{}, err
	}
	return r.bindMedia(ctx, kind, filepath.Join(r.root, held.File), evaluation.MediaInput{Content: held.Output, Request: held.Input, Producer: held.Run})
}

// ResolveMedia binds image content to the admitted VQA workflow.
func (r *vqaRuntime) ResolveMedia(ctx context.Context, kind evaluation.MediaKind, name string) (evaluation.MediaInput, error) {
	if r.mediaFiles == nil {
		return evaluation.MediaInput{}, errors.New("evaluate: media root is absent")
	}
	if err := ctx.Err(); err != nil {
		return evaluation.MediaInput{}, err
	}
	if kind != evaluation.MediaImage {
		return evaluation.MediaInput{}, fmt.Errorf("evaluate: VQA requires image, got %s", kind)
	}
	path, err := mediaPath(r.root, name)
	if err != nil {
		return evaluation.MediaInput{}, err
	}
	return r.mediaFiles.bind(path, evaluation.MediaInput{Runtime: evaluation.MediaRuntime{Model: r.modelID, Recipe: r.program.Definition().ID}, Decode: evaluation.MediaDecode{Format: "image"}})
}
