package latentvideo

import (
	"context"
	"errors"
	"image"
	"path/filepath"
	"reflect"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/heldfile"
	"overgo/internal/inferencesurface"
	"overgo/internal/latentimage"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
)

// Ref2VASession is leased exclusively for the prepare component. The selection binds model, recipe and policy.
// Keep the preceding conditioning and encoded clip on the host. No store, raw performance, tail or card state
// crosses requests. The two canvases of avatar-ines held different states, identical across all three takes.
type Ref2VASession struct {
	root      string
	selection artifact.ID
	release   func() error
	last      ref2vaPack
	playback  ref2vaPlayback
}

func (s *Ref2VASession) Close() error {
	err := releaseHeld(&s.release)
	*s = Ref2VASession{}
	return err
}

func (s *Ref2VASession) bind(root string, selection artifact.ID) error {
	if s.root == root && s.selection == selection && selection.Valid() {
		return nil
	}
	if err := s.Close(); err != nil {
		return err
	}
	release, err := heldfile.Session.Own(root)
	if err != nil {
		return err
	}
	s.root, s.selection, s.release = root, selection, release
	return nil
}

// Load verifies the shot for this request's store while the session holds the fileset's identities.
func (s *Ref2VASession) Load(store artifact.Repository, root string, program recipe.Program, selection artifact.ID) (*Ref2VARuntime, error) {
	if err := s.bind(root, selection); err != nil {
		return nil, err
	}
	r, err := LoadRef2VAShot(store, root, program)
	if err != nil {
		return nil, errors.Join(err, s.Close())
	}
	r.last = &s.last
	r.playback = &s.playback
	if identity, counted := inferencesurface.Execution(reflect.TypeFor[Ref2VARuntime]().PkgPath()); counted {
		r.retry = ref2vaRetry{store: store, execution: identity, selection: selection}
	}
	return r, nil
}

// Only the serving path has content-addressed references and a lease. A standalone draw shares the donor
// between its canvases but cannot read or publish another shot's encodings.
type ref2vaSources struct {
	pictures, sounds []artifact.ID
	driving          artifact.ID
	last             *ref2vaPack
	frameLimit       int
}

type ref2vaText struct {
	tokens, tags []int32
	hidden       []float32
}

type ref2vaCondition struct {
	ref2vaText
	pictures []latentimage.H3AVReference
}

type ref2vaPack struct {
	text, video, audio   artifact.ID
	performance          artifact.ID
	encoded              []float32
	pictureIDs, soundIDs []artifact.ID
	conditions           map[image.Point]*ref2vaCondition
	sounds               []ref2vaSound
	videos               []latentimage.H3AVVideoReference
	location             *latentimage.H3AVVideoReference
}

// The donor shards, adapter and sink are pinned even on a hit. Bind the tokenizer, repository config and actual
// shard selection too. Audio labels affect the text, but a waveform is read only by its own VAE.
func (p Ref2VAPrompt) identities(root string, refs ref2vaSources) (pack ref2vaPack, err error) {
	files, _ := Ref2VAFiles(root)
	key := latentimage.H3PlatosKeyFileset(root)
	if p.PlatosKey {
		if err = boundFiles(map[string]string{
			key.Key:  "87b74623938878cdeb1f8dfbc47fa1daf6b803e101eb7627f81a9a3ec771670e",
			key.Sink: "164b7dff19ba643afe45664960770e197c39639c29a758d77d1e6df27736f285",
			filepath.Join(key.Donor, "model.safetensors-00001-of-00002.safetensors"): "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
			filepath.Join(key.Donor, "model.safetensors-00002-of-00002.safetensors"): "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
		}); err != nil {
			return pack, err
		}
	}
	if refs.last == nil {
		return pack, nil
	}
	paths := []string{files.TextEncoder}
	if p.PlatosKey {
		paths, err = safetensors.SourceFiles(key.Donor)
		if err != nil {
			return pack, err
		}
		paths = append(paths, filepath.Join(key.Donor, "config.json"), filepath.Join(key.Donor, "tokenizer.json"))
	}
	for _, name := range []string{"vocab.json", "merges.txt", "tokenizer_config.json"} {
		paths = append(paths, filepath.Join(files.Tokenizer, name))
	}
	ids := make([]artifact.ID, len(paths))
	for i, path := range paths {
		if ids[i], err = heldfile.Session.Identity(path); err != nil {
			return pack, err
		}
	}
	pack.pictureIDs, pack.soundIDs = refs.pictures, refs.sounds
	pack.text, err = artifact.JSONID(artifact.KindProfile, struct {
		Encoder, Pictures []artifact.ID
		Prompt            string
		Labels            int
		PlatosKey         bool
	}{ids, refs.pictures, p.Prompt, p.Labels, p.PlatosKey})
	if err == nil && len(refs.pictures) != 0 {
		pack.video, err = heldfile.Session.Identity(files.VAE)
	}
	if err == nil && (len(refs.sounds) != 0 || refs.driving.Valid()) {
		pack.audio, err = heldfile.Session.Identity(FL2VAAudioPath(root))
	}
	return pack, err
}

// reuse fills only the slots whose inputs still match, even when a source moved to another slot. Build a
// fresh set so an error or cancellation cannot change the preceding shot or keep its unused entries alive.
func (p Ref2VAPrompt) reuse(root string, canvases []image.Point, refs ref2vaSources) (ref2vaPack, error) {
	next, err := p.identities(root, refs)
	if err != nil {
		return ref2vaPack{}, err
	}
	var last ref2vaPack
	if refs.last != nil {
		last = *refs.last
	}
	next.sounds = make([]ref2vaSound, len(p.Sounds))
	if next.audio == last.audio {
		for i, id := range next.soundIDs {
			if j := slices.Index(last.soundIDs, id); j >= 0 {
				next.sounds[i] = last.sounds[j]
			}
		}
	}
	next.conditions = make(map[image.Point]*ref2vaCondition, len(canvases))
	for _, canvas := range canvases {
		c := &ref2vaCondition{pictures: make([]latentimage.H3AVReference, len(p.Pictures))}
		next.conditions[canvas] = c
		old := last.conditions[canvas]
		if old == nil {
			continue
		}
		// Video references are not addressed by the serving cache. Never
		// borrow their text states or reuse still-only states for a video.
		if next.text == last.text && len(p.Videos) == 0 && len(last.videos) == 0 {
			c.ref2vaText = old.ref2vaText
		}
		if next.video == last.video {
			for i, id := range next.pictureIDs {
				if j := slices.Index(last.pictureIDs, id); j >= 0 {
					c.pictures[i] = old.pictures[j]
				}
			}
		}
	}
	return next, nil
}

func (p Ref2VAPrompt) pack(ctx context.Context, root string, canvases []image.Point, refs ref2vaSources) (ref2vaPack, error) {
	if err := context.Cause(ctx); err != nil {
		return ref2vaPack{}, err
	}
	if len(p.Videos) > 3 || len(p.Videos) > 0 && p.PlatosKey {
		return ref2vaPack{}, errors.New("Ref2VA: up to three reference videos require the native Qwen3-VL encoder")
	}
	next, err := p.reuse(root, canvases, refs)
	if err != nil {
		return ref2vaPack{}, err
	}
	if p.Location != nil {
		if !p.PlatosKey {
			return ref2vaPack{}, errors.New("Ref2VA: a location reference requires Plato's Key")
		}
		next.location, err = encodeLocationReference(ctx, root, p.Location)
		if err != nil {
			return ref2vaPack{}, err
		}
	}
	limit := refs.frameLimit
	if limit == 0 {
		limit = 15 * refFPS
	}
	videos := make([]latentimage.H3QwenVideo, len(p.Videos))
	next.videos = make([]latentimage.H3AVVideoReference, len(p.Videos))
	for i, v := range p.Videos {
		next.videos[i], videos[i], err = v.encode(ctx, root, limit)
		if err != nil {
			return ref2vaPack{}, err
		}
	}
	for i, sound := range p.Sounds {
		s := &next.sounds[i]
		if s.latent == nil {
			if s.latent, s.shape, err = EncodeRef2VAAudio(ctx, FL2VAAudioPath(root), sound); err != nil {
				return ref2vaPack{}, err
			}
		}
	}
	var missing []latentimage.Request
	for i, canvas := range canvases {
		if i > 0 && len(p.Pictures) == 0 {
			// Neither text encoder reads the canvas without pictures.
			next.conditions[canvas] = next.conditions[canvases[0]]
		} else if next.conditions[canvas].hidden == nil {
			missing = append(missing, latentimage.Request{Prompt: p.Prompt, Width: canvas.X, Height: canvas.Y})
		}
	}
	if len(missing) != 0 {
		if err := p.encode(ctx, root, missing, next.conditions, videos); err != nil {
			return ref2vaPack{}, err
		}
	}
	for _, canvas := range canvases {
		c := next.conditions[canvas]
		for i := range c.pictures {
			if c.pictures[i].Latent != nil {
				continue
			}
			request := latentimage.Request{Width: canvas.X, Height: canvas.Y}
			latents, err := latentimage.H3Ref2VAPictures(ctx, FL2VAVideoPath(root), request, p.Pictures[i:i+1])
			if err != nil {
				return ref2vaPack{}, err
			}
			c.pictures[i] = latents[0]
		}
	}
	return next, context.Cause(ctx)
}

func (p Ref2VAPrompt) encode(ctx context.Context, root string, requests []latentimage.Request, conditions map[image.Point]*ref2vaCondition, videos []latentimage.H3QwenVideo) error {
	var texts []latentimage.H3PlatosKeyText
	if p.PlatosKey {
		key, err := latentimage.OpenH3PlatosKey(latentimage.H3PlatosKeyFileset(root))
		if err != nil {
			return err
		}
		if len(requests) == 1 {
			texts = make([]latentimage.H3PlatosKeyText, 1)
			texts[0], err = key.Encode(ctx, requests[0], p.Pictures, p.Labels)
		} else {
			texts, err = key.EncodeCanvases(ctx, requests, p.Pictures, p.Labels)
		}
		if err = errors.Join(err, key.Close()); err != nil {
			return err
		}
	}
	files, _ := Ref2VAFiles(root)
	for i, request := range requests {
		canvas := image.Pt(request.Width, request.Height)
		c := conditions[canvas]
		if p.PlatosKey {
			c.ref2vaText = ref2vaText{tokens: texts[i].Rows, tags: texts[i].Tags, hidden: texts[i].Hidden}
		} else {
			var err error
			c.tokens, c.hidden, c.tags, err = latentimage.H3Ref2VACondition(ctx, files, request, p.Pictures, videos, p.Labels)
			if err != nil {
				return err
			}
		}
	}
	return nil
}

// A driving recording and a reference sound use different encodings even
// for identical source bytes. Keep the last guide separate from the slots.
func (shot Ref2VADraw) conditions(ctx context.Context, root string) (ref2vaPack, []float32, error) {
	if err := context.Cause(ctx); err != nil {
		return ref2vaPack{}, nil, err
	}
	canvases := shot.Canvases[:]
	if shot.Draft {
		canvases = canvases[:1]
	}
	shot.refs.frameLimit = shot.Frames
	pack, err := shot.pack(ctx, root, canvases, shot.refs)
	if err != nil || shot.DrivingAudio == nil {
		return pack, nil, err
	}
	last := shot.refs.last
	pack.performance = shot.refs.driving
	if last != nil && pack.performance.Valid() && pack.performance == last.performance && pack.audio == last.audio && len(last.encoded) == audioTicks(shot.Frames, refFPS)*audioStreams*audioChannels {
		pack.encoded = last.encoded
	} else {
		pack.encoded, err = encodePerformance(ctx, root, *shot.DrivingAudio, shot.Frames)
	}
	return pack, pack.encoded, err
}
