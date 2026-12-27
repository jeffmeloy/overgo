package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/atomicfile"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/jsonfile"
	"overgo/internal/latentimage"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/worklease"
)

// renderFlow exercises an unactivated image recipe. The optional second
// request changes the seed and reuses the resident transformer.
func (o *evaluationTools) renderFlow(ctx context.Context, given clioptions.Overrides) (err error) {
	const usage = "evaluate (-condition-ref2va|-render-ref2va|-render-h3|-render-klein|-render-z-image|-render-flux-dev) <prompt> -model-path <fileset> -media-out <new directory> [-render-set width=1024,height=1024|width=960,height=544,frames=22,refine_width=1344,refine_height=768] [-flow-sage] [-from PNG ...|-ref-image PNG ...|-init-image PNG|-bookstudio-z] [-ref-video clip.mp4 [-ref-video-audio WAV] ...|-text-encoder platos-key-4b [-location-reference MP4]] [-ref-audio WAV ...] [-seed N] [-cases 1|2] [-continue-tail tail.h3latent -drift drift.json] [-save-tail] [-driving-audio WAV]"
	turbo := given.Has("render-z-image")
	flux := given.Has("render-flux-dev")
	// A shot conditions as -condition-ref2va does, once for each of its two canvases.
	shot := given.Has("render-ref2va")
	realita := given.Has("render-realita")
	condition := given.Has("condition-ref2va") || shot
	h3 := given.Has("render-h3") || condition || realita
	if given.Has("motion") != realita || realita && (strings.TrimSpace(o.realitaMotion) == "" || len(o.refImages) != 1 || o.drivingAudio == "" || !given.Has("seed") || given.Has("reference-render")) {
		return errors.New("evaluate -render-realita <global prompt> -motion <action> -ref-image PNG -driving-audio WAV -model-path <fileset> -media-out <new directory> -seed N [-render-set width=320,height=384]")
	}
	continued := given.Has("continue-tail")
	if given.Has("driving-audio") && (!shot && !realita || o.drivingAudio == "") || condition && (given.Has("seed") != shot || given.Has("reference-render")) || !condition && given.Has("ref-audio") ||
		given.Has("location-reference") && (o.refLocation == "" || !given.Has("text-encoder") || given.Has("continue-tail")) ||
		given.Has("ref-video") && (!condition || given.Has("text-encoder")) ||
		(continued || given.Has("save-tail")) && !shot || given.Has("drift") != continued || continued && (o.ref2vaTail == "" || o.ref2vaDrift == "") ||
		given.Has("text-encoder") && (o.textEncoder != "platos-key-4b" || !condition) {
		return errors.New(usage)
	}
	modes := 0
	for _, selected := range []bool{given.Has("condition-ref2va"), shot, realita, given.Has("render-h3"), flux, turbo, given.Has("render-klein")} {
		if selected {
			modes++
		}
	}
	if given.Has("from") && (!given.Has("render-klein") || given.Has("ref-image")) || modes != 1 || h3 && (given.Has("flow-sage") || given.Has("cases")) || flux && len(o.refImages) > 1 || o.bookStudioZ && (!turbo || given.Has("init-image")) {
		return errors.New(usage)
	}
	prompt, variant := o.klein, "klein"
	if h3 {
		prompt, variant = o.h3Image, "h3"
	} else if turbo {
		prompt, variant = o.zImage, "turbo"
		if o.bookStudioZ {
			variant = "bookstudio-z"
		}
	} else if flux {
		prompt, variant = o.fluxDev, "krea-dev"
		if len(o.refImages) == 1 {
			variant = "kontext-dev"
		}
	}
	for name := range given {
		switch name {
		case "render-realita", "motion":
		case "condition-ref2va", "render-ref2va", "from", "init-image", "flow-sage", "ref-image", "ref-audio", "ref-video", "ref-video-audio", "location-reference", "reference-render", "model-path", "media-out", "render-h3", "render-klein", "render-z-image", "render-flux-dev", "bookstudio-z", "render-set", "seed", "cases", "continue-tail", "drift", "save-tail", "text-encoder", "driving-audio":
		default:
			return errors.New(usage)
		}
	}
	count := 1
	if given.Has("cases") {
		count = o.captionCases
	}
	if flag.NArg() != 0 || strings.TrimSpace(prompt) == "" || count < 1 || count > 2 || o.captionSeed > math.MaxInt64-1 {
		return errors.New(usage)
	}
	settings, err := parseSettings(o.renderSet)
	if err != nil {
		return err
	}
	paths := o.refImages
	strength := 0.0
	if given.Has("init-image") {
		if !turbo || o.initImage == "" {
			return errors.New(usage)
		}
		paths = []string{o.initImage}
		strength = latentimage.ZImageInitStrength
	}
	limit := 4
	switch {
	case condition:
		limit = 9
	case h3:
		limit = 6
	case turbo:
		limit = 0
	}
	if len(o.refImages) > limit || len(o.refAudio) > latentimage.H3Ref2VASounds {
		return errors.New(usage)
	}
	var pictures []image.Image
	var refs []artifact.ID
	var preparation time.Duration
	w, h := 1024, 1024
	var frames, wide, tall int
	audio := len(o.refAudio)
	if realita {
		w, h = 320, 384
	} else if condition {
		w, h = 960, 544
	} else if o.bookStudioZ || h3 {
		w, h = 1344, 768
	}
	if len(paths) > 0 {
		begin := time.Now()
		for _, path := range paths {
			raw, err := artifact.ReadContentFile(path)
			if err != nil {
				return err
			}
			if given.Has("from") {
				raw, err = latentimage.PrepareReference(raw)
				if err != nil {
					return err
				}
			}
			config, err := png.DecodeConfig(bytes.NewReader(raw))
			if err != nil {
				return err
			}
			if config.Width > 4096 || config.Height > 4096 {
				return errors.New("image candidate: expected a prepared PNG up to 4096 per side")
			}
			pic, err := png.Decode(bytes.NewReader(raw))
			if err != nil {
				return err
			}
			id, err := artifact.IdentifyBytes(artifact.KindFile, raw)
			if err != nil {
				return err
			}
			refs = append(refs, id)
			pictures = append(pictures, pic)
		}
		if flux {
			w = 768
		} else if !h3 {
			w, h = pictures[0].Bounds().Dx(), pictures[0].Bounds().Dy()
		}
		preparation = time.Since(begin)
	}
	for name, value := range settings {
		if value != float64(int(value)) {
			return errors.New(usage)
		}
		switch name {
		case "width":
			w = int(value)
		case "height":
			h = int(value)
		case "audio":
			// Labels alone tokenize a prompt whose waveforms are encoded elsewhere; given waveforms set the count.
			if !condition || value < 0 || value > latentimage.H3Ref2VASounds || len(o.refAudio) != 0 && int(value) != len(o.refAudio) {
				return errors.New(usage)
			}
			audio = int(value)
		case "frames":
			frames = int(value)
		case "refine_width":
			wide = int(value)
		case "refine_height":
			tall = int(value)
		default:
			return errors.New(usage)
		}
	}
	if (condition || realita) && (w%32 != 0 || h%32 != 0 || wide%32 != 0 || tall%32 != 0) {
		return errors.New("Ref2VA sides must be multiples of 32")
	}
	if shot != (frames > 0 && wide > w && tall > h) || !shot && (frames != 0 || wide != 0 || tall != 0) {
		return errors.New(usage)
	}
	if w <= 0 || h <= 0 || w%16 != 0 || h%16 != 0 || w > 4096 || h > 4096 {
		return errors.New("image sides must be positive multiples of 16 up to 4096")
	}
	if !h3 && !flux && len(pictures) > 0 && pictures[0].Bounds().Size() != image.Pt(w, h) {
		return errors.New("image candidate: use first picture dimensions")
	}
	if o.referenceRender != "" {
		if o.modelPath != "" || o.mediaOut != "" {
			return errors.New(usage)
		}
		if o.referenceBase == "" {
			o.referenceBase = runrecord.RunningCommit()
		}
		if h3 {
			return o.checkH3(w, h, refs)
		}
		var first flowReceipt
		for i := range count {
			dir := o.referenceRender
			if i != 0 {
				dir = filepath.Join(dir, "warm")
			}
			var held flowReceipt
			if err := readFlow(dir, o.referenceBase, prompt, w, h, o.captionSeed+uint64(i), variant, o.flowSage, &held); err != nil {
				return err
			}
			if held.Request.Denoise != strength || !slices.Equal(held.References, refs) {
				return errors.New("image candidate: input images, order or strength differ")
			}
			if i == 0 {
				first = held
			}
			if count == 2 && (held.Input != first.Input || held.Warm != (i != 0) || held.Binary != first.Binary || held.Setup != first.Setup || held.Setup <= 0 || held.Render <= 0) {
				return errors.New("image candidate: mismatched cold and warm requests")
			}
		}
		return nil
	}
	if o.modelPath == "" || o.mediaOut == "" {
		return errors.New(usage)
	}
	var request h3Request
	if h3 && !realita {
		request, err = o.h3Request(ctx, pictures, refs, audio, frames)
		if err != nil {
			return err
		}
	}
	if err := os.Mkdir(o.mediaOut, 0755); err != nil {
		return err
	}
	if realita {
		raw, err := artifact.ReadContentFile(o.drivingAudio)
		if err != nil {
			return err
		}
		sound, _, err := media.DecodeAudio(ctx, raw, 4*uint64(len(raw)))
		if err != nil {
			return err
		}
		clip, err := latentvideo.RenderRealita(ctx, o.modelPath, latentvideo.RealitaRequest{
			Portrait: pictures[0], DrivingAudio: sound, Prompt: prompt, Motion: o.realitaMotion, Width: w, Height: h, Seed: int64(o.captionSeed),
		})
		if err != nil {
			return err
		}
		return atomicfile.Write(filepath.Join(o.mediaOut, "clip.mp4"), clip.Data, 0644)
	}
	executable, err := os.Executable()
	if err != nil {
		return err
	}
	binaryID, err := artifact.IdentifyFile(artifact.KindFile, executable)
	if err != nil {
		return err
	}
	if shot {
		return o.renderRef2VA(ctx, [2]image.Point{{X: w, Y: h}, {X: wide, Y: tall}}, frames, request, binaryID)
	}
	if h3 {
		return o.renderH3(ctx, w, h, request, binaryID, condition)
	}
	started := time.Now()
	files, profile, err := latentimage.ResolvePackedFiles(o.modelPath)
	if err != nil {
		return err
	}
	if files.Transformer == "" || (profile.Turbo != nil) != turbo || (profile.FluxDev != nil) != flux || turbo && (files.Tokenizer != "") != o.bookStudioZ || flux && profile.FluxDev.Kontext != (len(pictures) == 1) {
		return errors.New("image candidate: no matching fileset")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	source, err := discovery.Identified(ctx, store, o.modelPath, mediacapability.Catalog()[recipe.TaskImageGen].Resolve)
	if err = errors.Join(err, store.Close()); err != nil {
		return err
	}
	if o.flowSage {
		profile, err = profile.WithSageAttention()
		if err != nil {
			return err
		}
		source, err = mediacapability.PackedSource(source.Inventory, profile)
		if err != nil {
			return err
		}
	}
	def, _, err := source.Define(source.Inventory.Manifest.ID)
	if err != nil {
		return err
	}
	program, err := modelrecipe.CompileCapability(def)
	if err != nil {
		return err
	}
	if id, ok := program.Definition().PrimaryDependency(recipe.DependencyProfile); !ok || id != profile.ID {
		return errors.New("image candidate: mismatched image profile")
	}
	setup, loading := processmeasure.WithStages(ctx)
	session, err := latentimage.NewFlowSession(setup, files, profile, w, h, pictures...)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, session.Close()) }()
	loaded := preparation + time.Since(started)
	// sd-server receives the image only after readiness. Keep setup inclusive
	// and expose its request-specific portion for a like-for-like comparison.
	parts, err := loading.Parts()
	if err != nil {
		return err
	}
	for _, part := range parts {
		if part.Name == "encode references" {
			preparation += part.Wall
		}
	}
	for i := range count {
		seed := o.captionSeed + uint64(i)
		request := latentimage.Request{Denoise: strength, Prompt: prompt, Width: w, Height: h, Seed: int64(seed), Steps: profile.Sampling.DefaultSteps}
		staged, stages := processmeasure.WithStages(ctx)
		begin := time.Now()
		result, err := session.Draw(staged, request)
		if err != nil {
			return err
		}
		elapsed := time.Since(begin)
		directory := o.mediaOut
		if i != 0 {
			directory = filepath.Join(directory, "warm")
			if err := os.Mkdir(directory, 0755); err != nil {
				return err
			}
		}
		ids := map[string]artifact.ID{}
		for name, data := range map[string]any{"ids.i32": result.Tokens, "hidden.f32": result.Hidden, "noise.f32": result.Noise, "sigmas.f32": result.Sigmas, "velocity.f32": result.Velocity, "latent.f32": result.Latent, "output.png": result.PNG} {
			var buf bytes.Buffer
			if err := binary.Write(&buf, binary.LittleEndian, data); err != nil {
				return err
			}
			if err := atomicfile.Write(filepath.Join(directory, name), buf.Bytes(), 0644); err != nil {
				return err
			}
			id, err := artifact.IdentifyBytes(artifact.KindFile, buf.Bytes())
			if err != nil {
				return err
			}
			ids[name] = id
		}
		parts, err := stages.Parts()
		if err != nil {
			return err
		}
		receipt := map[string]any{"references": refs, "stages": parts, "request": request, "model": source.Inventory.Manifest.ID, "recipe": program.Definition().ID, "profile": profile.ID, "command": os.Args[1:], "binary": binaryID, "base": runrecord.RunningCommit(), "setup_ns": loaded, "input_ns": preparation, "render_ns": elapsed, "warm": i != 0, "files": ids}
		if err := jsonfile.Write(filepath.Join(directory, "render.json"), receipt, 0644); err != nil {
			return err
		}
		fmt.Printf("%s: setup %s, render %s, recipe %s\n", filepath.Join(directory, "output.png"), loaded, elapsed, program.Definition().ID)
	}
	return nil
}

type flowReceipt struct {
	Base                           string
	References                     []artifact.ID
	Request                        latentimage.Request
	Model, Recipe, Profile, Binary artifact.ID
	Files                          map[string]artifact.ID
	Warm                           bool
	Setup                          time.Duration `json:"setup_ns"`
	Input                          time.Duration `json:"input_ns"`
	Render                         time.Duration `json:"render_ns"`
	Stages                         []processmeasure.Part
}

type flowBinding struct{ profile, recipe string }

// flowRecipes pins both attention choices to the same model files.
var flowRecipes = map[string]struct {
	steps          int
	model          string
	standard, sage flowBinding
}{
	"klein": {4, "bc5c4d005ebc32cc303d61755db9b2a7f3c83ba034fa4ecdbee21d06f45927d8",
		flowBinding{"651c5c60ab1eca5d67e78215d9259a7f8d0ec52e313c993008df91109d63cb90", "eb690433b002da8365a67c59292f7d951912efda5ec61ef5c9918741f5bfd4f8"},
		flowBinding{"6395c2c0cec6a8a66cf34471bc0db179ece68b51fe42b3aacebb82b2d5cb7b84", "e50385bc4d3c7d271da8a0f3538caa16c97ef0b5f0ff44a2943a88eb162e0e7b"}},
	"turbo": {8, "92df1591af8e60cfdfc0aca763f3c679b904d82e73ab3998531fd8016b92e05f",
		flowBinding{"b387720cda49bbc8de9f149b1403eba451d5097c2be9624e2da28e0322736770", "17f8d1242357a4d62f04804c2184c42543a4588356d60554304a0501ac838658"},
		flowBinding{"e7d62e93ade58f300d57fc16b01c0ad285194dcedcc7527f229fdf8e6ac3bb62", "ba71eff832dd37fce69c29b0552b79c543454f3275da42aabbaec7534fb2bdb3"}},
	"bookstudio-z": {8, "59c2e991bbe78f484f9a6bb5bc32db14535e19dd048cd346f5bf799ec60a4602",
		flowBinding{"0327edc0ff4db6872e77d980e8610a1d65fcd3766bc323ef3515a5c5d41be029", "511dd41ea8765f1482180b631cd1ca753a9e2b6c8c1402ce6096127f8b4548dc"},
		flowBinding{"85e7fa11fe2ad6f19d26ba783091853e3c77713390500ee686562dea3eeadf6d", "46b1904094bd0188d4866091ad1627e4609a1bb399f0b5e6452c4c4603516140"}},
	"krea-dev": {28, "4a99e159c60820e5f18d65f5e8e9152eb057690466b15b99ebc37b6726fe45f5",
		flowBinding{"6b2fa77c4124f84dbc2015298dad53cbbca4eab336fcd89ce1cb9026bc5e6a51", "bd6ffd94522d0bf69b65393028acfdd06387bb2f65812037e9c3d002c7666e89"},
		flowBinding{"d1efdd278751b70cbac838553b3ddd7669196e95f50ad0c8c1e95eb6dbdcdbbc", "9b816fcc749e17faccdf331eee3d0618d2e14e578cd417b727ee18a7776ab715"}},
	"kontext-dev": {24, "b4b20151530ddf4cdef9c4ae829e54db23a840beac8c8a02193cc77c7f34c4ea",
		flowBinding{"532e893aeccc9e4f7642c8745f769657f7986a76588f123b713cbe5bdae63392", "a0b27db566c180c0f206ebca30c195e81909aee7600d586649540f4b860ee329"},
		flowBinding{"9a8fee4daa2e81a435adf323b056c2a5c42c59cbc26383f673063044e77b72b7", "0e0abefdca7551cafc89e2994117a618f8f9b19088b9c3b869d5e3612f923cfe"}},
}

// readFlow checks a saved candidate without loading the model or drawing again.
func readFlow(dir, base, prompt string, width, height int, seed uint64, variant string, sage bool, held *flowReceipt) error {
	if err := jsonfile.Decode(filepath.Join(dir, "render.json"), held); err != nil {
		return err
	}
	r := held.Request
	expected, ok := flowRecipes[variant]
	binding := expected.standard
	if sage {
		binding = expected.sage
	}
	if !ok || !worklease.ValidCommit(held.Base) || held.Base != base || r.Prompt != prompt || r.Width != width || r.Height != height || r.Steps != expected.steps || r.Seed != int64(seed) || held.Binary.Kind() != artifact.KindFile ||
		held.Profile.DigestHex() != binding.profile || held.Model.DigestHex() != expected.model || held.Recipe.DigestHex() != binding.recipe {
		return errors.New("image candidate: saved base, request or recipe differs")
	}
	if held.Input < 0 || held.Input > 0 && (held.Input >= held.Setup || len(held.References) == 0) {
		return errors.New("image candidate: invalid reference preparation time")
	}
	for _, name := range []string{"ids.i32", "hidden.f32", "noise.f32", "sigmas.f32", "velocity.f32", "latent.f32", "output.png"} {
		id, err := artifact.IdentifyFile(artifact.KindFile, filepath.Join(dir, name))
		if err != nil {
			return err
		}
		if held.Files[name] != id {
			return fmt.Errorf("image candidate: changed %s", name)
		}
	}
	data, err := artifact.ReadContentFile(filepath.Join(dir, "output.png"))
	if err != nil {
		return err
	}
	image, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		return err
	}
	if image.Bounds().Dx() != width || image.Bounds().Dy() != height {
		return errors.New("image candidate: wrong decoded size")
	}
	fmt.Printf("%s: historical %dx%d from %s, build %s at base %s\n", dir, width, height, held.Recipe, held.Binary, held.Base)
	return nil
}
