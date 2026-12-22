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
	const usage = "evaluate (-render-klein|-render-z-image) <prompt> -model-path <fileset> -media-out <new directory> [-render-set width=1024,height=1024] [-flow-sage] [-ref-image PNG ...|-init-image PNG|-bookstudio-z] [-seed N] [-cases 1|2]"
	turbo := given.Has("render-z-image")
	if turbo == given.Has("render-klein") || o.bookStudioZ && (!turbo || given.Has("init-image")) {
		return errors.New(usage)
	}
	prompt := o.klein
	if turbo {
		prompt = o.zImage
	}
	for name := range given {
		switch name {
		case "init-image", "flow-sage", "ref-image", "reference-render", "model-path", "media-out", "render-klein", "render-z-image", "bookstudio-z", "render-set", "seed", "cases":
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
	if len(o.refImages) > 4 || (turbo && len(o.refImages) > 0) {
		return errors.New(usage)
	}
	var pictures []image.Image
	var refs []artifact.ID
	var preparation time.Duration
	w, h := 1024, 1024
	if o.bookStudioZ {
		w, h = 1344, 768
	}
	if len(paths) > 0 {
		begin := time.Now()
		for _, path := range paths {
			raw, err := artifact.ReadContentFile(path)
			if err != nil {
				return err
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
		w, h = pictures[0].Bounds().Dx(), pictures[0].Bounds().Dy()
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
		default:
			return errors.New(usage)
		}
	}
	if w <= 0 || h <= 0 || w%16 != 0 || h%16 != 0 || w > 4096 || h > 4096 {
		return errors.New("image sides must be positive multiples of 16 up to 4096")
	}
	if len(pictures) > 0 && pictures[0].Bounds().Size() != image.Pt(w, h) {
		return errors.New("image candidate: use first picture dimensions")
	}
	if o.referenceRender != "" {
		if o.modelPath != "" || o.mediaOut != "" {
			return errors.New(usage)
		}
		var first flowReceipt
		for i := range count {
			dir := o.referenceRender
			if i != 0 {
				dir = filepath.Join(dir, "warm")
			}
			var held flowReceipt
			if err := readFlow(dir, prompt, w, h, o.captionSeed+uint64(i), turbo, o.flowSage, o.bookStudioZ, &held); err != nil {
				return err
			}
			if held.Request.Denoise != strength || !slices.Equal(held.References, refs) {
				return errors.New("image candidate: input images, order or strength differ")
			}
			if i == 0 {
				first = held
			}
			if count == 2 && (held.Warm != (i != 0) || held.Binary != first.Binary || held.Setup != first.Setup || held.Setup <= 0 || held.Render <= 0) {
				return errors.New("image candidate: mismatched cold and warm requests")
			}
		}
		return nil
	}
	if o.modelPath == "" || o.mediaOut == "" {
		return errors.New(usage)
	}
	if err := os.Mkdir(o.mediaOut, 0755); err != nil {
		return err
	}
	executable, err := os.Executable()
	if err != nil {
		return err
	}
	binaryID, err := artifact.IdentifyFile(artifact.KindFile, executable)
	if err != nil {
		return err
	}
	started := time.Now()
	files, profile, err := latentimage.ResolvePackedFiles(o.modelPath)
	if err != nil {
		return err
	}
	if files.Transformer == "" || (profile.Turbo != nil) != turbo || (files.Tokenizer != "") != o.bookStudioZ {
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
	session, err := latentimage.NewFlowSession(ctx, files, profile, w, h, pictures...)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, session.Close(ctx)) }()
	loaded := preparation + time.Since(started)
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
		receipt := map[string]any{"references": refs, "stages": parts, "request": request, "model": source.Inventory.Manifest.ID, "recipe": program.Definition().ID, "profile": profile.ID, "command": os.Args[1:], "binary": binaryID, "base": runrecord.RunningCommit(), "setup_ns": loaded, "render_ns": elapsed, "warm": i != 0, "files": ids}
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
	Render                         time.Duration `json:"render_ns"`
	Stages                         []processmeasure.Part
}

// readFlow checks a saved candidate without loading the model or drawing again.
func readFlow(dir, prompt string, width, height int, seed uint64, turbo, sage, bookStudio bool, held *flowReceipt) error {
	if err := jsonfile.Decode(filepath.Join(dir, "render.json"), held); err != nil {
		return err
	}
	r := held.Request
	steps := 4
	profile, model, recipeID := "651c5c60ab1eca5d67e78215d9259a7f8d0ec52e313c993008df91109d63cb90", "bc5c4d005ebc32cc303d61755db9b2a7f3c83ba034fa4ecdbee21d06f45927d8", "eb690433b002da8365a67c59292f7d951912efda5ec61ef5c9918741f5bfd4f8"
	if turbo {
		steps = 8
		profile, model, recipeID = "b387720cda49bbc8de9f149b1403eba451d5097c2be9624e2da28e0322736770", "92df1591af8e60cfdfc0aca763f3c679b904d82e73ab3998531fd8016b92e05f", "17f8d1242357a4d62f04804c2184c42543a4588356d60554304a0501ac838658"
	}
	if sage {
		profile, recipeID = "6395c2c0cec6a8a66cf34471bc0db179ece68b51fe42b3aacebb82b2d5cb7b84", "e50385bc4d3c7d271da8a0f3538caa16c97ef0b5f0ff44a2943a88eb162e0e7b"
		if turbo {
			profile, recipeID = "e7d62e93ade58f300d57fc16b01c0ad285194dcedcc7527f229fdf8e6ac3bb62", "ba71eff832dd37fce69c29b0552b79c543454f3275da42aabbaec7534fb2bdb3"
		}
	}
	if bookStudio {
		model = "59c2e991bbe78f484f9a6bb5bc32db14535e19dd048cd346f5bf799ec60a4602"
		profile, recipeID = "0327edc0ff4db6872e77d980e8610a1d65fcd3766bc323ef3515a5c5d41be029", "511dd41ea8765f1482180b631cd1ca753a9e2b6c8c1402ce6096127f8b4548dc"
		if sage {
			profile, recipeID = "85e7fa11fe2ad6f19d26ba783091853e3c77713390500ee686562dea3eeadf6d", "46b1904094bd0188d4866091ad1627e4609a1bb399f0b5e6452c4c4603516140"
		}
	}
	if !worklease.ValidCommit(held.Base) || r.Prompt != prompt || r.Width != width || r.Height != height || r.Steps != steps || r.Seed != int64(seed) || held.Binary.Kind() != artifact.KindFile ||
		held.Profile.DigestHex() != profile || held.Model.DigestHex() != model || held.Recipe.DigestHex() != recipeID {
		return errors.New("image candidate: saved request or recipe differs")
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
