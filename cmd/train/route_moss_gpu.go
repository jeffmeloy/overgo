package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"math/rand/v2"
	"path/filepath"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/latentimage"
	"overgo/internal/mosstrain"
	"overgo/internal/optimizer"
	"overgo/internal/overgodb"
	"overgo/internal/peft"
	"overgo/internal/recipecontract"
	"overgo/internal/safetensors"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
)

func init() { trainRoutes["moss"] = trainMOSS }

const (
	// mossLossExamples is how many examples the descent check's fixed path reads.
	mossLossExamples = 4
	// mossHeldoutPaths is how many fixed timesteps and noises judge a held-out
	// picture: the loss of one draw moves more with its timestep than with training.
	mossHeldoutPaths = 8
	// mossHeldoutSeed fixes those paths across runs, so two adapters are judged
	// on one set of draws.
	mossHeldoutSeed = 20261101
	// mossDefaultRank is the rank and the alpha the real step's cost was measured at.
	mossDefaultRank = 16
	// A picture value is [channels, height, width].
	mossPictureAxes, mossHeightAxis, mossWidthAxis = 3, 1, 2
	// mossReportMode is a held-out reading's file, kept beside the run's others.
	mossReportMode = 0o644
)

// mossHeldout is a run's held-out reading: for each picture the flow-matching
// loss of the base and of the trained adapter over the same fixed paths.
type mossHeldout struct {
	Pictures []string  `json:"pictures"`
	Paths    int       `json:"paths_per_picture"`
	Base     []float64 `json:"base"`
	Trained  []float64 `json:"trained"`
}

// mossPicture is one line of a route manifest, its picture's bytes read once (trainingworkflow.PictureManifest).
type mossPicture = trainingworkflow.ManifestPicture

// refuseTrainedHeldOut refuses a held-out picture the run also trains on, by what the image processor gives for each,
// its decoded size and values, which is what the encoder reads: a copy under another name, a path that differs only in
// case, a file padded past its end or the same pixels encoded again is the same picture, and a held-out reading of it
// would judge what was trained. By the files' bytes, a trained picture with one byte appended had passed as held out
// (SQA-506). A picture that does not decode, or is not size by size, is refused here, as interleavedRows would refuse it,
// before any is prepared on the device: a 16 by 16 held-out picture beside -size 32 had been refused only after every
// training picture and caption was prepared (SQA-514).
func refuseTrainedHeldOut(trained, held []mossPicture, size int) error {
	process := trainingdata.ImageProcessor(trainingdata.RoleTarget)
	decoded := func(picture mossPicture) (curation.OverlapItem, error) {
		example, err := process(context.Background(), trainingdata.RawRecord{ID: picture.Path, Group: picture.Path, Data: picture.Data})
		if err != nil {
			return curation.OverlapItem{}, fmt.Errorf("picture %s: %w", picture.Path, err)
		}
		value := example.Values[0]
		if _, err := interleavedRows(value, size); err != nil {
			return curation.OverlapItem{}, fmt.Errorf("picture %s: %w", picture.Path, err)
		}
		return curation.DecodedItem(value)
	}
	seen := curation.NewOverlapIndex()
	for _, picture := range trained {
		item, err := decoded(picture)
		if err != nil {
			return err
		}
		if err := seen.Add(picture.Path, item); err != nil {
			return err
		}
	}
	for _, picture := range held {
		item, err := decoded(picture)
		if err != nil {
			return err
		}
		if hit := seen.Match(item); hit.Reference != "" {
			return fmt.Errorf("%s is held out and holds the picture of %s, which is trained on", picture.Path, hit.Reference)
		}
	}
	return nil
}

// mossPrepare runs the frozen path once over a manifest: each picture through
// the encoder and each caption through the text path, one at a time on the
// device and both gone from it before the trainer places its weights.
func mossPrepare(ctx context.Context, root string, profile latentimage.Profile, pictures []mossPicture, size int) ([]mosstrain.Example, mosstrain.Geometry, error) {
	encoder, err := latentimage.NewPictureEncoder(ctx, root, size, size)
	if err != nil {
		return nil, mosstrain.Geometry{}, err
	}
	defer encoder.Close()
	process := trainingdata.ImageProcessor(trainingdata.RoleTarget)
	examples := make([]mosstrain.Example, len(pictures))
	for index, picture := range pictures {
		// The bytes admitted with the manifest, which its identity hashed, are the bytes trained on (SQA-507).
		example, err := process(ctx, trainingdata.RawRecord{ID: picture.Path, Group: picture.Path, Data: picture.Data})
		if err != nil {
			return nil, mosstrain.Geometry{}, fmt.Errorf("picture %s: %w", picture.Path, err)
		}
		pixels, err := interleavedRows(example.Values[0], size)
		if err != nil {
			return nil, mosstrain.Geometry{}, fmt.Errorf("picture %s: %w", picture.Path, err)
		}
		latent, height, width, err := encoder.Encode(ctx, pixels)
		if err != nil {
			return nil, mosstrain.Geometry{}, fmt.Errorf("picture %s: %w", picture.Path, err)
		}
		examples[index] = mosstrain.Example{Geometry: mosstrain.Geometry{Height: height, Width: width}, Latent: latent}
	}
	if err := encoder.Close(); err != nil {
		return nil, mosstrain.Geometry{}, err
	}
	conditioner, err := latentimage.NewCaptionConditioner(root, profile)
	if err != nil {
		return nil, mosstrain.Geometry{}, err
	}
	defer conditioner.Close()
	var largest mosstrain.Geometry
	for index, picture := range pictures {
		refined, tokens, err := conditioner.Refine(ctx, picture.Caption)
		if err != nil {
			return nil, mosstrain.Geometry{}, fmt.Errorf("caption of %s: %w", picture.Path, err)
		}
		examples[index].Refined, examples[index].Geometry.Text = refined, tokens
		largest = mosstrain.Geometry{Height: examples[index].Geometry.Height, Width: examples[index].Geometry.Width, Text: max(largest.Text, tokens)}
	}
	return examples, largest, conditioner.Close()
}

// interleavedRows turns a processor's [3, size, size] picture, already in the
// signed unit range the encoder reads, into the encoder's interleaved rows.
func interleavedRows(value trainingdata.Value, size int) ([]float32, error) {
	if len(value.Shape) != mossPictureAxes || value.Shape[mossHeightAxis] != size || value.Shape[mossWidthAxis] != size {
		return nil, fmt.Errorf("shape %v is not a picture of %d square", value.Shape, size)
	}
	planar, err := trainingdata.Float32(value)
	if err != nil {
		return nil, err
	}
	channels, plane := value.Shape[0], size*size
	rows := make([]float32, len(planar))
	for position := range plane {
		for channel := range channels {
			rows[position*channels+channel] = planar[channel*plane+position]
		}
	}
	return rows, nil
}

// trainMOSS is the moss route: under a supervised session it fine-tunes a
// low-rank adapter of a MOSS-Image transformer on captioned pictures, along the
// source's flow path at a timestep and noise each step draws from the plan's
// seed, refuses a run whose loss on one fixed path does not descend, and
// publishes the factors as a checkpoint, with -adapter as a PEFT adapter and
// with -served as a model directory that serves the merged weights.
func trainMOSS(ctx context.Context, flags *flag.FlagSet, args []string) (err error) {
	model := flags.String("model", "", "MOSS-Image model directory")
	manifest := flags.String("pictures", "", "UTF-8 manifest of one picture, a tab and its caption per line, relative to the manifest; it grounds the recipe dataset")
	size := flags.Int("size", 0, "the square picture extent every manifest picture has, a multiple of the checkpoint's spatial scale")
	rank := flags.Int("rank", mossDefaultRank, "adapter rank")
	alpha := flags.Float64("alpha", mossDefaultRank, "adapter alpha; a module's scale is alpha over rank")
	batch := flags.Int("batch", 1, "examples each step accumulates")
	steps := clioptions.IntOverride(flags, "steps", "required observed Muon steps")
	maxWall := clioptions.DurationOverride(flags, "max-wall", "optional projected-wall bound")
	out := flags.String("out", "", "directory the adapter's checkpoint publishes to")
	adapterOut := flags.String("adapter", "", "optional directory the PEFT adapter is written to")
	served := flags.String("served", "", "optional model directory the merged transformer publishes to, beside the base's other components")
	heldout := flags.String("heldout", "", "optional manifest of pictures the run never trains on, judged on fixed paths before and after it")
	report := flags.String("report", "", "with -heldout: the file its reading is written to")
	proof := proofFlag(flags)
	if err := parseProving(flags, args, proof); err != nil {
		return err
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	name := flags.Name()
	if *model == "" || *manifest == "" || *out == "" || *steps <= 0 || *size <= 0 || *rank <= 0 || *alpha <= 0 || *batch <= 0 {
		return fmt.Errorf("%s: model, pictures, out, size, and positive steps, rank, alpha and batch required", name)
	}
	if (*heldout == "") != (*report == "") {
		return fmt.Errorf("%s: -heldout and -report go together", name)
	}
	pictures, identity, err := trainingworkflow.PictureManifest(*manifest)
	if err != nil {
		return err
	}
	directory := roots.ResolveModelPath(*model)
	if *served != "" {
		if err := mosstrain.CheckServedTarget(directory, *served); err != nil {
			return err
		}
	}
	weights, err := trainingworkflow.IdentifyModelWeights(directory)
	if err != nil {
		return err
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer store.Close()
	session, err := openSessionOver(ctx, store, weights, identity,
		generationContract(trainingprogram.ObjectiveFlowMatching, recipecontract.ModalityText, recipecontract.ModalityImage, trainingprogram.MetricImagePSNRUnit))
	if err != nil {
		return err
	}
	session.proof = *proof
	defer session.settle(ctx, &err)
	profile, err := latentimage.ResolveProfile(directory)
	if err != nil {
		return err
	}
	spec, err := latentimage.ReadRotaryTransformer(directory)
	if err != nil {
		return err
	}
	// What the files alone refuse is refused before a picture reaches the device.
	timesteps := profile.Sampling.TrainTimesteps
	if err := mosstrain.CheckTrainingGrid(timesteps, profile.Rotary.TrainingShift); err != nil {
		return err
	}
	var held []mossPicture
	if *heldout != "" {
		if held, _, err = trainingworkflow.PictureManifest(*heldout); err != nil {
			return err
		}
		if err := refuseTrainedHeldOut(pictures, held, *size); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
	}
	loadStarted := time.Now()
	var items []trainingworkflow.TrainingItem
	process := trainingdata.ImageProcessor(trainingdata.RoleTarget)
	for _, picture := range pictures {
		example, err := process(ctx, trainingdata.RawRecord{ID: picture.Path, Group: picture.Path, Data: picture.Data})
		if err != nil {
			return err
		}
		frame, err := trainingworkflow.MediaItem(picture.Path, example.Values[0])
		if err != nil {
			return err
		}
		caption, err := trainingworkflow.TextItem(picture.Path, picture.Caption)
		if err != nil {
			return err
		}
		items = append(items, frame, caption)
	}
	if _, err := session.authority.CheckInputs(items, nil); err != nil {
		return err
	}
	examples, largest, err := mossPrepare(ctx, directory, profile, pictures, *size)
	if err != nil {
		return err
	}
	fmt.Printf("prepared %d pictures in %s: %dx%d grid, up to %d text tokens\n", len(examples), time.Since(loadStarted).Round(time.Millisecond), largest.Width, largest.Height, largest.Text)
	var judged []mosstrain.Example
	var reading mossHeldout
	if *heldout != "" {
		for _, picture := range held {
			reading.Pictures = append(reading.Pictures, filepath.Base(picture.Path))
		}
		var bound mosstrain.Geometry
		if judged, bound, err = mossPrepare(ctx, directory, profile, held, *size); err != nil {
			return err
		}
		largest.Text = max(largest.Text, bound.Text)
		reading.Paths = mossHeldoutPaths
	}
	options := mosstrain.Options{Rank: *rank, Alpha: *alpha}
	plan, err := probeSession(trainingprogram.ObjectiveFlowMatching, *steps, mosstrain.ParameterCount(spec, options), *maxWall)
	if err != nil {
		return err
	}
	seed, err := plan.Seed("flow-path")
	if err != nil {
		return err
	}
	source, err := safetensors.OpenSource(filepath.Join(directory, "transformer"))
	if err != nil {
		return err
	}
	defer source.Close()
	shapes, err := latentimage.RotaryWeightShapes(spec)
	if err != nil {
		return err
	}
	tensors := func(name string) ([]float32, error) {
		tensor, known := source.Tensors[name]
		if !known {
			return nil, errors.New("the checkpoint holds no such tensor")
		}
		if err := mosstrain.CheckShape(shapes, name, tensor.Shape); err != nil {
			return nil, err
		}
		return safetensors.ReadF32(tensor)
	}
	// The adapter's factors start from initialization, which the policy gives P^-0.5, and they keep P^-0.6: on the recorded
	// 400-step run P^-0.5 held out at 0.7352, better on 31 of 32 pictures, and P^-0.6 at 0.7326, better on all of them.
	config := plan.Optimizer()
	trainer, err := mosstrain.New(ctx, spec, options, tensors, mosstrain.InitialAdapter(spec, options, uint64(seed)), config)
	if err != nil {
		return err
	}
	defer trainer.Close()
	if err := trainer.Reserve(ctx, largest); err != nil {
		return err
	}
	session.recordLoad(time.Since(loadStarted))
	fmt.Printf("trainable parameters=%d pictures=%d derived_lr=%.4g derived_momentum=%.4f\n", mosstrain.ParameterCount(spec, options), len(examples), config.BaseLearningRate, config.Momentum)
	// path draws an example's timestep and noise from a stream, the source's
	// uniform draw over its training grid.
	path := func(stream *rand.Rand, example mosstrain.Example) (noised, target []float32, timestep float64) {
		timestep = float64(1 + stream.IntN(timesteps))
		noise := make([]float32, len(example.Latent))
		for index := range noise {
			noise[index] = float32(stream.NormFloat64())
		}
		noised, target = mosstrain.FlowPath(example.Latent, noise, timestep/float64(timesteps))
		return noised, target, timestep
	}
	// judge reads each held-out picture on its fixed paths, one stream per picture.
	judge := func() ([]float64, error) {
		losses := make([]float64, len(judged))
		for index, example := range judged {
			stream := rand.New(rand.NewPCG(mossHeldoutSeed, uint64(index)))
			for range mossHeldoutPaths {
				noised, target, timestep := path(stream, example)
				loss, err := trainer.Loss(ctx, example, noised, target, timestep)
				if err != nil {
					return nil, err
				}
				losses[index] += loss / mossHeldoutPaths
			}
		}
		return losses, nil
	}
	if reading.Base, err = judge(); err != nil {
		return err
	}
	return boundedRun{name: name, plan: plan, session: session,
		step: func(step int) (optimizer.ObservedStepResult, error) {
			if err := trainer.Clear(); err != nil {
				return optimizer.ObservedStepResult{}, err
			}
			stream := rand.New(rand.NewPCG(uint64(seed), uint64(step)))
			var total float64
			for range *batch {
				index := stream.IntN(len(examples))
				for _, item := range items[2*index : 2*index+2] {
					if err := session.authority.ReadInput(item); err != nil {
						return optimizer.ObservedStepResult{}, err
					}
				}
				example := examples[index]
				noised, target, timestep := path(stream, example)
				loss, err := trainer.Accumulate(ctx, example, noised, target, timestep)
				if err != nil {
					return optimizer.ObservedStepResult{}, err
				}
				total += loss
			}
			norm, err := trainer.Gather(*batch)
			if err != nil {
				return optimizer.ObservedStepResult{}, err
			}
			return trainer.Apply(total/float64(*batch), norm)
		},
		loss: func() (float64, error) {
			stream := rand.New(rand.NewPCG(uint64(seed), ^uint64(0)))
			var total float64
			count := min(len(examples), mossLossExamples)
			for _, example := range examples[:count] {
				noised, target, timestep := path(stream, example)
				loss, err := trainer.Loss(ctx, example, noised, target, timestep)
				if err != nil {
					return 0, err
				}
				total += loss
			}
			return total / float64(count), nil
		},
		publish: func(ctx context.Context) error {
			if err := session.publishPlanned(ctx, *out, trainer, plan.Updates()); err != nil {
				return err
			}
			adapter := trainer.Adapter(peft.Config{BaseModel: directory, Rank: *rank, Alpha: *alpha})
			if *adapterOut != "" {
				if err := peft.Save(*adapterOut, adapter); err != nil {
					return err
				}
			}
			if *served != "" {
				if err := mosstrain.PublishServed(directory, *served, adapter); err != nil {
					return err
				}
			}
			if *heldout == "" {
				return nil
			}
			if reading.Trained, err = judge(); err != nil {
				return err
			}
			return jsonfile.Write(*report, reading, mossReportMode)
		},
	}.train(ctx)
}
