package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/discovery"
	"overgo/internal/hfconvert"
	"overgo/internal/inference"
	"overgo/internal/jsonfile"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/pilot"
	"overgo/internal/projector"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
	"overgo/internal/server"
)

// retrievalFiles checks every input of the pinned independent Transformers recording.
// Qwen/Qwen3-VL-Embedding-2B at 9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda,
// SHA-256 of the canonical file name to digest map checked on all three public routes.
func retrievalFiles(directory string) (artifact.Content, artifact.ID, error) {
	files := map[string]string{}
	err := filepath.WalkDir(dataroot.ReadPath(directory), func(path string, entry fs.DirEntry, err error) error {
		if err != nil || entry.IsDir() {
			return err
		}
		if !entry.Type().IsRegular() {
			return fmt.Errorf("evaluate: unexpected retrieval input %s", path)
		}
		name, err := filepath.Rel(directory, path)
		if err != nil {
			return err
		}
		id, err := artifact.IdentifyFile(artifact.KindFile, path)
		if err == nil {
			files[filepath.ToSlash(name)] = id.DigestHex()
		}
		return err
	})
	if err != nil {
		return artifact.Content{}, artifact.ID{}, err
	}
	manifest, err := artifact.JSONContent(artifact.JSONContract(artifact.KindFile, "overgo/retrieval-files/v1"), files)
	if err != nil || manifest.Descriptor.ID.DigestHex() != pilot.RetrievalFilesDigest {
		return artifact.Content{}, artifact.ID{}, errors.Join(err, errors.New("evaluate: embedding inputs differ from the qualified reference"))
	}
	tokenizer, err := artifact.ParseID("file:sha256:" + files["tokenizer.json"])
	return manifest, tokenizer, err
}

// releaseSession loads the candidate only on a cache miss, sharing it across both galleries.
type releaseSession struct {
	store      *overgodb.Store
	loaded     *modelrecipe.LoadedProgram
	projection modelintake.ProjectionCandidate
	runner     *inference.Runner
	images     modelapi.ProjectorSession
	handler    *server.Handler
}

func (s *releaseSession) close() error {
	var err error
	if s.handler != nil {
		err = s.handler.Close()
	}
	if s.images != nil {
		err = errors.Join(err, s.images.Close())
	}
	if s.runner != nil {
		err = errors.Join(err, s.runner.Close())
	}
	return errors.Join(err, s.loaded.Close())
}

func (s *releaseSession) embed(ctx context.Context, in pilot.RetrievalInput) ([]float32, int, error) {
	var input any = in.Text
	if in.Image.Valid() {
		content, ok, err := artifact.ReadContent(ctx, s.store, in.Image)
		if err != nil || !ok || content.Descriptor.MediaType != media.PNGMediaType {
			return nil, 0, errors.Join(err, errors.New("evaluate: missing judged PNG"))
		}
		input = map[string]any{"prompt_string": "<__media__>", "multimodal_data": []string{"data:image/png;base64," + base64.StdEncoding.EncodeToString(content.Data)}}
	}
	payload, err := json.Marshal(map[string]any{"input": input})
	if err != nil {
		return nil, 0, err
	}
	if s.handler == nil {
		s.runner, err = inference.OpenWithProgram(ctx, s.loaded, inference.OpenOptions{})
		if err != nil {
			return nil, 0, err
		}
		s.images, err = projector.OpenSession(ctx, s.projection.ProjectorPath, projector.OpenOptions{CUDA: true, Directory: hfconvert.OpenProjectorDirectory, MediaPreprocess: s.projection.Processor})
		if err != nil {
			return nil, 0, err
		}
		s.handler, err = server.New(server.Config{ModelID: filepath.Base(s.projection.ProjectorPath), ImageProjector: s.images, Repository: s.store}, s.runner)
		if err != nil {
			return nil, 0, err
		}
	}
	request := httptest.NewRequestWithContext(ctx, http.MethodPost, "/v1/embeddings", bytes.NewReader(payload))
	request.Header.Set("Content-Type", "application/json")
	response := httptest.NewRecorder()
	s.handler.ServeHTTP(response, request)
	if response.Code != http.StatusOK {
		return nil, 0, fmt.Errorf("evaluate: embedding request returned %d: %s", response.Code, response.Body)
	}
	var result struct {
		Data []struct {
			Embedding []float32 `json:"embedding"`
		} `json:"data"`
		Usage struct {
			Tokens int `json:"total_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(response.Body.Bytes(), &result); err != nil || len(result.Data) != 1 {
		return nil, 0, errors.Join(err, errors.New("evaluate: incomplete embedding response"))
	}
	return result.Data[0].Embedding, result.Usage.Tokens, nil
}

// runReleaseRetrieval evaluates an inactive candidate under the validated processor and declared native placement.
func runReleaseRetrieval(ctx context.Context, roots dataroot.Roots, path, membership string) (err error) {
	start := time.Now()
	var sources curation.CandidateSources
	if err = jsonfile.DecodeStrict(dataroot.ReadPath(path), &sources); err != nil {
		return err
	}
	panel, err := sources.Seal(filepath.Dir(path))
	if err != nil {
		return err
	}
	member, err := artifact.ParseID(membership)
	if err != nil {
		return err
	}
	controls, err := panel.DevelopmentControls(member)
	if err != nil {
		return err
	}
	build, err := runrecord.ExecutableCodeCommit(".")
	if err != nil {
		return err
	}
	store, err := overgodb.OpenContext(ctx, roots.Store)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, store.Close()) }()
	frozen, text, pictures, err := pilot.ReleaseGalleries(ctx, store, roots, controls)
	if err != nil {
		return err
	}
	dir := roots.References("Qwen3-VL-Embedding-2B")
	files, tokenizer, err := retrievalFiles(dir)
	if err != nil {
		return err
	}
	candidate, err := modelintake.PrepareInferenceCandidate(ctx, store, dir, modelintake.SessionOverride{Set: true, Value: modelrecipe.DecodeSessionCapacity}, recipe.ResidencyDeviceNative)
	if err != nil {
		return err
	}
	projection, err := modelintake.PrepareProjectionCandidate(ctx, store, dir, dir)
	if err != nil {
		return err
	}
	if projection.Processor == nil || projection.Model.Manifest.ID != candidate.Definition.Model {
		return errors.New("evaluate: unbound retrieval processor")
	}
	if err = modelintake.RegisterCandidate(ctx, store, candidate); err != nil {
		return err
	}
	if err = modelintake.RegisterProjectionCandidate(ctx, store, projection); err != nil {
		return err
	}
	loaded, err := modelrecipe.ResolveCandidateGGUF(ctx, store, dir, hfconvert.OpenDirectory, candidate.Definition, candidate.Resolved, candidate.Inventory.Claim)
	if err != nil {
		return err
	}
	session := releaseSession{store: store, loaded: &loaded, projection: projection}
	defer func() { err = errors.Join(err, session.close()) }()
	policy, err := loaded.RuntimePolicy()
	if err != nil {
		return err
	}
	env, err := processReading().onCard(0)
	if err != nil {
		return err
	}
	if err = env.Publish(ctx, store, "release-retrieval"); err != nil {
		return err
	}
	runtime := pilot.RetrievalRuntime{
		Model: candidate.Definition.Model, Recipe: candidate.Definition.ID, Projection: projection.Definition.ID, Processor: projection.Processor.ID,
		Tokenizer: tokenizer, Files: files.Descriptor.ID, Policy: policy.ID, Kernels: frozen.Declaration.Kernels,
		CodeCommit: build, Environment: env.ID, Width: int(candidate.Resolved.Spec.EmbeddingLength),
	}
	reader := pilot.ReleaseRetriever{Store: store, Runtime: runtime, Embed: session.embed}
	report := pilot.RetrievalReading{Runtime: runtime, Controls: controls.ID, Slice: frozen.Declaration.ID, Native: frozen.Declaration.Protocol.NativeReceipt}
	if report.Text, err = reader.Rank(ctx, text); err != nil {
		return err
	}
	if report.Images, err = reader.Rank(ctx, pictures); err != nil {
		return err
	}
	ran, err := env.Ran()
	if err != nil || ran.ID != env.ID {
		return errors.Join(err, errors.New("evaluate: retrieval runtime libraries changed"))
	}
	cost := pilot.RetrievalCost{Calls: reader.Calls, Reused: reader.Reused}
	if session.runner != nil {
		language, err := session.runner.DeviceMemoryStats()
		if err != nil {
			return err
		}
		tower, err := session.images.DeviceMemoryStats(false)
		if err != nil {
			return err
		}
		cost.LanguagePeakBytes, cost.ProjectionPeakBytes = language.PeakBytes, tower.PeakBytes
	}
	cost.Elapsed = time.Since(start)
	run, err := report.Record(ctx, store, files, cost)
	if err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(struct {
		Run     artifact.ID         `json:"run"`
		Attempt pilot.RetrievalCost `json:"attempt"`
		pilot.RetrievalReading
	}{run, cost, report})
}

type pilotOptions struct {
	judgeWeights                                                        string
	weightReceipt, weightPackage                                        artifact.ID
	weightPanel, depth                                                  artifact.ID
	template, drawTemplate, judgeTemplate, replayTemplate               string
	weightInputs                                                        string
	bind, model, baseline, donor, capture, solve, condition, draw       string
	panel, judge, projector, search, compare, drawComparison            string
	judgeComparison, replayComparison, values, recoverDraw              string
	probe, judgeProbes, calibrate, compile, pack, memory, memoryResults string
	memoryControls                                                      bool
}

type pilotReceipt struct {
	Baseline artifact.ID                  `json:"baseline"`
	Handoff  dataset.Handoff              `json:"handoff"`
	Site     modelrecipe.ConditioningSite `json:"site"`
	Requests artifact.ID                  `json:"requests,omitzero"`
	Captures []pilot.PilotCapture         `json:"captures,omitempty"`
}

func qualifyReleaseRequest(ctx context.Context, roots dataroot.Roots, path string, publish bool, options pilotOptions) (err error) {
	var pair pilotReceipt
	var operation artifact.ID
	var drawn pilot.PilotDraws
	var judged pilot.PilotJudgments
	if options.replayComparison != "" {
		operation, err = artifact.ParseID(options.replayComparison)
		if err != nil || operation.Kind() != artifact.KindEvidence {
			return errors.New("evaluate: expected a frozen comparison receipt")
		}
	}
	if options.drawComparison != "" {
		operation, err = artifact.ParseID(options.drawComparison)
		if err != nil || operation.Kind() != artifact.KindProfile {
			return errors.New("evaluate: expected a frozen comparison profile")
		}
	}
	if id := cmp.Or(options.template, options.replayTemplate, options.drawTemplate, options.compare, options.probe, options.calibrate, options.compile, options.pack, options.weightInputs); id != "" {
		operation, err = artifact.ParseID(id)
		if err != nil || operation.Kind() != artifact.KindEvidence {
			if options.weightInputs != "" {
				return errors.New("evaluate: expected a frozen weight package")
			}
			if options.template != "" {
				return errors.New("evaluate: expected a frozen search or original calibration receipt")
			}
			if options.drawTemplate != "" || options.replayTemplate != "" {
				return errors.New("evaluate: expected a calibration receipt")
			}
			if options.pack != "" {
				return errors.New("evaluate: expected a frozen weight fit receipt")
			}
			if options.compile != "" {
				return errors.New("evaluate: expected a frozen probe receipt")
			}
			return errors.New("evaluate: expected a frozen search receipt")
		}
	}
	if options.search != "" {
		if err := jsonfile.DecodeStrict(dataroot.ReadPath(options.search), &judged); err != nil {
			return err
		}
		if judged.Projection.Kind() != artifact.KindEvidence || len(judged.Arms) == 0 || judged.Arms[0].Plan.Kind() != artifact.KindProfile {
			return errors.New("evaluate: expected recorded judgments including the native plan")
		}
	}
	if path := cmp.Or(options.judgeWeights, options.judgeComparison, options.judgeProbes, options.panel, options.judgeTemplate); path != "" {
		kind := artifact.KindEvidence
		if options.judgeWeights != "" || options.judgeComparison != "" {
			kind = artifact.KindProfile
		}
		if err := jsonfile.DecodeStrict(dataroot.ReadPath(path), &drawn); err != nil {
			return err
		}
		if drawn.Projection.Kind() != kind || drawn.Witness.Run.Kind() != artifact.KindRun || len(drawn.Draws) == 0 {
			return errors.New("evaluate: expected complete pilot draw receipts")
		}
		if options.judgeWeights == "" {
			operation = drawn.Projection
		}
	}
	if options.condition != "" || options.draw != "" || options.values != "" {
		id, kind := options.condition, "pool"
		if options.values != "" {
			id = options.values
		}
		if options.draw != "" {
			id, kind = options.draw, "projection"
		}
		operation, err = artifact.ParseID(id)
		if err != nil || operation.Kind() != artifact.KindEvidence {
			return fmt.Errorf("evaluate: expected a frozen %s input ID", kind)
		}
	}
	if options.solve != "" {
		if err := jsonfile.DecodeStrict(dataroot.ReadPath(options.solve), &pair); err != nil {
			return err
		}
		if len(pair.Captures) != 2 || pair.Captures[0].Stage == pair.Captures[1].Stage ||
			pair.Baseline.String() != options.baseline || pair.Handoff.Receipt.String() != options.bind {
			return errors.New("evaluate: incomplete or foreign capture pair")
		}
	}
	var request pilot.MixedReleaseRequest
	if err := jsonfile.DecodeStrict(dataroot.ReadPath(path), &request); err != nil {
		return err
	}
	store, err := overgodb.OpenContext(ctx, roots.Store)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, store.Close()) }()
	qualified, err := pilot.QualifyMixedRelease(ctx, store, roots, filepath.Dir(path), request, publish)
	if err != nil {
		return err
	}
	if options.memoryControls || options.memory != "" || options.memoryResults != "" {
		build, err := runrecord.ExecutableCodeCommit(".")
		if err != nil {
			return err
		}
		var result artifact.Content
		switch {
		case options.memoryControls:
			model, target, err := modelcli.ResolveModel(ctx, store, options.model)
			if err != nil {
				return err
			}
			suite, err := qualified.MemoryControls(ctx, store, build, model, target.Identity.Recipe)
			if err != nil {
				return err
			}
			return json.NewEncoder(os.Stdout).Encode(suite)
		case options.memoryResults != "":
			var records pilot.MemoryEvaluations
			if err := jsonfile.DecodeStrict(dataroot.ReadPath(options.memoryResults), &records); err != nil {
				return err
			}
			result, err = qualified.ScoreMemoryControls(ctx, store, records, build)
		default:
			var layout dataset.MemoryLayout
			if err := jsonfile.DecodeStrict(dataroot.ReadPath(options.memory), &layout); err != nil {
				return err
			}
			result, err = qualified.MeasureReleasedMemory(ctx, store, build, layout)
		}
		if err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(struct {
			Receipt artifact.ID     `json:"receipt"`
			Study   json.RawMessage `json:"study"`
		}{result.Descriptor.ID, result.Data})
	}
	proof := qualified.Handoff
	if options.bind != "" {
		return options.bindLocalPilots(ctx, store, qualified, pair, operation, roots, drawn, judged)
	}
	if publish {
		current, err := dataset.CurrentHandoff(ctx, store)
		if err != nil || current == nil || *current != proof {
			return errors.Join(err, errors.New("evaluate: published handoff could not be resolved"))
		}
		if _, err := pilot.ReleasedText(ctx, store, proof.Release, dataset.SliceViewDevelopment, request.Development); err != nil {
			return err
		}
	}
	return json.NewEncoder(os.Stdout).Encode(proof)
}

// bindLocalPilots checks the same generator and weight shapes that a native request uses.
func (o pilotOptions) bindLocalPilots(ctx context.Context, store *overgodb.Store, qualified pilot.QualifiedRelease, pair pilotReceipt, operation artifact.ID, roots dataroot.Roots, drawn pilot.PilotDraws, judged pilot.PilotJudgments) (err error) {
	model := o.model
	if qualified.Handoff.Receipt.String() != o.bind {
		return errors.New("evaluate: requested handoff differs from the qualified release")
	}
	var prior artifact.ID
	if o.baseline != "" {
		prior, err = artifact.ParseID(o.baseline)
		if err != nil || prior.Kind() != artifact.KindProfile {
			return errors.New("evaluate: expected a frozen pilot profile")
		}
	}
	source, err := discovery.Identified(ctx, store, model, mediacapability.Catalog()[recipe.TaskImageGen].Resolve)
	if err != nil {
		return err
	}
	def, _, err := source.Define(source.Inventory.Manifest.ID)
	if err != nil {
		return err
	}
	id, found := def.PrimaryDependency(recipe.DependencyProfile)
	if !found {
		return errors.New("evaluate: missing generator profile")
	}
	profile, err := latentimage.ReadProfile(ctx, store, id)
	if err != nil || profile.Rotary == nil {
		return errors.Join(err, errors.New("evaluate: generator lacks rotary text conditioning"))
	}
	spec, err := latentimage.ReadRotaryTransformer(model)
	if err != nil {
		return err
	}
	shapes, err := latentimage.RotaryWeightShapes(spec)
	if err != nil {
		return err
	}
	const name = latentimage.RotaryTextProjection + ".weight"
	shape := shapes[name]
	if len(shape) != 2 || shape[1] != uint64(spec.TextHidden) {
		return errors.New("evaluate: no native text projection in the serving graph")
	}
	weights, err := safetensors.OpenSource(filepath.Join(model, "transformer"))
	if err != nil {
		return err
	}
	site, err := (modelrecipe.ConditioningSite{Name: name, Inputs: shape[1], Outputs: shape[0]}).Checkpoint(weights.Tensors[name])
	if err = errors.Join(err, weights.Close()); err != nil {
		return err
	}
	frozen, err := qualified.BindPilots(ctx, store, def, site, uint64(profile.Prompt.MaxTokens), prior)
	if err != nil {
		return err
	}
	if o.weightInputs != "" {
		weight, patch, witness, err := qualified.WeightInputs(ctx, store, operation)
		if err != nil {
			return err
		}
		request, err := artifact.RequireTypedContent(ctx, store, witness.Request)
		if err != nil {
			return err
		}
		return withWeightInputs(ctx, roots, model, source.Inventory.Manifest, weight, patch, request.Data, witness.Image, func(root string, inputs weightInputs) error {
			if o.weightReceipt.Valid() {
				report, err := qualified.ReplayWeightAudit(ctx, store, o.weightReceipt, operation, inputs.Depth, pilotReplayer(store))
				if err != nil {
					return err
				}
				fmt.Fprintln(os.Stderr, report.Summary())
				return json.NewEncoder(os.Stdout).Encode(report)
			}
			if !o.weightPanel.Valid() && o.judgeWeights == "" {
				return json.NewEncoder(os.Stdout).Encode(inputs)
			}
			build, err := runrecord.ExecutableCodeCommit(".")
			if err != nil {
				return err
			}
			o.model, o.depth = root, inputs.Depth
			if o.judgeWeights != "" {
				o.weightPackage = operation
				return o.judgePilotImages(ctx, store, roots, qualified, build, drawn, judged, nil, nil)
			}
			return o.drawPilotImages(ctx, store, roots, qualified, profile, build, operation, nil, nil, nil)
		})
	}
	var requests artifact.ID
	var captures []pilot.PilotCapture
	closeEncoder := func(c *latentimage.ConditioningEncoder) { err = errors.Join(err, c.Close()) }
	if o.donor != "" {
		// Prove the local file against the frozen hybrid recipe without
		// starting a serving session or claiming the card for tokenization.
		candidate, err := modelintake.PrepareInferenceCandidate(ctx, store, o.donor, modelintake.SessionOverride{}, recipe.ResidencyHybridNative)
		if err != nil {
			return err
		}
		native, err := profile.OpenConditioningEncoder(filepath.Join(model, "tokenizer"), filepath.Join(model, "text_encoder"), site.Inputs)
		if err != nil {
			return err
		}
		defer closeEncoder(native)
		donor, err := profile.OpenConditioningEncoder(o.donor, o.donor, uint64(candidate.Resolved.Spec.EmbeddingLength))
		if err != nil {
			return err
		}
		defer closeEncoder(donor)
		requests, err = qualified.RecordPilotRequests(ctx, store, candidate.Definition, native.Tokenize, donor.Tokenize)
		if err != nil {
			return err
		}
		if o.recoverDraw != "" {
			log, err := os.ReadFile(dataroot.ReadPath(o.recoverDraw))
			if err != nil {
				return err
			}
			lost, err := qualified.RecoverPilotDraw(ctx, store, string(log), native.CheckRows)
			if err != nil {
				return err
			}
			return json.NewEncoder(os.Stdout).Encode(lost)
		}
		if operation.Valid() {
			prepare := pilotReplayer(store)
			if o.replayTemplate != "" {
				result, err := qualified.ReplayTemplateCalibration(ctx, store, roots, operation, prepare, native.CheckRows)
				if err != nil {
					return err
				}
				return json.NewEncoder(os.Stdout).Encode(result)
			}
			if o.replayComparison != "" {
				result, err := qualified.ReplayComparison(ctx, store, roots, operation, prepare, native.CheckRows, native.NextBatch(), donor.NextBatch())
				if err != nil {
					return err
				}
				return json.NewEncoder(os.Stdout).Encode(result)
			}
			build, err := runrecord.ExecutableCodeCommit(".")
			if err != nil {
				return err
			}
			if o.compile != "" || o.pack != "" {
				probe, frozen := operation, artifact.ID{}
				if o.pack != "" {
					probe, frozen = frozen, probe
				}
				load := func(site string) (pilot.WeightTeacher, error) { return pilotTeacher(roots, site, model) }
				result, err := qualified.CompilePilotWeight(ctx, store, roots, build, probe, frozen, probeSites, prepare, native.CheckRows, load)
				if err != nil {
					return err
				}
				return json.NewEncoder(os.Stdout).Encode(result)
			}
			if o.template != "" {
				if operation.String() == pilot.MatchedDonorResult {
					return prepareQwen4(ctx, roots, store, qualified, native, build, operation)
				}
				desc, found, err := store.Artifact(ctx, operation)
				if err != nil || !found {
					return errors.Join(err, errors.New("evaluate: missing calibration input"))
				}
				if desc.Schema == pilot.TemplateResultSchema {
					env, err := runrecord.CurrentEnvironment("cpu", "go-host")
					if err != nil {
						return err
					}
					result, err := qualified.PrepareTemplateCalibration(ctx, store, roots, build, env, operation, prepare, native.CheckRows, artifact.ID{}, native.NextBatch(), nil, nil)
					if err != nil {
						return err
					}
					return json.NewEncoder(os.Stdout).Encode(result)
				}
				dir := roots.References("Qwen3.5-2B-15852e8c")
				small, err := modelintake.PrepareInferenceCandidate(ctx, store, dir, modelintake.SessionOverride{}, recipe.ResidencyHybridNative)
				if err != nil {
					return err
				}
				if small.Definition.ID.String() != pilot.PublishedDonorRecipe {
					return errors.New("evaluate: changed published donor recipe")
				}
				if err = modelintake.RegisterCandidate(ctx, store, small); err != nil {
					return err
				}
				encoder, err := profile.OpenConditioningEncoder(dir, dir, uint64(small.Resolved.Spec.EmbeddingLength))
				if err != nil {
					return err
				}
				defer closeEncoder(encoder)
				env, err := processReading().onCard(0)
				if err != nil {
					return err
				}
				result, err := qualified.PrepareTemplateCalibration(ctx, store, roots, build, env, operation, prepare, native.CheckRows, small.Definition.ID, encoder.Tokenize, encoder.Capture, donor.Capture)
				if err != nil {
					return err
				}
				return json.NewEncoder(os.Stdout).Encode(result)
			}
			if o.calibrate != "" {
				result, err := qualified.CalibratePilots(ctx, store, roots, build, operation, prepare, native.CheckRows)
				if err != nil {
					return err
				}
				return json.NewEncoder(os.Stdout).Encode(result)
			}
			if o.values != "" {
				values, err := qualified.MeasurePilotValues(ctx, store, build, operation)
				if err != nil {
					return err
				}
				return json.NewEncoder(os.Stdout).Encode(values)
			}
			var comparison *pilot.PilotComparison
			if o.compare != "" || o.drawComparison != "" || o.judgeComparison != "" {
				comparison, err = qualified.PreparePilotComparison(ctx, store, roots, build, operation, prepare, native.CheckRows, native.NextBatch(), donor.NextBatch())
				if err != nil {
					return err
				}
				if o.compare != "" {
					return json.NewEncoder(os.Stdout).Encode(comparison.ComparisonInputs)
				}
			}
			if o.judgeTemplate != "" || o.panel != "" || o.judgeComparison != "" || o.judgeProbes != "" {
				return o.judgePilotImages(ctx, store, roots, qualified, build, drawn, judged, native, comparison)
			}
			if o.drawTemplate != "" || o.draw != "" || o.drawComparison != "" || o.probe != "" {
				return o.drawPilotImages(ctx, store, roots, qualified, profile, build, operation, native, donor, comparison)
			}
			rows, err := qualified.ConditionPilots(ctx, store, build, operation, native.CheckRows)
			if err != nil {
				return err
			}
			return json.NewEncoder(os.Stdout).Encode(rows)
		}
		if o.capture != "" {
			if requests.String() != o.capture {
				return errors.New("evaluate: capture requests differ from the frozen profile")
			}
			build, err := runrecord.ExecutableCodeCommit(".")
			if err != nil {
				return err
			}
			env, err := processReading().onCard(0)
			if err != nil {
				return err
			}
			if err := env.Publish(ctx, store, "conditioning-capture"); err != nil {
				return err
			}
			captures, err = qualified.CapturePilots(ctx, store, build, env, donor.Capture, native.Capture)
			if err != nil {
				return err
			}
		}
	}
	if o.solve != "" {
		if pair.Baseline != frozen || pair.Handoff != qualified.Handoff || pair.Site != site || pair.Requests != requests {
			return errors.New("evaluate: capture report differs from the qualified pilot")
		}
		build, err := runrecord.ExecutableCodeCommit(".")
		if err != nil {
			return err
		}
		fit, err := qualified.SolvePilot(ctx, store, build, pair.Captures)
		if err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(fit)
	}
	return json.NewEncoder(os.Stdout).Encode(pilotReceipt{frozen, qualified.Handoff, site, requests, captures})
}
