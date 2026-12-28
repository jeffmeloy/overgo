package main

import (
	"bytes"
	"context"
	"fmt"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/controllertrain"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/optimizer"
	"overgo/internal/oscillatorimage"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
	"overgo/internal/scratchmodel"
	"overgo/internal/tabularicl"
	"overgo/internal/testcheck"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
	"overgo/internal/workflowrecipe"
)

// Start the registered commands with real scratch inputs. The dummy model
// bytes deliberately cannot execute. Admission must fail on the input first.
func TestEveryTrainingRouteChecksInputUse(t *testing.T) {
	for name := range trainRoutes {
		t.Run(name, func(t *testing.T) {
			ctx := t.Context()
			roots, store := overgodbtest.DataRoot(t)
			t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
			write := func(dir, name string, data []byte) string {
				path := filepath.Join(dir, name)
				testcheck.NoError(t, os.WriteFile(path, data, 0600))
				return path
			}
			model := write(roots.Models, "model.safetensors", []byte("synthetic weights"))
			raw := []byte(`{"x":"source","y":"target","canary_string":"held-out question"}`)
			text := write(roots.Datasets, "text", raw)
			out := filepath.Join(roots.Checkpoints, "out")
			var args []string
			want := "prohibited canary"
			holdOut := func(file string, data []byte) {
				dir := filepath.Join(roots.Datasets, "held-out")
				testcheck.NoError(t, os.Mkdir(dir, 0700))
				write(dir, file, data)
				want = "held-out overlap shared=1"
			}
			switch name {
			case "mixture", "thoughtbank", "seq2seq":
				args = []string{"-model", roots.Models, "-dataset", text}
				if name == "thoughtbank" {
					write(roots.Models, thoughtbankCheckpoint, []byte("synthetic weights"))
					args = append(args, "-rows", "1", "-layer", "0")
				}
				if name == "seq2seq" {
					args = append(args, "-input-field", "x", "-target-field", "y")
				}
			case "adapter", "e4b":
				args = []string{"-model", model, "-dataset", text}
			case "hybrid-stack":
				args = []string{"-model", model, "-fixture", write(roots.Datasets, "fixture.json", []byte(`{"cases":[{"name":"capital","prompt_ids":[1,2],"canary_string":"held out"}]}`))}
			case "mot":
				testcheck.NoError(t, os.Remove(model))
				testcheck.NoError(t, safetensors.Save(filepath.Join(roots.Models, "model-1-of-1.safetensors"), map[string][]float32{"w": {1}}, map[string][]int{"w": {1}}, nil))
				args = []string{"-model", roots.Models, "-fixtures", roots.Datasets, "-stimulus", text, "-binding", "rxbrain"}
			case "flow-organ":
				args = []string{"-model", roots.Models, "-stimulus", text, "-rows", "1"}
			case "dit":
				testcheck.NoError(t, os.Remove(model))
				testcheck.NoError(t, safetensors.Save(filepath.Join(roots.Models, "diffusion_pytorch_model.safetensors"), map[string][]float32{"w": {1}}, map[string][]int{"w": {1}}, nil))
				write(roots.Datasets, "g3_denoise.json", []byte("{}"))
				args = []string{"-model-dir", roots.Models, "-fixtures", roots.Datasets, "-stimulus", text, "-schedule-index", "0", "-vidgen-root", roots.Datasets}
			case "moss", "diffusionimage":
				var data bytes.Buffer
				testcheck.NoError(t, png.Encode(&data, image.NewRGBA(image.Rect(0, 0, 8, 8))))
				write(roots.Datasets, "image.png", data.Bytes())
				if name == "moss" {
					manifest := []byte("image.png\tred apple\n")
					holdOut("pictures.bin", trainingworkflow.MediaIdentity(manifest, [][]byte{data.Bytes()}))
					args = []string{"-model", roots.Models, "-pictures", write(roots.Datasets, "pictures", manifest), "-size", "8", "-rank", "1", "-batch", "1", "-alpha", "1"}
				} else {
					// The bytes differ, but the processor reads the same pixels.
					holdOut("other.png", append(data.Bytes(), 0))
					args = []string{"-model", roots.Models, "-images", write(roots.Datasets, "pictures", []byte("image.png\n"))}
				}
			case "graft":
				tokens := write(roots.Datasets, "tokens", []byte("[1,2,3,4,1,2]"))
				want = "held-out overlap shared=1"
				args = []string{"-record", roots.Store, "-target", roots.Models, "-donor", roots.Models, "-tokens", tokens, "-window", "2"}
			case "codec":
				pair := writeBridgedPair(t, roots.Models)
				manifest := []byte("text\n")
				holdOut("clips.bin", trainingworkflow.MediaIdentity(manifest, [][]byte{raw}))
				args = []string{"-pair", filepath.Dir(pair.Bridge), "-frames", write(roots.Datasets, "clips", manifest), "-cache", t.TempDir(), "-batch", "1"}
			case "caption-projector":
				capture := filepath.Join(roots.Datasets, "capture")
				sample := evaluation.CapturedCaption{CaptionTrainingClip: evaluation.CaptionTrainingClip{Vid: "apple", Source: "source", Caption: "red apple"}, Frame: testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, raw))(t)}
				testcheck.NoError(t, jsonfile.Write(capture, evaluation.CaptionTrainingCapture{TextModel: roots.Models, Tokens: roots.Datasets, EncoderWidth: 1, TextWidth: 1, Samples: []evaluation.CapturedCaption{sample}}, 0600))
				write(roots.Datasets, sample.Vid+captionTokensSuffix, []byte("replacement tokens"))
				want = "frame apple differs from the tokens the capture recorded"
				args = []string{"-capture", capture, "-from", model, "-placeholder", "image", "-batch", "1", "-held", "0"}
			case "encoder-bridge":
				clip := trainingworkflow.BytesItem("first", raw)
				picture := []float32{0, 0, 0}
				write(roots.Datasets, "text", []byte("replacement clip"))
				if _, err := frameItems(text, clip, picture, 1); err == nil || !strings.Contains(err.Error(), "changed during decode") {
					t.Fatalf("changed clip: %v", err)
				}
				write(roots.Datasets, "text", raw)
				items := testcheck.Must(frameItems(text, clip, picture, 1))(t)
				var authority trainingworkflow.SessionAuthority
				copy := items[1]
				copy.Name = "recoded"
				if _, err := authority.CheckSelection(ctx, store, items, []trainingworkflow.TrainingItem{copy}); err == nil || !strings.Contains(err.Error(), "shared=1") {
					t.Fatalf("copied judgment frame: %v", err)
				}
				testcheck.Must(authority.CheckSelection(ctx, store, items, nil))(t)
				return
			case "oscillatorimage":
				construction, processor, err := bootstrapConstruction(oscillatorimage.Config{ModelType: "fixture"}, testMatrix.End, 1, raw)
				testcheck.NoError(t, err)
				session := testcheck.Must(scratchSession(ctx, store, construction, processor,
					generationContract(trainingprogram.ObjectiveLatentL2, recipecontract.ModalityText, recipecontract.ModalityImage, trainingprogram.MetricImagePSNRUnit)))(t)
				session.data = raw
				plan := testcheck.Must(probeSession(session.authority.Objective, 2, testMatrix.End, 0))(t)
				matrix := newHostMatrix(t, session.authority.Objective, plan.Optimizer())
				err = (boundedRun{name: name, plan: plan, session: session, loss: matrix.loss,
					step: func(int) (optimizer.ObservedStepResult, error) { return matrix.step(), nil },
				}).train(ctx)
				if steps := matrix.Snapshot().Step; err == nil || !strings.Contains(err.Error(), want) || steps != 0 {
					t.Fatalf("scratch declaration: %v after %d steps, want %q before any", err, steps, want)
				}
				return
			case "controller":
				checkControllerFixture(t)
				return
			case "tabular", "seriesforecast":
				checkObjectiveFixture(t, name)
				return
			case "speech":
				checkSpeechFixture(t)
				return
			default:
				t.Fatalf("no training input exercise for %q", name)
			}
			testcheck.NoError(t, store.Close())
			err := runRoute(ctx, append([]string{name, "-steps", "2", "-out", out}, args...))
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("got %v, want %q before optimization", err, want)
			}
			if _, err := os.Stat(out); !os.IsNotExist(err) {
				t.Fatalf("refused input produced checkpoint: %v", err)
			}
			// Some routes finish input checks after session admission. No
			// admitted session may have consumed a batch or sampled a step.
			recorded := overgodbtest.OpenReadOnly(t, roots.Store)
			sessions := testcheck.Must(recorded.RecentArtifacts(ctx, artifact.KindEvidence, 1, func(d artifact.Descriptor) bool {
				return d.Schema == runrecord.ServingObservationSchema
			}))(t)
			for _, session := range sessions {
				observation := testcheck.Must(runrecord.RequireServingObservation(ctx, recorded, session.Descriptor.ID))(t)
				if observation.Outcome != runrecord.OutcomeFailed || observation.Usage.InputTokens != 0 {
					t.Fatalf("refused session: %+v", observation)
				}
				for _, sample := range observation.Hardware {
					if sample.Stage == runrecord.ServingHardwarePrefill {
						t.Fatal("refused session sampled an optimizer step")
					}
				}
			}
		})
	}
}

func checkObjectiveFixture(t *testing.T, name string) {
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	var data trainingworkflow.ObjectiveData
	var model, alias string
	var err error
	if name == "tabular" {
		var tables []tabularicl.Request
		for i := range 8 {
			tables = append(tables, tabularicl.Request{Task: tabularicl.TaskClassification, Rows: 4, Cols: 1, TrainRows: 2, X: []float32{float32(i / 2), 1, 2, 3}, Y: []float32{0, 1, 0, 1}})
		}
		objective, path := registerTableSplit(t, ctx, store, roots.Models, tables, nil, trainingprogram.MetricTableAccuracy)
		model, alias = path, tableObjectiveAlias
		_, data, err = objectiveRequests(ctx, store, objective, tabularicl.TaskClassification)
	} else {
		corpus := filepath.Join(roots.Datasets, "curves")
		testcheck.NoError(t, os.Mkdir(corpus, 0700))
		var values []float64
		for i := range 12 {
			values = append(values, float64(i), 500, float64(i), 0.1)
		}
		for i, id := range []string{"a", "b", "c", "d", "e", "f", "g", "h"} {
			values[2] = float64(i / 2)
			testcheck.NoError(t, os.WriteFile(filepath.Join(corpus, id+".json"), []byte(`{"x":`+jsonFloats(values)+"}"), 0600))
		}
		source, split := registerSplit(t, ctx, store, "curves", corpus, 8, nil)
		alias = "objective.registered.curves"
		objective, path := registerObjective(t, ctx, store, roots.Models, alias, trainingprogram.ObjectiveSpec{Name: "curves", Kind: trainingprogram.ObjectiveForecast, Signature: forecastSignature, Dataset: source, Split: split, Metric: trainingprogram.MetricForecastMAE})
		model = path
		data, err = objectiveExamples(ctx, store, objective, 4, 2)
	}
	testcheck.NoError(t, err)
	_, err = trainingworkflow.RunHeldout(ctx, store, trainingworkflow.HeldoutRun{Alias: alias, ModelPath: model, Data: data, Host: true, Proof: true,
		Train: func(context.Context, artifact.ID, []trainingworkflow.HeldoutExample) (trainingprogram.Checkpoint, error) {
			t.Fatal("overlap reached training")
			return trainingprogram.Checkpoint{}, nil
		},
		Predict: func(trainingworkflow.HeldoutExample) (trainingworkflow.HeldoutPrediction, error) {
			t.Fatal("overlap reached judgment")
			return trainingworkflow.HeldoutPrediction{}, nil
		},
	})
	if err == nil || !strings.Contains(err.Error(), "held-out overlap") {
		t.Fatalf("copied record admitted: %v", err)
	}
}

func checkControllerFixture(t *testing.T) {
	_, store, model, file := routeFixture(t)
	session := testcheck.Must(recipeSessionOver(t.Context(), store, model, testcheck.Must(os.ReadFile(file))(t), trainingworkflow.TokenContract))(t)
	spec := controllerCorpusSpec()
	corpus := testcheck.Must(controllertrain.Compile(spec))(t)
	split := scratchmodel.Split{Train: corpus.TrainingDocuments()}
	read := testcheck.Must(checkControllerInputs(session.authority, spec, corpus, split))(t)
	for _, doc := range split.Train {
		testcheck.NoError(t, read(doc))
	}
	if err := read("outside the selected documents"); err == nil {
		t.Fatal("accepted an unselected controller document")
	}
	spec.Holdout[0].Prompt = spec.Train[0].Prompt
	if _, err := checkControllerInputs(session.authority, spec, corpus, split); err == nil || !strings.Contains(err.Error(), "shared=") {
		t.Fatalf("copied controller request: %v", err)
	}
}

func checkSpeechFixture(t *testing.T) {
	_, store, model, file := routeFixture(t)
	session := testcheck.Must(recipeSessionOver(t.Context(), store, model, testcheck.Must(os.ReadFile(file))(t), trainingworkflow.TokenContract))(t)
	example := trainingdata.Example{ID: "utterance", Group: "reader", Values: []trainingdata.Value{
		{Modality: recipecontract.ModalityText, Data: []byte("a different question")},
		{Modality: recipecontract.ModalityAudio, SampleRate: 16000, Encoding: trainingdata.EncodingFloat32LE, Shape: []int{2}, Data: tokenBytes([]float32{0, 1})},
	}}
	items := testcheck.Must(trainingworkflow.AudioItems(example))(t)
	example.ID = "copy"
	example.Values[0].Data = []byte("alternate transcript")
	other := testcheck.Must(trainingworkflow.AudioItems(example))(t)
	if n, err := session.authority.CheckInputs(items, other); err == nil || n != 1 {
		t.Fatalf("same decoded recording under another name: %d %v", n, err)
	}
}

// controllerCorpusSpec is the smallest controller corpus: one training and
// one held-out record for the component and the training-workflow action of
// every modality.
func controllerCorpusSpec() controllertrain.Spec {
	actions := []controllertrain.Action{
		{Scope: controllertrain.ScopeComponent, Task: recipe.TaskGeneration, Modality: controllertrain.ModalityText, Module: workflowrecipe.ModuleGenerate},
		{Scope: controllertrain.ScopeComponent, Task: recipe.TaskProjection, Modality: controllertrain.ModalityImage, Module: workflowrecipe.ModuleProjectImage},
		{Scope: controllertrain.ScopeComponent, Task: recipe.TaskProjection, Modality: controllertrain.ModalityAudio, Module: workflowrecipe.ModuleProjectAudio},
		{Scope: controllertrain.ScopeComponent, Task: recipe.TaskProjection, Modality: controllertrain.ModalityVideo, Module: workflowrecipe.ModuleProjectVideo},
	}
	for _, modality := range []controllertrain.Modality{
		controllertrain.ModalityText, controllertrain.ModalityImage, controllertrain.ModalityAudio, controllertrain.ModalityVideo,
	} {
		actions = append(actions, controllertrain.Action{
			Scope: controllertrain.ScopeWorkflow, Task: recipe.TaskTraining, Modality: modality, Module: workflowrecipe.ModuleBatchDataset,
		})
	}
	source := controllertrain.GitSource{Commit: "0123456789abcdef0123456789abcdef01234567", Path: "internal/workflowrecipe/catalog.go"}
	// The scratch model's vocabulary is its training split's characters, so
	// every record's prompt carries all of them. Keep the train and holdout
	// markers the same width so the test exercises the full context.
	const prompt = "abcdefghijklmnopqrstuvwxyz 0123456789"
	var spec controllertrain.Spec
	for index, action := range actions {
		record := func(split string) controllertrain.Record {
			id := fmt.Sprintf("%s-%d", split, index)
			return controllertrain.Record{ID: id, Group: id, Source: source, Prompt: fmt.Sprintf("%s %c%d", prompt, split[0], index), Action: action}
		}
		spec.Train, spec.Holdout = append(spec.Train, record("train")), append(spec.Holdout, record("holdout"))
	}
	return spec
}
