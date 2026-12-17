package main

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/cuda/device"
	"overgo/internal/devicelibraries"
	"overgo/internal/evaluation"
	"overgo/internal/latentvideo"
	"overgo/internal/mediacapability"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

// TestAnEnvironmentIsNamedAfterTheCardLoads holds a judge's session to the libraries of the card the judge opens on
// (libraries-everywhere/named-after-load). The judge opens at the first question put to it, and its answers are looked
// up under the session's environment before that, so the environment is named before the judge opens, from a reading
// of the card (cublas.CardLibraries, which a fixture stands in for here) that loads nothing: it names the libraries
// the judge's load will run on, and a reading taken after a driver or cuBLAS upgrade names another environment. A card
// whose libraries cannot be read opens no session. The session had been named from what the process had loaded,
// nothing, so a judge's answers outlived an upgrade.
func TestAnEnvironmentIsNamedAfterTheCardLoads(t *testing.T) {
	t.Parallel()
	judge := newCalibrationJudge(t)
	read := answerer{program: judge.identity, projection: modelrecipe.Activation{Definition: recipe.Definition{ID: judge.projection}},
		media: evaluation.MediaRuntime{Model: judge.identity.Model, Recipe: judge.identity.Recipe, Projection: judge.projection}}
	opened := 0
	files := &mediaFiles{root: t.TempDir()}
	runtime := projectionRuntime{mediaFiles: files, identity: read.media, projected: &answeringModel{open: func() (answering, error) {
		opened++
		return blurBlindJudge{files: files, asked: new(int)}, nil
	}}}
	value := manifest{CodeCommit: strings.Repeat("a", 40), Device: device.DefaultOrdinal()}
	card := devicelibraries.Card{Driver: "NVRM version: fixture kernel module 615.78.08", CUDA: 13040, Major: 8, Minor: 9, Processors: 114}
	upgraded := card
	upgraded.Driver = "NVRM version: fixture kernel module 620.10.01"
	named := map[string]string{}
	for name, libraries := range map[string]devicelibraries.Libraries{
		"the card": card.Libraries(130800), "after a cuBLASLt upgrade": card.Libraries(130900), "after a driver upgrade": upgraded.Libraries(130800),
	} {
		session := testcheck.Must(judgeSession(judge.store, judge.store, value, read, runtime, deviceReading{
			loaded: func() devicelibraries.Libraries { return devicelibraries.Libraries{} },
			card: func(ordinal int) (devicelibraries.Libraries, error) {
				if ordinal != value.Device {
					t.Errorf("%s: the reading is of card %d; the judge opens on %d", name, ordinal, value.Device)
				}
				return libraries, nil
			},
		}))(t)
		environment := session.campaign.Authorities().Environment
		if !reflect.DeepEqual(environment.Libraries, libraries) {
			t.Errorf("%s: the judge's session is named under libraries %+v; want %+v", name, environment.Libraries, libraries)
		}
		if other, seen := named[environment.ID.String()]; seen {
			t.Errorf("%s: the judge's session is under %s, the environment of %s", name, environment.ID, other)
		}
		named[environment.ID.String()] = name
	}
	if opened != 0 {
		t.Errorf("naming the session opened the judge %d times; it opens at the first question", opened)
	}
	unread := errors.New("fixture: the card answers nothing")
	if _, err := judgeSession(judge.store, judge.store, value, read, runtime, deviceReading{
		loaded: func() devicelibraries.Libraries { return devicelibraries.Libraries{} },
		card:   func(int) (devicelibraries.Libraries, error) { return devicelibraries.Libraries{}, unread },
	}); !errors.Is(err, unread) {
		t.Errorf("a judge whose card's libraries are unread opened a session: %v", err)
	}
}

// fixtureAutoencoder is an autoencoder on the card as a test opens one: it round-trips nothing.
type fixtureAutoencoder struct{}

func (fixtureAutoencoder) RoundTrip(context.Context, latentvideo.SourceVideo) (latentvideo.SourceVideo, latentvideo.SourceVideoShape, error) {
	return latentvideo.SourceVideo{}, latentvideo.SourceVideoShape{}, errors.New("fixture: the autoencoder round-trips nothing")
}

func (fixtureAutoencoder) Close(context.Context) error { return nil }

// capabilityLoad is the load of a capability session's runtime over the model published in store, which records in
// process what it loads on the card, as the process's record would (devicelibraries.Loaded).
type capabilityLoad func(t *testing.T, store *overgodb.Store, model artifact.ID, process *devicelibraries.Libraries) func(recipe.Definition) (evaluation.Runtime, func(context.Context) error, error)

// lazyJudge loads a generator's judge as openJudgedSession does: a judged runtime over a projection whose model opens
// at the first question put to it (lazyProjection), so the load opens nothing on the card and records nothing.
func lazyJudge(t *testing.T, store *overgodb.Store, model artifact.ID, _ *devicelibraries.Libraries) func(recipe.Definition) (evaluation.Runtime, func(context.Context) error, error) {
	return func(definition recipe.Definition) (evaluation.Runtime, func(context.Context) error, error) {
		runtime := projectionRuntime{mediaFiles: &mediaFiles{root: t.TempDir()}, projected: &answeringModel{open: func() (answering, error) {
			t.Error("naming the judged session opened its judge; the judge opens at the first question")
			return nil, errors.New("fixture: the judge opens at the first question")
		}}}
		return judgedRuntime{projectionRuntime: runtime, model: model, recipe: definition.ID, store: store},
			func(context.Context) error { return runtime.projected.Close() }, nil
	}
}

// lazyVQA loads a vqa model as openVQASession does (vqaLoad), which opens its card at each question.
func lazyVQA(t *testing.T, store *overgodb.Store, model artifact.ID, _ *devicelibraries.Libraries) func(recipe.Definition) (evaluation.Runtime, func(context.Context) error, error) {
	return vqaLoad(t.Context(), store, model, modelRequest{Path: t.TempDir(), MediaRoot: t.TempDir()})
}

// autoencoderLoading loads an autoencoder as openReconstructionSession does (reconstructionLoad), through an opener
// that, as mediacapability.OpenAutoencoder does on the card, makes its context there and loads the library its clips
// convolve through, which the process then records as loaded.
func autoencoderLoading(loaded devicelibraries.Libraries) capabilityLoad {
	return func(t *testing.T, _ *overgodb.Store, _ artifact.ID, process *devicelibraries.Libraries) func(recipe.Definition) (evaluation.Runtime, func(context.Context) error, error) {
		request := modelRequest{Path: t.TempDir(), MediaRoot: t.TempDir()}
		return reconstructionLoad(t.Context(), request, func(_ context.Context, path string) (mediacapability.Autoencoder, error) {
			if path != request.Path {
				t.Errorf("the autoencoder at %s was opened; the request names %s", path, request.Path)
			}
			*process = loaded
			return fixtureAutoencoder{}, nil
		})
	}
}

// TestEveryCUDACampaignNamesItsLibraries holds every campaign evaluate binds over work on a card to an environment
// that names the libraries the work runs on, before the campaign binds (evaluators-name-libraries). A generator's
// judge and a vqa model open their card at their first question, after their campaigns bind, so the load leaves the
// process naming nothing, and an autoencoder that loads cuBLAS at its first clip leaves it naming the card with no
// cuBLASLt build: each session reads its card (cublas.CardLibraries, a fixture here) and names what the reading does
// besides what the process loaded, cuDNN among it; an autoencoder whose open loaded cuDNN and cuBLAS reads no card. A
// judge of fixed media is named from the same reading. Each had bound the environment of a process that loaded
// nothing, or the card with no cuBLASLt or cuDNN, the environment every reading before libraries were named is under,
// so its answers were looked up there and kept across a driver, cuBLAS or cuDNN upgrade.
func TestEveryCUDACampaignNamesItsLibraries(t *testing.T) {
	t.Parallel()
	value := manifest{CodeCommit: hostedTestCommit, Device: device.DefaultOrdinal()}
	unnamed := testcheck.Must(cudaEnvironment(value.Device))(t)
	card := fixtureCard.Libraries(fixtureCuBLASLt)
	const cuDNN = 91300
	convolved, contextOnly := fixtureCard.Libraries(fixtureCuBLASLt), fixtureCard.Libraries(0)
	convolved.CuDNN, contextOnly.CuDNN = cuDNN, cuDNN
	for name, c := range map[string]struct {
		task   recipe.Task
		define capabilityDefiner
		load   capabilityLoad
		// want is what the session's environment names, and reads how often it read the card to name it.
		want  devicelibraries.Libraries
		reads int
	}{
		"the judge of an image generator":                      {recipe.TaskImageGen, generatorOf(modelrecipe.ModuleLatentImagePrepare, true), lazyJudge, card, 1},
		"the judge of a video generator":                       {recipe.TaskVideoGen, generatorOf(modelrecipe.ModuleOscillatorVideoPrepare, false), lazyJudge, card, 1},
		"a vqa model":                                          {recipe.TaskVQA, capabilityOf(recipe.TaskVQA), lazyVQA, card, 1},
		"an autoencoder whose open loaded cuDNN and no cuBLAS": {recipe.TaskReconstruction, capabilityOf(recipe.TaskReconstruction), autoencoderLoading(contextOnly), convolved, 1},
		"an autoencoder whose open loaded cuDNN and cuBLAS":    {recipe.TaskReconstruction, capabilityOf(recipe.TaskReconstruction), autoencoderLoading(convolved), convolved, 0},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			store, model, _ := publishedCapability(t, c.define, false)
			var process devicelibraries.Libraries
			reads := 0
			reading := deviceReading{
				loaded: func() devicelibraries.Libraries { return process },
				card: func(ordinal int) (devicelibraries.Libraries, error) {
					reads++
					if ordinal != value.Device {
						t.Errorf("the session read card %d; its work runs on card %d", ordinal, value.Device)
					}
					return card, nil
				},
			}
			session := testcheck.Must(openCapabilitySession(t.Context(), store, value, mediacapability.Source{Inventory: modelartifact.Inventory{Manifest: model}},
				c.task, nil, reading, c.load(t, store, model.ID, &process)))(t)
			defer func() { testcheck.NoError(t, session.Close()) }()
			environment := session.(*capabilitySession).campaign.Authorities().Environment
			if !reflect.DeepEqual(environment.Libraries, c.want) {
				t.Errorf("the session's campaign is bound under libraries %+v; want %+v", environment.Libraries, c.want)
			}
			if environment.ID == unnamed.ID {
				t.Errorf("the session's campaign is bound under %s, the environment of a process that loaded nothing", environment.ID)
			}
			if reads != c.reads {
				t.Errorf("naming the session read the card %d times; want %d", reads, c.reads)
			}
		})
	}
	judge := newCalibrationJudge(t)
	read := answerer{program: judge.identity, projection: modelrecipe.Activation{Definition: recipe.Definition{ID: judge.projection}},
		media: evaluation.MediaRuntime{Model: judge.identity.Model, Recipe: judge.identity.Recipe, Projection: judge.projection}}
	runtime := projectionRuntime{mediaFiles: &mediaFiles{root: t.TempDir()}, identity: read.media, projected: &answeringModel{open: func() (answering, error) {
		return nil, errors.New("fixture: the judge opens at the first question")
	}}}
	session := testcheck.Must(judgeSession(judge.store, judge.store, value, read, runtime, deviceReading{
		loaded: func() devicelibraries.Libraries { return devicelibraries.Libraries{} },
		card:   func(int) (devicelibraries.Libraries, error) { return card, nil },
	}))(t)
	if libraries := session.campaign.Authorities().Environment.Libraries; !reflect.DeepEqual(libraries, card) {
		t.Errorf("a judge of fixed media is bound under libraries %+v; want %+v", libraries, card)
	}
}

// TestPilotDrawNamesTheDecoderBuild verifies the identity before and after first convolution.
func TestPilotDrawNamesTheDecoderBuild(t *testing.T) {
	t.Parallel()
	card := devicelibraries.Card{Driver: "fixture", CUDA: 13040, Major: 8, Minor: 9, Processors: 114}
	before := card.Libraries(130800)
	after := before
	after.CuDNN = 91300
	loaded := devicelibraries.Libraries{}
	reading := deviceReading{
		loaded: func() devicelibraries.Libraries { return loaded },
		card:   func(int) (devicelibraries.Libraries, error) { return before, nil },
	}
	text := testcheck.Must(reading.onCard(0))(t)
	draw := testcheck.Must(reading.forDraw(0, func() (int, error) { return after.CuDNN, nil }))(t)
	if text.ID == draw.ID || !reflect.DeepEqual(draw.Libraries, after) || testcheck.Must(draw.On(after))(t).ID != draw.ID {
		t.Fatal("first image changed the binding or text acquired a decoder dependency")
	}
	upgrade := testcheck.Must(reading.forDraw(0, func() (int, error) { return after.CuDNN + 1, nil }))(t)
	if upgrade.ID == draw.ID {
		t.Fatal("changed cuDNN reused a draw")
	}
	loaded = after
	if _, err := reading.forDraw(0, func() (int, error) { return after.CuDNN + 1, nil }); err == nil {
		t.Fatal("mixed two decoder builds")
	}
	refused := errors.New("library unavailable")
	if _, err := reading.forDraw(0, func() (int, error) { return 0, refused }); !errors.Is(err, refused) {
		t.Fatal("lost decoder failure", err)
	}
}
