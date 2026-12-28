package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image/png"
	"os"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/speechrecognition"
	"overgo/internal/strictjson"
)

// Each pin covers the sorted file names and file IDs of one complete
// capture, including its request, conditioning, output and producer binding.
// The ten requests use original procedural objects or original sentences,
// separate from development clips. No people or reference voices are used.
const pilotDirectory = "conditioned-quality-9bf19ba4a"

type mediaPilot struct {
	Protocol, Unsupported string
	Judge                 string
	Attempted, Failed     int
	Pairs                 []mediaPair
}

type mediaPair struct {
	Task              string
	Attempted, Failed int
	Cases             [2]mediaTake
}

type mediaTake struct {
	Name    string
	Files   map[string]artifact.ID
	Binding struct {
		Model, Recipe, Environment string
		Code                       string
		media.MP4Shape
	}
	Motion  *evaluation.ObjectMotion `json:",omitempty"`
	Speech  *wordCheck               `json:",omitempty"`
	Failure string                   `json:",omitempty"`
}

type wordCheck struct {
	Transcript                                               string
	Edits, Words, SwappedEdits, SwappedWords, UnchangedEdits int
}

type pilotInput struct {
	target evaluation.ObjectTarget
	text   string
	output []byte
}

func (take *mediaTake) load(ctx context.Context, dir, task, pin string) (pilotInput, error) {
	files := []string{"request.json", "binding.json"}
	output := "output.mp4"
	switch task {
	case "drama":
		output = "output.wav"
	case "camera":
		files = append(files, "start.png")
	case "control":
		files = append(files, "source.mp4")
	case "inp", "h3":
		files = append(files, "start.png", "end.png")
	default:
		return pilotInput{}, errors.New("unknown pilot task")
	}
	raw := make(map[string][]byte)
	take.Files = make(map[string]artifact.ID)
	for _, file := range append(files, output) {
		data, err := os.ReadFile(filepath.Join(dir, take.Name, file))
		if err != nil {
			return pilotInput{}, err
		}
		id, err := artifact.IdentifyBytes(artifact.KindFile, data)
		if err != nil {
			return pilotInput{}, err
		}
		raw[file], take.Files[file] = data, id
	}
	id, err := artifact.JSONID(artifact.KindEvidence, take.Files)
	if err != nil {
		return pilotInput{}, err
	}
	if id.DigestHex() != pin {
		return pilotInput{}, fmt.Errorf("%s evidence changed (%s)", take.Name, id)
	}
	if err := strictjson.DecodeBytes(raw["binding.json"], &take.Binding); err != nil {
		return pilotInput{}, err
	}
	input := pilotInput{output: raw[output]}
	if task == "drama" {
		var line struct {
			Text string
			Seed int
		}
		if err := strictjson.DecodeBytes(raw["request.json"], &line); err != nil {
			return pilotInput{}, err
		}
		input.text = line.Text
		return input, nil
	}
	if task == "control" {
		input.target.Frames, err = traceClip(ctx, raw["source.mp4"], take.Binding.MP4Shape)
		return input, err
	}
	if task == "camera" {
		var settings map[string]any
		if err := strictjson.DecodeBytes(raw["request.json"], &settings); err != nil {
			return pilotInput{}, err
		}
		switch settings["camera_move"] {
		case "Zoom In":
			input.target.Zoom = 1
		case "Zoom Out":
			input.target.Zoom = -1
		default:
			return pilotInput{}, errors.New("unsupported camera move")
		}
	}
	for _, file := range files[2:] {
		picture, err := png.Decode(bytes.NewReader(raw[file]))
		if err != nil {
			return pilotInput{}, err
		}
		f, err := evaluation.TraceObject(picture)
		if err != nil {
			return pilotInput{}, err
		}
		input.target.Frames = append(input.target.Frames, f)
	}
	return input, nil
}

func traceClip(ctx context.Context, raw []byte, want media.MP4Shape) ([]evaluation.FrameTrace, error) {
	shape, err := media.MP4FrameGrid(raw)
	if err != nil {
		return nil, err
	}
	if shape != want {
		return nil, fmt.Errorf("unexpected video grid %+v, want %+v", shape, want)
	}
	frames, err := media.DecodeEncodedVideo(ctx, raw, "", float64(shape.FPS), shape.Frames+1)
	if err != nil {
		return nil, err
	}
	if len(frames) != shape.Frames {
		return nil, fmt.Errorf("decoded %d of %d frames", len(frames), shape.Frames)
	}
	trace := make([]evaluation.FrameTrace, len(frames))
	for i, f := range frames {
		if trace[i], err = evaluation.TraceObject(f); err != nil {
			return nil, fmt.Errorf("frame %d: %w", i, err)
		}
	}
	return trace, nil
}

func (take *mediaTake) score(ctx context.Context, input, other pilotInput, judge *speechrecognition.Recognizer) error {
	if input.text == "" {
		track, err := traceClip(ctx, input.output, take.Binding.MP4Shape)
		if err != nil {
			return err
		}
		motion, err := evaluation.MeasureObjectMotion(track, input.target, other.target)
		if err != nil {
			return err
		}
		take.Motion = &motion
		return nil
	}
	sound, _, err := media.DecodeAudio(ctx, input.output, uint64(len(input.output)))
	if err != nil {
		return err
	}
	transcript, err := listenToTake(ctx, judge, sound.Samples, int(sound.Format.SampleRate))
	if err != nil {
		return err
	}
	words := &wordCheck{Transcript: transcript}
	words.Edits, words.Words = evaluation.SpokenWords(input.text, transcript)
	words.SwappedEdits, words.SwappedWords = evaluation.SpokenWords(other.text, transcript)
	words.UnchangedEdits, _ = evaluation.SpokenWords(input.text, input.text)
	take.Speech = words
	return nil
}

func readHeldMedia(ctx context.Context, roots dataroot.Roots) (report mediaPilot, result error) {
	report.Protocol = "Border contrast, RGB MAE and word round trip v1. ColorZoom exploratory after inspecting zoom out. Descriptive pairs only"
	report.Unsupported = "No semantic or human identity, depth accuracy, realism, speaker similarity, lip sync or long-form judgment"
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), pilotDirectory)
	for _, pair := range []struct {
		task string
		pins [2]string
	}{
		{"inp", [2]string{"61af9d85d3c1d4d6d98ca42de663583cecc2d506d58210c265dfc44d778b0a00", "e9d183c9cb77588a2ad1291d62023429a1d7af857bf1be75c5acf92d302b4e3e"}},
		{"h3", [2]string{"a0e41ba29395ae4b17b9a0c1bf3199cb8c4c79d8c09d4ef5369ed1f2ed681e37", "21be25800e1843f63f35d016fe3a3625cf8886d9490364a2b45ea63977f3b644"}},
		{"control", [2]string{"25dc868449926afd148c9e5669baf72c4f806804448e60d31ffc330bf7450bad", "9e45761cc064ba303aa95974bad5d21d0d3ff3154234e8489cd6f1d0d6f932bc"}},
		{"camera", [2]string{"1d311942c7adec504bf5cca3230ce393ce47b5f3a7a804c22ccb6f205ee1d77a", "86feedbf12ca3369e0ffcab523784e0c8976fd2ffe30d7db8b111257fd3ce06b"}},
		{"drama", [2]string{"4a8ccc28c7ddb0db6be145fb9f581ff6e613243d0e3180b98cc6687cf0f327b4", "58b6afb137c966101a78007fbd21776910fedc04ec8cafa38bfd7e3a0a58fa1d"}},
	} {
		p := mediaPair{Task: pair.task, Attempted: len(pair.pins)}
		var inputs [2]pilotInput
		var problems [2]error
		for i, pin := range pair.pins {
			take := &p.Cases[i]
			take.Name = fmt.Sprintf("%s-%d", pair.task, i)
			inputs[i], problems[i] = take.load(ctx, dir, pair.task, pin)
		}
		// A missing partner prevents the crossed comparison in both directions.
		unavailable := errors.Join(problems[:]...)
		var judge *speechrecognition.Recognizer
		if pair.task == "drama" && unavailable == nil {
			path := filepath.Join(roots.Models, "nemotron-3.5-asr-streaming-0.6b")
			recipe, err := mediacapability.RecognizerRecipe(path)
			if err != nil {
				unavailable = err
			} else {
				report.Judge = recipe.String()
				judge, unavailable = mediacapability.OpenRecognizer(ctx, path, speechJudgeMemoryBytes)
			}
		}
		for i := range p.Cases {
			take := &p.Cases[i]
			err := unavailable
			if err == nil {
				err = take.score(ctx, inputs[i], inputs[1-i], judge)
			}
			if err != nil {
				take.Failure = err.Error()
				p.Failed++
				result = errors.Join(result, fmt.Errorf("%s: %w", take.Name, err))
			}
		}
		if judge != nil {
			result = errors.Join(result, judge.Close())
		}
		report.Attempted += p.Attempted
		report.Failed += p.Failed
		report.Pairs = append(report.Pairs, p)
	}
	return report, result
}
