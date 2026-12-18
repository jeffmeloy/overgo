package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"io/fs"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/runrecord"
)

// How a judge's calibration makes its outputs worse (degradations).
const (
	// blurShare is the box radius of the blur as a share of a picture's shorter side, three passes making it close to a
	// Gaussian: a sixteenth keeps a picture's layout and takes its detail.
	blurShare = 16
	// blurPasses is how many box passes the blur makes.
	blurPasses = 3
	// noiseDeviation is the deviation of the noise added to each channel, of a channel's full 255.
	noiseDeviation = 64
	// channelFull is a channel's full value as image colours report it.
	channelFull = 0xffff
)

// unchanged names the version the degradations are read against: each output decoded and written again as it was, so
// a degraded output differs from it only by its degradation.
const unchanged = "unchanged"

// calibrationFolder is the folder of a calibration's media root its outputs' versions are written under, by whether they
// are clips.
var calibrationFolder = map[bool]string{false: "pictures", true: "clips"}

// degradation is one way an output is made worse: each frame changed alike, the clip as a whole (frozen), or the
// output replaced by another prompt's (swapped).
type degradation struct {
	name    string
	frame   func(picture image.Image, seed uint64) image.Image
	clip    bool
	swapped bool
}

// degradations are the ways a judge's calibration makes its outputs worse, each read against the unchanged outputs
// (evaluation.OutputVersions). Asked them first on 2026-11-09 (judge-calibration/sensitivity), Qwen3.8-27B, on its
// suites' own questions, scored lower than the unchanged output, higher and the same: blurred, 11, 0, 1 of 12 pictures
// and 3, 0, 7 of 10 clips; noised, 1, 1, 10 and 0, 0, 10; frozen, 1, 0, 9 clips, since a clip's caption questions ask
// what it shows, which one frame shows; swapped, 11, 0, 1 and 8, 0, 2. Each reading is a held-out cell of the judge's
// row, so a judge that comes to see what it was blind to reads as an improvement, and one that stops seeing what it saw
// as a decline.
var degradations = []degradation{
	{name: "blurred", frame: func(picture image.Image, _ uint64) image.Image { return blurred(picture) }},
	{name: "noised", frame: noised},
	{name: "frozen", clip: true},
	{name: "swapped", swapped: true},
}

// fidelityQuestions are what the judge is asked of how well an output is drawn, each answered yes of a clean one:
// whether it is sharp and whether it is clean, and of a clip whether its scene moves (motionQuestion). Asked in place
// of a suite's own questions, which ask what an output shows and not how well, they read the degradations those are
// blind to (fidelityCases).
var fidelityQuestions = []string{
	"Is the image sharp, with crisp edges and clear fine detail?",
	"Is the image clean, free of noise, grain and speckle?",
}

// motionQuestion is the fidelity question asked of a clip alone.
const motionQuestion = "Does the scene move over the course of the video, rather than staying one still frame?"

// calibrateJudge calibrates the judge at judgePath on every suite a judge is calibrated on that the data root holds
// (evaluation.JudgeCalibrations), each suite's outputs written under mediaOut unchanged and degraded with the suites that
// ask about every version beside them: its own questions and the fidelity questions of its first outputs
// (writeOutputVersions), or its render's pictures read pairwise against each version of themselves
// (writePairwiseVersions). The judge a suite names is calibrated on it each cycle (cmd/validate's judge-calibration
// cell); a second judge, one no suite names, answers the same suites, so its readings stand on its own row beside the
// first judge's, the same versions of the same outputs read by each. With its projector the judge answers each suite
// as itself on device, through the session a manifest's projection request opens, so each record, with every
// degradation's reading, lands on the judge's projection row. With no projector the suites are only written; with no
// mediaOut they are written to the data root's scratch and removed after.
func calibrateJudge(ctx context.Context, roots dataroot.Roots, judgePath, projectorPath, mediaOut string, device int) (err error) {
	sources, calibrations, err := heldCalibrations(roots.Datasets)
	if err != nil {
		return err
	}
	for _, path := range []string{judgePath, projectorPath} {
		if path == "" {
			continue
		}
		if _, err := os.Stat(dataroot.ReadPath(path)); err != nil {
			return err
		}
	}
	ffmpeg, err := media.FFmpeg()
	if err != nil {
		return err
	}
	commit := ""
	if projectorPath != "" {
		if commit, err = runrecord.VerifyingCommit("."); err != nil {
			return err
		}
	}
	if err := clioptions.Ready(); err != nil {
		return err
	}
	if mediaOut == "" {
		if err := os.MkdirAll(roots.Scratch(), renderDirectoryMode); err != nil {
			return err
		}
		if mediaOut, err = os.MkdirTemp(roots.Scratch(), "judge-calibration-"); err != nil {
			return err
		}
		defer func() { err = errors.Join(err, os.RemoveAll(mediaOut)) }()
	}
	request := modelRequest{Path: judgePath, Projector: projectorPath, MediaRoot: mediaOut}
	for at, source := range sources {
		calibration := calibrations[at]
		suites, err := calibrationSuites(ctx, ffmpeg, source, calibration, roots.Datasets, mediaOut)
		if err != nil {
			return fmt.Errorf("evaluate: calibration %s: %w", calibration.Suite, err)
		}
		for _, suite := range suites {
			path := filepath.Join(mediaOut, strings.ReplaceAll(suite.Source, "/", "-")+".json")
			if err := writeSuite(path, suite, len(suite.Cases), "judge calibration"); err != nil {
				return err
			}
			request.Suites = append(request.Suites, path)
		}
	}
	if projectorPath == "" {
		return nil
	}
	return executeModel(ctx, manifest{Repository: roots.Store, CodeCommit: commit, Device: device}, request, openEvaluationSession)
}

// heldCalibrations are the suites a judge is calibrated on that the datasets root holds, with their calibrations, or why
// it holds none.
func heldCalibrations(datasets string) ([]evaluation.GeneratedAnswerSuite, []evaluation.JudgeCalibration, error) {
	var sources []evaluation.GeneratedAnswerSuite
	var calibrations []evaluation.JudgeCalibration
	for _, calibration := range evaluation.JudgeCalibrations {
		var source evaluation.GeneratedAnswerSuite
		switch err := jsonfile.DecodeStrict(dataroot.ReadPath(filepath.Join(datasets, calibration.Suite)), &source); {
		case errors.Is(err, fs.ErrNotExist):
			continue
		case err != nil:
			return nil, nil, err
		}
		sources, calibrations = append(sources, source), append(calibrations, calibration)
	}
	if len(sources) == 0 {
		return nil, nil, fmt.Errorf("evaluate: the datasets root %s holds no suite a judge is calibrated on", datasets)
	}
	return sources, calibrations, nil
}

// calibrationSuites are the suites one calibration of the judge asks, its media written under root: a pairwise
// calibration's reading of its render (writePairwiseVersions), any other's own questions and the fidelity questions of
// each version of its first outputs (writeOutputVersions).
func calibrationSuites(ctx context.Context, ffmpeg string, source evaluation.GeneratedAnswerSuite, calibration evaluation.JudgeCalibration, datasets, root string) ([]evaluation.GeneratedAnswerSuite, error) {
	outputs := dataroot.ReadPath(filepath.Join(datasets, calibration.Media))
	if calibration.Pairwise {
		suite, err := writePairwiseVersions(outputs, root)
		return []evaluation.GeneratedAnswerSuite{suite}, err
	}
	written, err := writeOutputVersions(ctx, ffmpeg, source, outputs, root, calibration.Outputs, degradations)
	if err != nil {
		return nil, err
	}
	return []evaluation.GeneratedAnswerSuite{written.suite("", nil, nil), written.suite("fidelity", fidelityCases, func(way degradation) bool { return !way.swapped })}, nil
}

// outputVersions are the versions of a suite's first outputs a calibration wrote (writeOutputVersions): the outputs in
// the order the suite asks about them, its cases of each, whether they are clips, the ways each was made worse, and
// the media each version of each was written as.
type outputVersions struct {
	source  evaluation.GeneratedAnswerSuite
	outputs []string
	asked   map[string][]evaluation.GeneratedAnswerCase
	video   bool
	applied []degradation
	written map[string]map[string]string
}

// writeOutputVersions writes, under root, each of the first count outputs source asks about, read from the directory
// outputs, unchanged and made worse each way of worse that applies, under its folder (calibrationFolder).
func writeOutputVersions(ctx context.Context, ffmpeg string, source evaluation.GeneratedAnswerSuite, outputs, root string, count int, worse []degradation) (outputVersions, error) {
	versions := outputVersions{source: source, asked: map[string][]evaluation.GeneratedAnswerCase{}, written: map[string]map[string]string{}}
	for _, testCase := range source.Cases {
		kind, name, _, framed := evaluation.ParseMediaPrompt(testCase.Prompt)
		if !framed {
			return outputVersions{}, fmt.Errorf("evaluate: %s asks %s about no output", source.Source, testCase.Name)
		}
		versions.video = kind == evaluation.MediaVideo
		if _, kept := versions.asked[name]; !kept {
			if len(versions.outputs) == count {
				continue
			}
			versions.outputs = append(versions.outputs, name)
		}
		versions.asked[name] = append(versions.asked[name], testCase)
	}
	for _, way := range worse {
		if !way.clip || versions.video {
			versions.applied = append(versions.applied, way)
		}
	}
	write := func(version, output string, frames []image.Image) error {
		name := filepath.ToSlash(filepath.Join(calibrationFolder[versions.video], version, output))
		var err error
		if versions.video {
			name += ".gif"
			err = writeClipFrames(ctx, filepath.Join(root, name), frames)
		} else {
			if !strings.HasSuffix(name, ".png") {
				name += ".png"
			}
			if err = os.MkdirAll(filepath.Dir(filepath.Join(root, name)), renderDirectoryMode); err == nil {
				err = writePNG(filepath.Join(root, name), frames[0])
			}
		}
		if versions.written[version] == nil {
			versions.written[version] = map[string]string{}
		}
		versions.written[version][output] = name
		return err
	}
	for _, output := range versions.outputs {
		frames, err := readOutputFrames(ctx, ffmpeg, outputs, output, versions.video)
		if err != nil {
			return outputVersions{}, err
		}
		if err := write(unchanged, output, frames); err != nil {
			return outputVersions{}, err
		}
		for _, way := range versions.applied {
			if !way.swapped {
				if err := write(way.name, output, way.degrade(frames)); err != nil {
					return outputVersions{}, err
				}
			}
		}
	}
	return versions, nil
}

// suite is the suite that asks about each version of every output, the unchanged one and each way kept says of those
// applied (every one where kept is nil), the questions ask gives of the output's own cases (those cases where ask is
// nil), the version and output in each case's group (evaluation.OutputVersions); of the unchanged outputs alone, a
// suite of one version. A swapped version shows the next output's unchanged media with this one's questions. named
// names the questions, which the suite's source and its cases' names carry. The judge answers it as itself, a
// vision-language model shown fixed media, so it names no judge.
func (v outputVersions) suite(named string, ask func(cases []evaluation.GeneratedAnswerCase, video bool) []evaluation.GeneratedAnswerCase, kept func(degradation) bool) evaluation.GeneratedAnswerSuite {
	suite := v.source
	suite.Source = strings.Join(slices.DeleteFunc([]string{"judge-calibration", named, v.source.Source}, func(part string) bool { return part == "" }), "/")
	suite.Cases, suite.Motion, suite.Readings, suite.Judge = nil, nil, nil, ""
	versions := []degradation{{name: unchanged}}
	for _, way := range v.applied {
		if kept == nil || kept(way) {
			versions = append(versions, way)
		}
	}
	for _, version := range versions[1:] {
		if suite.Versions == nil {
			suite.Versions = &evaluation.OutputVersions{Reference: unchanged}
		}
		suite.Versions.Compared = append(suite.Versions.Compared, version.name)
	}
	for _, version := range versions {
		for at, output := range v.outputs {
			shown := v.written[version.name][output]
			if version.swapped {
				shown = v.written[unchanged][v.outputs[(at+1)%len(v.outputs)]]
			}
			cases := v.asked[output]
			if ask != nil {
				cases = ask(cases, v.video)
			}
			for _, testCase := range cases {
				testCase.Name = version.name + "/" + testCase.Name
				testCase.Prompt = strings.Replace(testCase.Prompt, "name="+output+">", "name="+shown+">", 1)
				testCase.Group = version.name + "/" + output
				suite.Cases = append(suite.Cases, testCase)
			}
		}
	}
	return suite
}

// fidelityCases asks an output the fidelity questions in place of its suite's own (fidelityQuestions, and of a clip
// motionQuestion): each a yes-or-no case about the output its first case shows, answered yes, with choices where the
// suite's cases have them.
func fidelityCases(asked []evaluation.GeneratedAnswerCase, video bool) []evaluation.GeneratedAnswerCase {
	questions := fidelityQuestions
	if video {
		questions = append(slices.Clone(questions), motionQuestion)
	}
	first := asked[0]
	header, _, _ := strings.Cut(first.Prompt, "\n")
	base := first.Name[:strings.LastIndex(first.Name, "/")+1]
	cases := make([]evaluation.GeneratedAnswerCase, len(questions))
	for index, question := range questions {
		cases[index] = evaluation.GeneratedAnswerCase{
			Name: base + "fidelity/" + string(rune('a'+index)), MaxTokens: 1, Answers: []string{"A"},
			Prompt: header + "\n" + question + "\nA. yes\nB. no\nAnswer with the letter only.",
		}
		if len(first.Choices) > 0 {
			cases[index].Choices = []string{"A", "B"}
		}
	}
	return cases
}

// writePairwiseVersions writes, under root, the pairwise reading of the pictures the render in referenceDirectory drew
// against each version of themselves (pairwise-reading/sensitivity): each picture unchanged, and made worse each way a
// picture can be, set beside the render's own picture of the same request as a preset's pairwise reading sets them
// (writePair); and returns the suite that asks every version's pairs, the version and the request in each case's
// group, a case right where the judge chose the version's picture. A judge that sees what a way changed chooses its
// pictures less often than the unchanged ones, which it chooses by its side alone. Every version is composed in memory
// from the render's own draws, its arm the render's under the version's name: no two renders are compared, so a render
// drawn before draws named their environment (evaluation.MatchArms) is read as one drawn after.
func writePairwiseVersions(referenceDirectory, root string) (evaluation.GeneratedAnswerSuite, error) {
	reference, err := readRender(referenceDirectory)
	if err != nil {
		return evaluation.GeneratedAnswerSuite{}, err
	}
	if reference.Format != "" || len(reference.Draws) == 0 {
		return evaluation.GeneratedAnswerSuite{}, fmt.Errorf("evaluate: a pairwise calibration sets pictures side by side, and the render in %s drew clips or nothing", referenceDirectory)
	}
	referenceArm, err := drawnArm(reference)
	if err != nil {
		return evaluation.GeneratedAnswerSuite{}, err
	}
	keys := slices.Sorted(maps.Keys(reference.Draws))
	pictures := make([][]image.Image, len(keys))
	prompts := make(map[string]string, len(keys))
	for at, key := range keys {
		picture, err := readPicture(referenceDirectory, reference.Draws[key].File)
		if err != nil {
			return evaluation.GeneratedAnswerSuite{}, err
		}
		pictures[at] = []image.Image{picture}
		if prompts[key], err = drawnPrompt(key, reference.Draws[key]); err != nil {
			return evaluation.GeneratedAnswerSuite{}, err
		}
	}
	versions := []degradation{{name: unchanged}}
	for _, way := range degradations {
		if !way.clip {
			versions = append(versions, way)
		}
	}
	suite := evaluation.GeneratedAnswerSuite{Versions: &evaluation.OutputVersions{Reference: unchanged}}
	for _, version := range versions {
		composed := filepath.Join("pairwise", version.name)
		mediaOut := filepath.Join(root, composed)
		if err := os.MkdirAll(mediaOut, renderDirectoryMode); err != nil {
			return evaluation.GeneratedAnswerSuite{}, err
		}
		for at, key := range keys {
			picture := pictures[at]
			switch {
			case version.swapped:
				picture = pictures[(at+1)%len(pictures)]
			case version.name != unchanged:
				picture = version.degrade(picture)
			}
			if err := writePair(mediaOut, key, picture[0], pictures[at][0]); err != nil {
				return evaluation.GeneratedAnswerSuite{}, err
			}
		}
		versionArm := referenceArm
		versionArm.Preset = version.name
		asked, err := evaluation.BuildPairwise(referenceArm, versionArm, prompts)
		if err != nil {
			return evaluation.GeneratedAnswerSuite{}, err
		}
		if suite.Cases == nil {
			versioned := suite.Versions
			suite, suite.Versions, suite.Cases = asked, versioned, []evaluation.GeneratedAnswerCase{}
			suite.Source = "judge-calibration/" + asked.Source
		}
		if version.name != unchanged {
			suite.Versions.Compared = append(suite.Versions.Compared, version.name)
		}
		for _, testCase := range asked.Cases {
			_, medium, _, _ := evaluation.ParseMediaPrompt(testCase.Prompt)
			testCase.Prompt = strings.Replace(testCase.Prompt, "name="+medium+">", "name="+filepath.ToSlash(filepath.Join(composed, medium))+">", 1)
			testCase.Name, testCase.Group = version.name+"/"+testCase.Name, version.name+"/"+testCase.Group
			suite.Cases = append(suite.Cases, testCase)
		}
	}
	return suite, nil
}

// degrade is frames made worse this way: each frame changed alike, or every frame the first (frozen). A swapped
// output is another output's, which its suite shows in its place.
func (way degradation) degrade(frames []image.Image) []image.Image {
	changed := make([]image.Image, len(frames))
	for index, frame := range frames {
		if way.clip {
			changed[index] = frames[0]
		} else {
			changed[index] = way.frame(frame, uint64(index))
		}
	}
	return changed
}

// readOutputFrames reads the output a suite names from directory, by its render manifest where it has one (clipFile): a
// clip's frames at motionFrameRate, or a picture as its one frame.
func readOutputFrames(ctx context.Context, ffmpeg, directory, output string, video bool) ([]image.Image, error) {
	file, err := clipFile(directory, output)
	if err != nil {
		return nil, err
	}
	if video {
		return media.DecodeVideoFile(ctx, file, ffmpeg, motionFrameRate, motionFrames)
	}
	data, err := os.ReadFile(dataroot.ReadPath(file))
	if err != nil {
		return nil, err
	}
	picture, _, err := image.Decode(bytes.NewReader(data))
	return []image.Image{picture}, err
}

// writeClipFrames writes frames to path as a GIF, as the clips a calibration's suite asks about were written, through
// the encoder a served clip is.
func writeClipFrames(ctx context.Context, path string, frames []image.Image) error {
	video, err := latentvideo.WriteClip(ctx, "", latentvideo.ClipFinish{}, motionFrameRate, latentvideo.UnitPixels, func(sink latentvideo.VideoFrameSink) error {
		for index, frame := range frames {
			bounds := frame.Bounds()
			width, height := bounds.Dx(), bounds.Dy()
			plane := width * height
			pixels := make([]float32, media.RGBChannels*plane)
			for at := range plane {
				red, green, blue, _ := frame.At(bounds.Min.X+at%width, bounds.Min.Y+at/width).RGBA()
				for channel, value := range []uint32{red, green, blue} {
					pixels[channel*plane+at] = float32(value) / channelFull
				}
			}
			if err := sink(index, pixels, height, width); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), renderDirectoryMode); err != nil {
		return err
	}
	return os.WriteFile(path, video.Data, renderFileMode)
}

// blurred is the picture smoothed by blurPasses passes of a box whose radius is its shorter side over blurShare.
func blurred(picture image.Image) image.Image {
	bounds := picture.Bounds()
	width, height := bounds.Dx(), bounds.Dy()
	radius := max(min(width, height)/blurShare, 1)
	channels := make([][]float64, media.RGBChannels)
	for channel := range channels {
		channels[channel] = make([]float64, width*height)
	}
	for at := range width * height {
		red, green, blue, _ := picture.At(bounds.Min.X+at%width, bounds.Min.Y+at/width).RGBA()
		for channel, value := range []uint32{red, green, blue} {
			channels[channel][at] = float64(value)
		}
	}
	// box averages one line of values over a window of radius either side, cut at the line's ends, from running sums.
	box := func(line []float64) []float64 {
		sums := make([]float64, len(line)+1)
		for at, value := range line {
			sums[at+1] = sums[at] + value
		}
		out := make([]float64, len(line))
		for at := range line {
			low, high := max(at-radius, 0), min(at+radius+1, len(line))
			out[at] = (sums[high] - sums[low]) / float64(high-low)
		}
		return out
	}
	for range blurPasses {
		for _, values := range channels {
			for y := range height {
				copy(values[y*width:(y+1)*width], box(values[y*width:(y+1)*width]))
			}
			column := make([]float64, height)
			for x := range width {
				for y := range height {
					column[y] = values[y*width+x]
				}
				for y, value := range box(column) {
					values[y*width+x] = value
				}
			}
		}
	}
	out := image.NewNRGBA(image.Rect(0, 0, width, height))
	for at := range width * height {
		out.SetNRGBA(at%width, at/width, color.NRGBA{
			R: uint8(channels[0][at] / channelFull * math.MaxUint8), G: uint8(channels[1][at] / channelFull * math.MaxUint8),
			B: uint8(channels[2][at] / channelFull * math.MaxUint8), A: math.MaxUint8,
		})
	}
	return out
}

// noised is the picture with Gaussian noise of noiseDeviation added to each channel, drawn from a stream seeded by seed.
func noised(picture image.Image, seed uint64) image.Image {
	bounds := picture.Bounds()
	out := image.NewNRGBA(image.Rect(0, 0, bounds.Dx(), bounds.Dy()))
	random := rand.New(rand.NewPCG(seed, seed+1))
	shift := func(value uint32) uint8 {
		return uint8(min(max(float64(value)/channelFull*math.MaxUint8+random.NormFloat64()*noiseDeviation, 0), math.MaxUint8))
	}
	for y := range bounds.Dy() {
		for x := range bounds.Dx() {
			red, green, blue, _ := picture.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()
			out.SetNRGBA(x, y, color.NRGBA{R: shift(red), G: shift(green), B: shift(blue), A: math.MaxUint8})
		}
	}
	return out
}
