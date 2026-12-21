package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/evaluation"
	"overgo/internal/hfconvert"
	"overgo/internal/inference"
	"overgo/internal/jsonfile"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/overgodb"
	"overgo/internal/projector"
	"overgo/internal/sampling"
)

// How a reader reads a picture's text: Unlimited-OCR's document parsing, greedy, with the n-gram ban of its reference
// decode (references/fixtures/unlimitedocr_golden.json), whose tiles were not split.
const (
	readerQuestion = "document parsing."
	// readerRepeatSpan and readerRepeatWindow are the reference decode's ban: no run of 35 tokens repeats within 128.
	readerRepeatSpan   = 35
	readerRepeatWindow = 128
	// readerTokens bounds one reading: the reference page's 29 rows took 811 tokens.
	readerTokens = 4096
	// boxSides are a row box's edges: left, top, right and bottom.
	boxSides = 4
)

// textReader reads the text a picture holds with an OCR model through its projector: a second instrument beside a
// suite's judge, so the reading and the judging are not one model's.
type textReader struct {
	// projectedModel is the reader and its projector, which Close gives back.
	projectedModel
	identity evaluation.MediaRuntime
}

// textRow is one row a reader read: its kind (title, text and so on), its box on the page in the reader's thousandths,
// and its text.
type textRow struct {
	Kind string        `json:"kind"`
	Box  [boxSides]int `json:"box"`
	Text string        `json:"text"`
}

// textReading is what a reader read off one picture, row by row, with who read it: the reader's model, recipe and
// projection; and the digest of the picture's bytes it read.
type textReading struct {
	Picture string                  `json:"picture"`
	Content string                  `json:"content"`
	Rows    []textRow               `json:"rows"`
	Reader  evaluation.MediaRuntime `json:"reader"`
}

// openTextReader opens the OCR model at modelPath and its projector at projectorPath on the card of device, under the
// model's active projection recipe.
func openTextReader(ctx context.Context, store *overgodb.Store, repository, modelPath, projectorPath string, device int) (*textReader, error) {
	model, _, err := modelcli.ResolveModel(ctx, store, modelPath)
	if err != nil {
		return nil, err
	}
	reserve, bind := modelcli.ModelReserve(ctx)
	vision, err := projector.OpenActiveSession(ctx, store, model, projectorPath, projector.OpenOptions{Claim: discovery.LoadMemo(ctx, store).Claim, CUDA: true, DeviceOrdinal: device, MemoryReserve: reserve, DisableDynamicTiles: true, Directory: hfconvert.OpenProjectorDirectory})
	if err != nil {
		return nil, err
	}
	runner, err := modelcli.OpenRunner(ctx, repository, modelPath, inference.OpenOptions{DeviceOrdinal: device})
	if err != nil {
		return nil, errors.Join(err, vision.Close())
	}
	bind(runner)
	reader := &textReader{projectedModel: projectedModel{runner: runner, vision: vision}}
	read, err := readAnswerer(ctx, store, modelPath)
	if err != nil {
		return nil, errors.Join(err, reader.Close())
	}
	reader.identity = read.media
	return reader, nil
}

// read reads the text of picture, named name in what it records.
func (r *textReader) read(ctx context.Context, name string, picture image.Image) (textReading, error) {
	built, err := r.vision.BuildImagePrompt(ctx, r.runner, picture, "", readerQuestion, false)
	if err != nil {
		return textReading{}, fmt.Errorf("evaluate: project %s for its reading: %w", name, err)
	}
	ids, projected, err := modelapi.CompileProjectedInputs(built, r.runner.Spec().EmbeddingLength)
	if err != nil {
		return textReading{}, err
	}
	config := r.runner.RuntimePolicy().Interactive.Sampling.Config()
	config.Temperature, config.TopK, config.TopP = 0, 1, 1
	config.NoRepeatNgramSize, config.NgramWindow = readerRepeatSpan, readerRepeatWindow
	sampler, err := sampling.New(config)
	if err != nil {
		return textReading{}, err
	}
	generated, _, err := r.runner.Generate(ctx, "", modelapi.GenerateOptions{
		MaxNewTokens: readerTokens, Sampler: sampler, DeviceGreedy: true, PromptTokenIDs: ids, ProjectedInputs: &projected,
	})
	if err != nil {
		return textReading{}, fmt.Errorf("evaluate: read %s: %w", name, err)
	}
	text, err := r.runner.Detokenize(generated[len(ids):], modelapi.RenderText)
	if err != nil {
		return textReading{}, err
	}
	return textReading{Picture: name, Rows: readRows(text), Reader: r.identity}, nil
}

// readRows splits a reading into its rows, each written "kind [x1, y1, x2, y2]text"; a line that holds no box is a row
// of its own text with no kind.
func readRows(text string) []textRow {
	var rows []textRow
	for line := range strings.Lines(strings.TrimSpace(text)) {
		line = strings.TrimRight(line, "\r\n")
		row := textRow{Text: line}
		opened, closed := strings.Index(line, "["), strings.Index(line, "]")
		if opened > 0 && closed > opened {
			fields := strings.Split(line[opened+1:closed], ",")
			box, boxed := [boxSides]int{}, len(fields) == boxSides
			for index, field := range fields {
				value, err := strconv.Atoi(strings.TrimSpace(field))
				boxed = boxed && err == nil
				if boxed {
					box[index] = value
				}
			}
			if boxed {
				row = textRow{Kind: strings.TrimSpace(line[:opened]), Box: box, Text: line[closed+1:]}
			}
		}
		rows = append(rows, row)
	}
	return rows
}

// pictureReader reads a picture's text: the OCR reader on the card.
type pictureReader interface {
	read(ctx context.Context, name string, picture image.Image) (textReading, error)
}

// text is the reading's rows' texts, a line each.
func (r textReading) text() string {
	lines := make([]string, len(r.Rows))
	for index, row := range r.Rows {
		lines[index] = row.Text
	}
	return strings.Join(lines, "\n")
}

// readFile reads the picture at path, named name in what it records, with the digest of the bytes it decoded.
func readFile(ctx context.Context, reader pictureReader, path, name string) (textReading, error) {
	raw, err := os.ReadFile(dataroot.ReadPath(path))
	if err != nil {
		return textReading{}, err
	}
	content, err := artifact.IdentifyBytes(artifact.KindFile, raw)
	if err != nil {
		return textReading{}, err
	}
	picture, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return textReading{}, fmt.Errorf("evaluate: decode %s: %w", name, err)
	}
	reading, err := reader.read(ctx, name, picture)
	reading.Content = content.DigestHex()
	return reading, err
}

// withReader opens the reader at modelPath and projectorPath over the store at repository on the card of device, runs
// use with it and closes it.
func withReader(ctx context.Context, repository, modelPath, projectorPath string, device int, use func(*textReader) error) error {
	if strings.TrimSpace(repository) == "" {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		repository = roots.Store
	}
	store, err := overgodb.OpenReadOnly(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	reader, err := openTextReader(ctx, store, repository, modelPath, projectorPath, device)
	if err != nil {
		return err
	}
	return errors.Join(use(reader), reader.Close())
}

// writeReadings reads each picture of directory, in name order, and prints each reading as a line of JSON.
func writeReadings(ctx context.Context, repository, directory, modelPath, projectorPath string, device int) error {
	entries, err := os.ReadDir(dataroot.ReadPath(directory))
	if err != nil {
		return err
	}
	return withReader(ctx, repository, modelPath, projectorPath, device, func(reader *textReader) error {
		read := 0
		for _, entry := range entries {
			if !slices.Contains(pictureExtensions, strings.ToLower(filepath.Ext(entry.Name()))) {
				continue
			}
			reading, err := readFile(ctx, reader, filepath.Join(directory, entry.Name()), entry.Name())
			if err != nil {
				return err
			}
			line, err := json.Marshal(reading)
			if err != nil {
				return err
			}
			fmt.Println(string(line))
			read++
		}
		fmt.Fprintf(os.Stderr, "evaluate: read %d pictures of %s\n", read, directory)
		return nil
	})
}

// readSuite reads each picture a suite of drawn text asks about, from pictures, and keeps the readings in the suite by
// the picture's name.
func readSuite(ctx context.Context, reader pictureReader, suite *evaluation.GeneratedAnswerSuite, pictures string) error {
	readings := evaluation.PictureReadings{Read: map[string]evaluation.PictureReading{}}
	for _, testCase := range suite.Cases {
		name, _, asked := testCase.Asked()
		if _, read := readings.Read[name]; !asked || read {
			continue
		}
		reading, err := readFile(ctx, reader, filepath.Join(pictures, name), name)
		if err != nil {
			return err
		}
		readings.Read[name], readings.Reader = evaluation.PictureReading{Content: reading.Content, Text: reading.text()}, reading.Reader
	}
	if len(readings.Read) == 0 {
		return errors.New("evaluate: the suite asks about no picture")
	}
	suite.Readings = &readings
	return nil
}

// writeSuiteReadings reads the pictures of the suite at suitePath with the reader and writes the suite with its
// readings to out, printing the share of the asked characters read back.
func writeSuiteReadings(ctx context.Context, repository, suitePath, pictures, modelPath, projectorPath string, device int, out string) error {
	var suite evaluation.GeneratedAnswerSuite
	if err := jsonfile.DecodeStrict(dataroot.ReadPath(suitePath), &suite); err != nil {
		return err
	}
	if err := withReader(ctx, repository, modelPath, projectorPath, device, func(reader *textReader) error {
		return readSuite(ctx, reader, &suite, pictures)
	}); err != nil {
		return err
	}
	for _, metric := range suite.Readings.Metrics(suite.Cases) {
		fmt.Printf("readings: %s %.4f\n", metric.Name, metric.Value)
	}
	return writeSuite(out, suite, len(suite.Cases), "drawn-text readings")
}
