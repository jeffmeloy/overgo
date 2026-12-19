package main

import (
	"context"
	"os"
	"path/filepath"

	"overgo/internal/evaluation"
)

// recordingRowBytes bounds what a LibriSpeech file's rows are decoded within: a row group of test-clean's.
const recordingRowBytes = 1 << 30

// writeMediaMatching builds the matching suites of spec's clips and of the recordings of the LibriSpeech parquet file, and
// writes them to directory with the media they ask about: the clips' middle frames and the recordings as the file
// encodes them.
func writeMediaMatching(ctx context.Context, spec evaluation.CaptionMatchingSpec, parquet, directory string) error {
	spoken, err := pickedUtterances(ctx, parquet, evaluation.MatchingMedia(spec.Cases), spec.Seed, recordingRowBytes)
	if err != nil {
		return err
	}
	recordings := make([]evaluation.SpokenRecording, len(spoken))
	for index, one := range spoken {
		recordings[index] = evaluation.SpokenRecording{Name: one.Name, Text: one.Text}
	}
	suites, err := evaluation.BuildMediaMatching(spec, recordings)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(directory, frameDirectoryMode); err != nil {
		return err
	}
	payloads := map[string][]byte{}
	for _, one := range spoken {
		payloads[one.Name] = one.Payload
	}
	for _, written := range []struct {
		name  string
		suite evaluation.GeneratedAnswerSuite
	}{{"image", suites.Image}, {"images", suites.Images}, {"mixed", suites.Mixed}} {
		for _, testCase := range written.suite.Cases {
			media, _ := evaluation.ParseMediaPrompts(testCase.Prompt)
			for _, medium := range media {
				stem := medium.Name[:len(medium.Name)-len(filepath.Ext(medium.Name))]
				encoded := payloads[stem]
				if medium.Kind == evaluation.MediaImage {
					if encoded, err = cutFrame(ctx, filepath.Join(spec.Clips, stem+clipFileExtension), ""); err != nil {
						return err
					}
				}
				if err := os.WriteFile(filepath.Join(directory, medium.Name), encoded, frameFileMode); err != nil {
					return err
				}
			}
		}
		if err := writeSuite(filepath.Join(directory, written.name+"-suite.json"), written.suite, len(written.suite.Cases), written.name+" matching"); err != nil {
			return err
		}
	}
	return nil
}
