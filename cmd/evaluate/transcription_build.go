package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/recipecontract"
	"overgo/internal/server"
)

const (
	// libriSpeechTranscriptionSchema and libriSpeechTranscriptionSource name the suite of LibriSpeech test-clean's
	// recordings, and libriSpeechTranscriptionGroup the one group its cases are scored in.
	libriSpeechTranscriptionSchema = "overgo/librispeech-test-clean-transcription/v1"
	libriSpeechTranscriptionSource = "librispeech-test-clean/transcription"
	libriSpeechTranscriptionGroup  = "librispeech-test-clean"
	// recordingsSchema names the dataset a transcription corpus selects its cases from.
	recordingsSchema = "overgo/parquet-recordings/v1"
	// The columns of a LibriSpeech parquet file a transcription corpus reads: a recording's name, its transcript and
	// its encoded audio.
	libriSpeechNameColumn  = "id"
	libriSpeechTextColumn  = "text"
	libriSpeechAudioColumn = "audio.bytes"
	// corpusTimedRuns is how often a built corpus is transcribed: once, which its quality is scored from. It is a
	// held-out reading of what a recognizer writes, not a timing of it, so nothing is run to warm or to repeat.
	corpusTimedRuns = 1
)

// recordings is the dataset a transcription corpus selects its cases from: the recordings one column of one
// container file holds, whichever of them a suite picks.
type recordings struct {
	Container artifact.ID `json:"container"`
	Column    string      `json:"column"`
}

// utterance is one recording of a container file: its row, its name, its transcript as the corpus writes it, and its
// encoded audio.
type utterance struct {
	Row     uint64
	Name    string
	Text    string
	Payload []byte
}

// transcriptionCorpus binds the utterances of the registered container file at path as a transcription suite and the
// inputs its resource manifest names, before any model is loaded: the dataset the file's recordings are, each
// recording's inspected source and length under policy, its transcript as the reference, and the split the selection
// is. A recording the policy does not admit refuses the corpus, naming it, so no case is dropped unseen.
func transcriptionCorpus(
	ctx context.Context, store artifact.Repository, container artifact.ID, path string, utterances []utterance, policy dataset.AudioInspectionPolicy,
) (evaluation.TranscriptionSuite, []transcriptionResourceManifestInput, error) {
	if len(utterances) == 0 {
		return evaluation.TranscriptionSuite{}, nil, errors.New("evaluate: a transcription corpus holds at least one recording")
	}
	source, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindDataset, MediaType: artifact.JSONMediaType, Schema: recordingsSchema}, recordings{Container: container, Column: libriSpeechAudioColumn})
	if err != nil {
		return evaluation.TranscriptionSuite{}, nil, err
	}
	batch, err := artifact.NewDocumentBatch(
		"evaluation/transcription-recordings/"+source.Descriptor.ID.DigestHex(), []artifact.Content{source},
		artifact.DependencyLineage(source.Descriptor.ID, container), nil,
	)
	if err != nil {
		return evaluation.TranscriptionSuite{}, nil, err
	}
	if _, err := artifact.Publish(ctx, store, batch); err != nil {
		return evaluation.TranscriptionSuite{}, nil, err
	}
	suite := evaluation.TranscriptionSuite{
		Kind: evaluation.TranscriptionKind, Schema: libriSpeechTranscriptionSchema, Source: libriSpeechTranscriptionSource,
		Dataset: source.Descriptor.ID, Normalization: evaluation.LibriSpeechNormalization(),
	}
	inputs := make([]transcriptionResourceManifestInput, 0, len(utterances))
	selected := make(map[string]evaluation.TranscriptionResourceInput, len(utterances))
	for _, recording := range utterances {
		origin := dataset.AudioPayloadOrigin{Container: container, Column: libriSpeechAudioColumn, Row: new(recording.Row)}
		inspection, err := dataset.InspectAudio(ctx, store, recording.Payload, origin, policy)
		if err != nil {
			return evaluation.TranscriptionSuite{}, nil, fmt.Errorf("evaluate: recording %s: %w", recording.Name, err)
		}
		if inspection.Decision.Outcome != recipecontract.AudioAdmissionAccepted {
			return evaluation.TranscriptionSuite{}, nil, fmt.Errorf("evaluate: recording %s is not admitted under the policy: %v %s",
				recording.Name, inspection.Decision.Violations, inspection.DecodeError)
		}
		if _, duplicate := selected[recording.Name]; duplicate {
			return evaluation.TranscriptionSuite{}, nil, fmt.Errorf("evaluate: recording %s is picked twice", recording.Name)
		}
		suite.Cases = append(suite.Cases, evaluation.TranscriptionCase{
			Name: recording.Name, Group: libriSpeechTranscriptionGroup, Source: inspection.Signal.Source, Reference: recording.Text,
			SampleCount: inspection.Signal.SampleCount, SampleRate: inspection.Signal.Format.SampleRate,
		})
		inputs = append(inputs, transcriptionResourceManifestInput{Name: recording.Name, Path: path, Origin: origin, Policy: policy})
		selected[recording.Name] = evaluation.TranscriptionResourceInput{
			Name: recording.Name, Policy: policy,
			Reference: dataset.AudioPayloadReference{Path: path, Audio: inspection.Signal.Source.Audio, Origin: origin},
		}
	}
	membership, err := selectedMembership(suite.Dataset, suite.Cases, selected)
	if err != nil {
		return evaluation.TranscriptionSuite{}, nil, err
	}
	suite.Split = membership.ID
	if _, err := evaluation.CompileTranscription(suite); err != nil {
		return evaluation.TranscriptionSuite{}, nil, err
	}
	return suite, inputs, nil
}

// pickedUtterances are the recordings of the LibriSpeech parquet file at path that cases and seed pick
// (evaluation.PickLibriSpeech), in the order picked, decoding no more than memory bytes at once.
func pickedUtterances(ctx context.Context, path string, cases int, seed, memory uint64) (utterances []utterance, returnErr error) {
	picks, err := evaluation.PickLibriSpeech(ctx, path, cases, seed)
	if err != nil {
		return nil, err
	}
	rows, err := dataset.OpenParquetRows(ctx, path, []string{libriSpeechNameColumn, libriSpeechTextColumn, libriSpeechAudioColumn}, memory)
	if err != nil {
		return nil, err
	}
	defer func() { returnErr = errors.Join(returnErr, rows.Close()) }()
	for _, pick := range picks {
		values, err := rows.Read(ctx, pick.Row)
		if err != nil {
			return nil, err
		}
		name, text, audio := values[libriSpeechNameColumn], values[libriSpeechTextColumn], values[libriSpeechAudioColumn]
		// A pick counts the rows that hold a transcript; a file with a row that holds none would put its recording elsewhere.
		if name == nil || text == nil || audio == nil || *text != pick.Text {
			return nil, fmt.Errorf("evaluate: row %d of %s is not the recording of the text picked there", pick.Row, path)
		}
		utterances = append(utterances, utterance{Row: pick.Row, Name: *name, Text: *text, Payload: []byte(*audio)})
	}
	return utterances, nil
}

// writeTranscriptionCorpus builds the transcription corpus of a LibriSpeech parquet file and writes its resource
// manifest to out with the suite beside it: the recordings of the texts a round-trip suite of the same cases and
// seed reads aloud, counted as that suite is, admitted under the policy the store's recognizers are served under.
// The manifest names no model: one run binds the recognizer it is given, so every recognizer reads one corpus.
func writeTranscriptionCorpus(ctx context.Context, repository, parquet, out string, cases int, seed uint64) (returnErr error) {
	policy, err := server.LoadTranscriptionPolicy(dataroot.Roots{Store: repository}.File(dataroot.TranscriptionPolicy))
	if err != nil {
		return err
	}
	path, err := filepath.Abs(parquet)
	if err != nil {
		return err
	}
	utterances, err := pickedUtterances(ctx, path, cases, seed, policy.MemoryBytes)
	if err != nil {
		return err
	}
	container, err := artifact.IdentifyFile(artifact.KindFile, path)
	if err != nil {
		return err
	}
	info, err := os.Stat(path)
	if err != nil {
		return err
	}
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer func() { returnErr = errors.Join(returnErr, store.Close()) }()
	location, err := artifact.CanonicalLocalLocation(container, artifact.LocationFile, path)
	if err != nil {
		return err
	}
	registration := artifact.Batch{
		Key:       "evaluation/transcription-container/" + container.DigestHex(),
		Artifacts: []artifact.Descriptor{{ID: container, Size: uint64(info.Size())}},
		Locations: []artifact.LocationEvent{{Location: location, Action: artifact.LocationAdd}},
	}
	if prior, found, err := store.Artifact(ctx, container); err != nil {
		return err
	} else if found {
		registration.Artifacts[0] = prior
	}
	if _, err := artifact.Publish(ctx, store, registration); err != nil {
		return err
	}
	suite, inputs, err := transcriptionCorpus(ctx, store, container, path, utterances, policy.Inspection)
	if err != nil {
		return err
	}
	suiteOut := strings.TrimSuffix(out, filepath.Ext(out)) + ".suite.json"
	manifest, err := json.Marshal(transcriptionResourceManifest{
		Suite: filepath.Base(suiteOut), MemoryBytes: policy.MemoryBytes,
		Options: evaluation.TranscriptionResourceOptions{TimedRuns: corpusTimedRuns}, Inputs: inputs,
	})
	if err != nil {
		return err
	}
	if err := writeSuite(suiteOut, suite, len(suite.Cases), "transcription"); err != nil {
		return err
	}
	if err := os.WriteFile(out, manifest, suiteFileMode); err != nil {
		return err
	}
	fmt.Printf("transcription manifest %s: dataset %s split %s, %d recordings of %s\n", out, suite.Dataset, suite.Split, len(inputs), path)
	return nil
}
