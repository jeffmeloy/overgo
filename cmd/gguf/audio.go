package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"

	"overgo/internal/artifact"
	"overgo/internal/audiodsp"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/recipecontract"
	"overgo/internal/strictjson"
)

// audioCommand is gguf audio: it measures local audio and publishes its
// admission record.
//
// WAV admits PCM8/16/24/32, float32/64, G.711 and matching-width extensible
// subtypes. Native FLAC admits 4..24-bit samples, checking frame CRCs and the
// stream's PCM checksum when present. Other containers fail explicitly.
// Admission retains channels and sample rate. An explicit -frontend declaration
// may then process admitted mono samples, including declared FIR resampling.
// -frame-limit selects frames before global transforms. -trace-frames hashes
// a bounded leading sequence of borrowed intermediate frames as JSON lines;
// only its digest and count are retained, not the intermediate arrays.
// Model execution does not run.
//
// Parquet uses the existing local byte-array reader: an explicit, unique leaf
// and non-null value count, not whole-dataset validation. The policy bounds
// individual encoded and decoded payloads, not Parquet container-reader memory.
// Corpus files must remain immutable throughout inspection. JSON result lines
// are followed by the measured honesty summary; any quarantine returns nonzero.
// The policy and expectation JSON under internal/dataset/testdata are pinned
// validation fixtures, not recommended deployment thresholds.
func audioCommand(flags *flag.FlagSet, args []string) error {
	return inspectAudio(context.Background(), flags, args, os.Stdout)
}

// inspectAudio parses the audio flags on flags and writes the inspection's
// JSON lines and summary to output.
func inspectAudio(ctx context.Context, flags *flag.FlagSet, args []string, output io.Writer) error {
	flags.SetOutput(io.Discard)
	input := flags.String("input", "", "read-only WAV, FLAC, or Parquet file")
	inputArtifact := flags.String("input-artifact", "", "registered file artifact, instead of -input")
	policyPath := flags.String("policy", "", "explicit AudioInspectionPolicy JSON")
	column := flags.String("column", "", "Parquet byte-array leaf; empty inspects the complete audio file")
	limit := flags.Int("limit", 0, "required number of non-null Parquet values to inspect")
	expectPath := flags.String("expect", "", "optional pinned container and decoded-output expectations")
	frontendPath := flags.String("frontend", "", "optional declared CPU FrontendConfig JSON; accepted mono input only")
	frontendMemory := flags.Uint64("frontend-memory", 0, "required numeric backing-array byte budget with -frontend")
	chunkSamples := flags.Int("chunk-samples", 0, "required offline chunk size with -frontend; boundaries must not alter results")
	reconstruct := flags.Bool("reconstruct", false, "with -frontend: also measure standard STFT/inverse reconstruction")
	frameLimit := flags.Int("frame-limit", 0, "with -frontend: select leading frames before global transforms; zero selects all")
	traceFrames := flags.Int("trace-frames", 0, "with -frontend: hash this many leading intermediate frame traces as JSON lines")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 || (*input == "") == (*inputArtifact == "") || *policyPath == "" ||
		(*column == "" && *limit != 0) || (*column != "" && *limit <= 0) {
		return fmt.Errorf("usage: %s (-input <file> | -input-artifact <id>) -policy <json> [-column <leaf> -limit <values>] [-expect <json>]", flags.Name())
	}
	var frontend *audiodsp.Frontend
	var frontendID artifact.ID
	var frontendContent artifact.Content
	var workspace audiodsp.Workspace
	if *frameLimit < 0 || *traceFrames < 0 ||
		*frontendPath == "" && (*frontendMemory != 0 || *chunkSamples != 0 || *reconstruct || *frameLimit != 0 || *traceFrames != 0) ||
		*frontendPath != "" && (*frontendMemory == 0 || *chunkSamples <= 0) {
		return errors.New("gguf audio: frontend requires explicit memory and chunk size; frontend flags require -frontend")
	}
	if *frontendPath != "" {
		var config audiodsp.FrontendConfig
		configFile, err := os.Open(*frontendPath)
		if err != nil {
			return err
		}
		err = strictjson.DecodeBounded(configFile, artifact.MaxContentBytes, &config)
		// The file was only read.
		_ = configFile.Close()
		if err != nil {
			return err
		}
		frontend, err = audiodsp.NewFrontend(config, *frontendMemory)
		if err != nil {
			return err
		}
		frontendContent, err = artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindProfile, MediaType: artifact.JSONMediaType, Schema: "overgo/audio-frontend-config/v1"}, config)
		if err != nil {
			return err
		}
		frontendID = frontendContent.Descriptor.ID
	}
	policyFile, err := os.Open(*policyPath)
	if err != nil {
		return err
	}
	var policy dataset.AudioInspectionPolicy
	err = strictjson.DecodeBounded(policyFile, artifact.MaxContentBytes, &policy)
	// The file was only read.
	_ = policyFile.Close()
	if err != nil {
		return err
	}
	if err := policy.Validate(); err != nil {
		return err
	}
	var expected *inspectionExpectations
	if *expectPath != "" {
		expectFile, err := os.Open(*expectPath)
		if err != nil {
			return err
		}
		expected = new(inspectionExpectations)
		err = strictjson.DecodeBounded(expectFile, artifact.MaxContentBytes, expected)
		// The file was only read.
		_ = expectFile.Close()
		if err != nil {
			return err
		}
		count := *limit
		if *column == "" {
			count = 1
		}
		if len(expected.Observations) != count {
			return errors.New("gguf audio: expectation count differs from requested inputs")
		}
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer store.Close()
	inputPath := *input
	var requested artifact.ID
	if *inputArtifact != "" {
		requested, err = artifact.ParseID(*inputArtifact)
		if err != nil {
			return err
		}
		if requested.Kind() != artifact.KindFile {
			return errors.New("gguf audio: input artifact must be a file")
		}
		inputPath, err = artifact.AvailablePath(ctx, store, requested, artifact.LocationFile)
		if err != nil {
			return err
		}
	}
	file, err := os.Open(inputPath)
	if err != nil {
		return err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return errors.New("gguf audio: input must be a regular file")
	}
	if *column == "" && uint64(info.Size()) > policy.MaximumEncodedBytes {
		return errors.New("gguf audio: input exceeds encoded payload budget")
	}
	id, size, err := artifact.Identify(artifact.KindFile, file)
	if err != nil {
		return err
	}
	if expected != nil && expected.ContainerSHA256 != id.DigestHex() {
		return errors.New("gguf audio: container differs from pinned expectation")
	}
	if requested.Valid() && requested != id {
		return errors.New("gguf audio: input bytes differ from registered artifact")
	}
	location, err := artifact.CanonicalManagedFor(store, id, artifact.LocationFile, inputPath)
	if err != nil {
		return err
	}
	descriptor, found, err := store.Artifact(ctx, id)
	if err != nil {
		return err
	}
	if found && descriptor.Size != size {
		return errors.New("gguf audio: source descriptor size differs")
	}
	locationID, err := artifact.JSONID(artifact.KindEvidence, location)
	if err != nil {
		return err
	}
	batch := artifact.Batch{Key: "audio/inspection-source/" + locationID.DigestHex(),
		Locations: []artifact.LocationEvent{{Location: location, Action: artifact.LocationAdd}}}
	if !found {
		descriptor = artifact.Descriptor{ID: id, Size: size}
	}
	batch.Artifacts = []artifact.Descriptor{descriptor}
	if _, err := artifact.Publish(ctx, store, batch); err != nil {
		return err
	}
	encoder := json.NewEncoder(output)
	var inspected, accepted, featured uint64
	observe := func(index uint64, data []byte) error {
		result, err := dataset.InspectAudio(ctx, store, data, dataset.AudioPayloadOrigin{
			Container: id, Column: *column, ValueIndex: index,
		}, policy)
		if err != nil {
			return err
		}
		if expected != nil {
			want := expected.Observations[index]
			if result.Signal.Source.Audio.DigestHex() != want.EncodedSHA256 || result.DecodedSHA256 != want.DecodedSHA256 ||
				result.Signal.FrameCount != want.Frames || result.Signal.Format != want.Format || result.Decision.Outcome != want.Outcome {
				return fmt.Errorf("gguf audio: decoded output differs from expectation at value %d", index)
			}
		}
		inspected++
		if result.Decision.Outcome == recipecontract.AudioAdmissionAccepted {
			accepted++
			if frontend != nil {
				if err := inspectFeatures(ctx, store, encoder, frontend, frontendContent, result, *chunkSamples, *reconstruct, *frameLimit, *traceFrames, &workspace); err != nil {
					return err
				}
				featured++
			}
		}
		return encoder.Encode(result)
	}
	if *column != "" {
		err = dataset.ReadParquetTextRows(ctx, location.Value, *column, *limit, func(index uint64, value string) error {
			return observe(index, []byte(value))
		})
	} else {
		if _, err := file.Seek(0, io.SeekStart); err != nil {
			return err
		}
		// Include one excess byte to reject growth without an unbounded read.
		data, readErr := io.ReadAll(io.LimitReader(file, int64(policy.MaximumEncodedBytes)+1))
		if readErr != nil {
			return readErr
		}
		err = observe(0, data)
	}
	if err != nil {
		return err
	}
	var verified uint64
	if expected != nil {
		verified = inspected
	}
	if _, err := fmt.Fprintf(output, "gguf audio: inspected=%d accepted=%d quarantined=%d verified=%d; CPU decoding and optional declared DSP; no model inference, training, or GPU execution\n", inspected, accepted, inspected-accepted, verified); err != nil {
		return err
	}
	if frontend != nil {
		if _, err := fmt.Fprintf(output, "gguf audio: frontend=%s feature_records=%d reconstruction=%t; CPU direct DFT and offline chunks; no ASR or live-stream claim\n", frontendID, featured, *reconstruct); err != nil {
			return err
		}
	}
	if *column != "" && inspected != uint64(*limit) {
		return errors.New("gguf audio: container has fewer non-null values than requested")
	}
	if accepted != inspected {
		return errors.New("gguf audio: quarantined input")
	}
	return nil
}

type inspectionExpectations struct {
	ContainerSHA256 string `json:"container_sha256"`
	Oracle          string `json:"oracle"`
	Observations    []struct {
		EncodedSHA256 string                               `json:"encoded_sha256"`
		DecodedSHA256 string                               `json:"decoded_sha256"`
		Frames        uint64                               `json:"frames"`
		Format        recipecontract.AudioFormat           `json:"format"`
		Outcome       recipecontract.AudioAdmissionOutcome `json:"outcome"`
	} `json:"observations"`
}
