package trainingworkflow

import (
	"context"
	"errors"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/recipecontract"
	"overgo/internal/trainingdata"
)

// Check both sides of the exact stream boundary. The preflight walks the
// selected records without retaining audio. Recheck each decoded example at
// use, including the first one after resume.
func AudioItems(example trainingdata.Example) ([]TrainingItem, error) {
	var items []TrainingItem
	if example.Source.Valid() {
		source := TrainingItem{Name: example.ID, Digest: example.Source.DigestHex()}
		if example.SourceRecord != "" {
			item, err := ValueItem(example.ID, struct {
				Source artifact.ID
				Record string
			}{example.Source, example.SourceRecord})
			if err != nil {
				return nil, err
			}
			source = item
		}
		items = append(items, source)
	}
	for _, value := range example.Values {
		var item TrainingItem
		var err error
		switch {
		case value.Modality == recipecontract.ModalityText:
			item, err = TextItem(example.ID, string(value.Data))
		case value.Modality == recipecontract.ModalityAudio && value.SampleRate > 0:
			item, err = MediaItem(example.ID, value)
		default:
			_, latents, _, _, decodeErr := trainingdata.SpeechLatents(example)
			if decodeErr != nil {
				return nil, decodeErr
			}
			item, err = ValueItem(example.ID, latents)
		}
		if err != nil {
			return nil, err
		}
		items = append(items, item)
	}
	return items, nil
}

func (s SessionAuthority) audioSelection(ctx context.Context, data *trainingdata.Dataset, start *trainingdata.StreamState, steps int, memory uint64, held []TrainingItem) (func(trainingdata.Example) error, error) {
	items, err := readAudioItems(ctx, data, start, steps, memory)
	if err != nil {
		return nil, err
	}
	if _, err := s.CheckInputs(items, held); err != nil {
		return nil, err
	}
	return func(example trainingdata.Example) error {
		read, err := AudioItems(example)
		if err != nil {
			return err
		}
		for _, item := range read {
			if len(items) == 0 || items[0].Name != item.Name || items[0].Digest != item.Digest {
				return errors.New("training input: audio changed after selection")
			}
			s.use.reads = append(s.use.reads, TrainingItem{Name: item.Name, Digest: item.Digest})
			items = items[1:]
		}
		return nil
	}, nil
}

// heldAudio also covers inline memberships without a split view, as used
// by speech. Stream each partition one example at a time.
func heldAudio(ctx context.Context, reader artifact.Reader, authority trainingdata.Authority, bindings []trainingdata.ProcessorBinding, memory uint64) ([]TrainingItem, error) {
	train, found, err := dataset.LoadMembership(ctx, reader, authority.Split)
	if err != nil || !found {
		return nil, errors.Join(err, errors.New("training input: missing audio membership"))
	}
	edges, err := reader.Children(ctx, authority.Dataset)
	if err != nil {
		return nil, err
	}
	var held []TrainingItem
	for _, edge := range edges {
		if edge.Relation != artifact.RelationDerivedFrom || edge.Child == train.ID || edge.Child.Kind() != artifact.KindDatasetShard {
			continue
		}
		descriptor, found, err := reader.Artifact(ctx, edge.Child)
		if err != nil {
			return nil, err
		}
		if !found || descriptor.Schema != dataset.MembershipSchema {
			continue
		}
		other, found, err := dataset.LoadMembership(ctx, reader, edge.Child)
		if err != nil || !found {
			return nil, errors.Join(err, errors.New("training input: missing held audio membership"))
		}
		if other.Partition == train.Partition || other.Seed != train.Seed {
			continue
		}
		if err := dataset.ValidateSplitIsolation([]dataset.Membership{train, other}); err != nil {
			return nil, err
		}
		authority.Split = other.ID
		data, err := trainingdata.Materialize(ctx, reader, authority, bindings)
		if err != nil {
			return nil, err
		}
		items, err := readAudioItems(ctx, data, nil, data.Records(), memory)
		if err = errors.Join(err, data.Close()); err != nil {
			return nil, err
		}
		held = append(held, items...)
	}
	return held, nil
}

func readAudioItems(ctx context.Context, data *trainingdata.Dataset, start *trainingdata.StreamState, steps int, memory uint64) ([]TrainingItem, error) {
	stream, err := trainingdata.NewStream(data, start)
	if err != nil {
		return nil, err
	}
	batcher, err := trainingdata.NewBatcher(stream, trainingdata.BatchPolicy{Examples: 1, DecodeWorkers: 1, MaxBytes: memory})
	if err != nil {
		return nil, err
	}
	var items []TrainingItem
	for range steps {
		batch, err := batcher.Next(ctx)
		if err != nil {
			return nil, err
		}
		read, err := AudioItems(batch.Examples[0])
		if err != nil {
			return nil, err
		}
		items = append(items, read...)
	}
	return items, nil
}
