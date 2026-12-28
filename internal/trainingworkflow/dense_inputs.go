package trainingworkflow

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/trainingprogram"
)

func (s SessionAuthority) checkDense(ctx context.Context, reader artifact.Reader, raw []byte, prepared densePrepared, proof bool) error {
	if prepared.data.Dataset != s.use.dataset {
		return errors.New("training input: prepared stream differs from authorized dataset")
	}
	if s.Objective == trainingprogram.ObjectiveTokenPrediction {
		if err := s.CheckRaw(raw); err != nil {
			return err
		}
		for i, window := range prepared.tokens {
			item, err := ValueItem(fmt.Sprintf("window-%d", i), window)
			if err != nil {
				return err
			}
			if _, err := s.CheckInputs([]TrainingItem{item}, nil); err != nil {
				return err
			}
			s.use.reads = append(s.use.reads, item)
		}
		return nil
	}
	if err := checkMarkers(raw); err != nil {
		return err
	}
	var training, held []TrainingItem
	var reads []TrainingItem
	if len(prepared.cases) > 0 {
		for _, record := range prepared.cases {
			prompt, _, ok := prepared.prompts.Asked(record.name)
			if !ok {
				return fmt.Errorf("training input: no prompt for %q", record.name)
			}
			item, err := TextItem(record.name, prompt)
			if err != nil {
				return err
			}
			training = append(training, item)
			reads = append(reads, TrainingItem{Name: item.Name, Digest: item.Digest})
		}
	} else {
		selected := map[string]bool{}
		read := func(name string, value any) error {
			item, err := ValueItem(name, value)
			if err != nil {
				return err
			}
			selected[name] = true
			reads = append(reads, item)
			return nil
		}
		for _, batch := range prepared.pairs {
			for _, pair := range batch.Pairs {
				if err := read(pair.ID, pair); err != nil {
					return err
				}
			}
		}
		for _, batch := range prepared.unpaired {
			for _, record := range batch.Examples {
				if err := read(record.ID, record); err != nil {
					return err
				}
			}
		}
		for _, group := range prepared.groups {
			for _, record := range group.Rollouts {
				if err := read(record.ID, record); err != nil {
					return err
				}
			}
		}
		objective, split, err := recipeObjective(ctx, reader, s.Program.Definition())
		if err != nil {
			return err
		}
		outside := map[string]bool{}
		if split != nil {
			partner, err := dataset.SplitPartner(ctx, reader, split.ID)
			if err != nil {
				return err
			}
			if !proof && objective.Kind == trainingprogram.ObjectiveDPO {
				if err := evaluation.CheckHeldoutDesign(partner, objective.HeldoutRecords); err != nil {
					return err
				}
			}
			for _, r := range partner.Records {
				outside[r.ID] = true
			}
		}
		decoder := json.NewDecoder(bytes.NewReader(raw))
		for decoder.More() {
			var record struct{ ID, Prompt string }
			if err := decoder.Decode(&record); err != nil {
				return err
			}
			item, err := TextItem(record.ID, record.Prompt)
			if err != nil {
				return err
			}
			if outside[record.ID] {
				held = append(held, item)
			}
			if selected[record.ID] {
				training = append(training, item)
				delete(selected, record.ID)
			}
		}
		if len(selected) > 0 || len(held) != len(outside) {
			return errors.New("training input: incomplete preference or reward selection")
		}
	}
	if _, err := s.CheckInputs(training, held); err != nil {
		return err
	}
	if _, err := s.CheckInputs(reads, nil); err != nil {
		return err
	}
	s.use.reads = append(s.use.reads, reads...)
	return nil
}
