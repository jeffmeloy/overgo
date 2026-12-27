package trainingworkflow

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataset"
	"overgo/internal/recipecontract"
	"overgo/internal/trainingdata"
)

func exampleItem(ctx context.Context, record trainingdata.Example) (TrainingItem, error) {
	if len(record.Values) == 1 {
		value := record.Values[0]
		switch value.Modality {
		case recipecontract.ModalityImage:
			if value.Encoding != trainingdata.EncodingFloat32LE {
				image, err := trainingdata.ImageProcessor(trainingdata.RoleInput)(ctx, trainingdata.RawRecord{ID: record.ID, Group: record.Group, Data: value.Data})
				if err != nil {
					return TrainingItem{}, err
				}
				value = image.Values[0]
			}
			return MediaItem(record.ID, value)
		case recipecontract.ModalityText:
			if err := checkMarkers(value.Data); err != nil {
				return TrainingItem{}, err
			}
			var doc struct {
				Prompt   string                `json:"prompt"`
				Messages []dataset.ChatMessage `json:"messages"`
			}
			if data := bytes.TrimSpace(value.Data); len(data) > 0 && data[0] == '{' && json.Valid(data) {
				if err := json.Unmarshal(value.Data, &doc); err != nil {
					return TrainingItem{}, err
				}
				if doc.Prompt != "" {
					return TextItem(record.ID, doc.Prompt)
				}
				if len(doc.Messages) > 0 {
					item, err := curation.ConversationItem(dataset.Conversation{Messages: doc.Messages})
					return TrainingItem{Name: record.ID, Digest: item.Digest(), Content: item}, err
				}
			}
			return TextItem(record.ID, string(value.Data))
		case recipecontract.ModalityTable:
			var table any
			if err := json.Unmarshal(value.Data, &table); err != nil {
				return TrainingItem{}, err
			}
			data, err := json.Marshal(table)
			return BytesItem(record.ID, data), err
		}
	}
	id, err := artifact.JSONID(artifact.KindProfile, record.Values)
	return TrainingItem{Name: record.ID, Digest: id.DigestHex()}, err
}

// The training and held identities name a stream, not the example values.
// Seal both at materialization and recheck at the boundary of the callback.
func (data ObjectiveData) binding() (artifact.ID, error) {
	return artifact.JSONID(artifact.KindProfile, struct {
		Examples          map[string]HeldoutExample
		Training, Heldout artifact.ID
		Order             []string
	}{data.Examples, data.Training, data.Heldout, data.Order})
}

func (data ObjectiveData) checkInputs(session SessionAuthority, shown []HeldoutExample, held dataset.Membership) (int, error) {
	current, err := data.binding()
	if err != nil || !data.seal.Valid() || current != data.seal || data.source != session.use.dataset {
		return 0, errors.Join(err, errors.New("training input: missing or changed materialized records"))
	}
	var training, scored []TrainingItem
	for _, example := range shown {
		if len(data.items[example.Record]) == 0 {
			return 0, fmt.Errorf("training input: missing record %q", example.Record)
		}
		training = append(training, data.items[example.Record]...)
	}
	for _, record := range held.Records {
		if len(data.items[record.ID]) == 0 {
			return 0, fmt.Errorf("training input: missing held record %q", record.ID)
		}
		scored = append(scored, data.items[record.ID]...)
	}
	return session.CheckInputs(training, scored)
}

type objectiveReadKey struct{}

// ReadObjective records only items from the admitted training membership.
func ReadObjective(ctx context.Context, id string) error {
	use, ok := ctx.Value(objectiveReadKey{}).(*inputUse)
	if !ok || len(use.admitted[id]) == 0 {
		return fmt.Errorf("training input: unselected objective record %q", id)
	}
	use.reads = append(use.reads, use.admitted[id]...)
	return nil
}
