package evaluation

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataset"
)

// LossyInputs identifies the exact active catalog checked, including
// demonstration records and families outside the default scoring draw.
type LossyInputs struct {
	dataset.LossySet
	Catalog artifact.ID
	Records int
}

func CheckedLossyInputs(ctx context.Context, reader artifact.Reader) (LossyInputs, error) {
	set, err := dataset.LossyPassages()
	if err != nil {
		return LossyInputs{}, err
	}
	id, found, err := artifact.ResolveAlias(ctx, reader, benchmarkCatalogAlias)
	if err != nil || !found {
		return LossyInputs{}, errors.Join(err, ErrNoBenchmarkCatalog)
	}
	catalog, err := benchmarkCatalogCodec().Require(ctx, reader, id)
	if err != nil {
		return LossyInputs{}, err
	}
	inputs := LossyInputs{LossySet: set, Catalog: id}
	// Index the small side once. This also finds a passage wrapped in a
	// longer question, an answer or a nested list of answer options.
	index := curation.NewOverlapIndex()
	for _, p := range set.Passages {
		item, err := curation.QuestionItem(p.Text)
		if err != nil {
			return LossyInputs{}, err
		}
		if err := index.Add(p.Digest.String(), item); err != nil {
			return LossyInputs{}, err
		}
	}
	for _, entry := range catalog.Entries {
		imported, ok, err := dataset.ReadBenchmarkImport(ctx, reader, entry.Dataset)
		if err != nil || !ok || imported.Profile != entry.Profile || imported.Spec.Split != entry.Split {
			return LossyInputs{}, errors.Join(err, fmt.Errorf("evaluation: invalid import %s", entry.Name))
		}
		for i, key := range imported.Records {
			if err := ctx.Err(); err != nil {
				return LossyInputs{}, err
			}
			record, ok, err := dataset.ReadBenchmarkRecord(ctx, reader, key)
			if err != nil || !ok || record.Profile != entry.Profile || record.Ordinal != uint64(i) {
				return LossyInputs{}, errors.Join(err, fmt.Errorf("evaluation: invalid record %s/%d", entry.Name, i))
			}
			for _, field := range record.Fields {
				if err := checkPassageField(index, field.Value); err != nil {
					return LossyInputs{}, fmt.Errorf("evaluation: %s/%d/%s: %w", entry.Name, i, field.Name, err)
				}
			}
			inputs.Records++
		}
	}
	if inputs.Records == 0 {
		return LossyInputs{}, ErrNoBenchmarkCatalog
	}
	return inputs, nil
}

func checkPassageField(index *curation.OverlapIndex, raw json.RawMessage) error {
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	for {
		token, err := decoder.Token()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
		text, ok := token.(string)
		if !ok || strings.TrimSpace(text) == "" {
			continue
		}
		item, err := curation.QuestionItem(text)
		if err != nil {
			return err
		}
		if hit := index.Match(item); hit.Reference != "" {
			return fmt.Errorf("comparison passage %s overlaps (%s)", hit.Reference, hit.Kind)
		}
	}
}
