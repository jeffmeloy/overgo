package evaluation

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/benchmarkrecord"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
)

// MeasureFamilyMix releases the catalog reader before the first generation.
func MeasureFamilyMix(ctx context.Context, repository string, model benchmarkrecord.FamilyModel, said io.Writer) ([]runrecord.ServingObservation, error) {
	reader, err := overgodb.OpenReadOnly(repository)
	if err != nil {
		return nil, err
	}
	mix, err := registeredFamilyMix(ctx, reader)
	if err = errors.Join(err, reader.Close()); err != nil || len(mix) == 0 {
		return nil, err
	}
	return benchmarkrecord.MeasureFamilyMix(ctx, model, mix, said)
}

// registeredFamilyMix reads one request per text family in the active benchmark
// catalog. Catalog order and import order are canonical. Use the first case,
// never a demonstration or an answer. This is a timing probe, not a score.
// Only the selected shards need to be read, even for a large suite.
func registeredFamilyMix(ctx context.Context, reader artifact.Reader) ([]benchmarkrecord.FamilyCase, error) {
	id, found, err := artifact.ResolveAlias(ctx, reader, benchmarkCatalogAlias)
	if err != nil || !found {
		return nil, err
	}
	catalog, err := benchmarkCatalogCodec().Require(ctx, reader, id)
	if err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	var mix []benchmarkrecord.FamilyCase
	for _, entry := range catalog.Entries {
		imported, ok, err := dataset.ReadBenchmarkImport(ctx, reader, entry.Dataset)
		if err != nil || !ok || imported.Profile != entry.Profile || imported.Spec.Split != entry.Split {
			return nil, errors.Join(err, fmt.Errorf("evaluation: benchmark import %s differs from its registration", entry.Name))
		}
		family, ok := familyForConversion(imported.Spec.Conversion)
		if !ok || family.domain != DomainText || seen[family.family] || entry.Split == family.shotSplit {
			continue
		}
		record, ok, err := dataset.ReadBenchmarkRecord(ctx, reader, imported.Records[0])
		if err != nil || !ok || record.Profile != imported.Profile || record.Ordinal != 0 {
			return nil, errors.Join(err, fmt.Errorf("evaluation: first case of %s differs from its import", entry.Name))
		}
		fields := make(map[string]json.RawMessage, len(record.Fields))
		for _, f := range record.Fields {
			fields[f.Name] = f.Value
		}
		prompt, err := familyQuestion(family.family, storeCase{entry: entry.Name, fields: fields})
		if err != nil || strings.TrimSpace(prompt) == "" {
			return nil, errors.Join(err, fmt.Errorf("evaluation: no request for %s/0", entry.Name))
		}
		mix = append(mix, benchmarkrecord.FamilyCase{Family: family.family, Case: record.ID, Question: prompt})
		seen[family.family] = true
	}
	return mix, nil
}

// familyQuestion uses the suite's question and option layout. Speed needs no
// answer extraction, rule vocabulary or few-shot examples.
func familyQuestion(family string, c storeCase) (string, error) {
	switch family {
	case "bbh":
		return caseString(c.fields, "input")
	case "ifeval":
		return caseString(c.fields, "prompt")
	case "math":
		return caseString(c.fields, "problem")
	case "mmlu", "mmlu-pro":
		question, err := caseString(c.fields, "question")
		if err != nil {
			return "", err
		}
		field := "choices"
		if family == "mmlu-pro" {
			field = "options"
		}
		options, err := caseStrings(c.fields, field)
		if err != nil || len(options) < 2 || len(options) > len(choiceLetters) || strings.TrimSpace(question) == "" {
			return "", errors.Join(err, errors.New("invalid choice request"))
		}
		return letteredPrompt(question, options), nil
	case "musr":
		source, _, err := assembleMuSRSuite([]storeCase{c})
		if err != nil {
			return "", err
		}
		return source.(GroupedChoiceSuite).Cases[0].Prompt, nil
	}
	return "", fmt.Errorf("evaluation: no question layout for %s", family)
}
