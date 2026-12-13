package evaluation

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"unicode"
)

const ifevalIndexedParagraph = "lm-eval/ifeval/indexed-paragraph/v1"

func compileIFEvalParagraph(source instructionRule) (compiledInstructionRule, error) {
	result := compiledInstructionRule{source: source}
	if source.Count == nil || source.Count.Relation != relationEqual || source.Count.Value <= 0 || source.Ordinal <= 0 || source.Ordinal > source.Count.Value || len(source.Values) != 1 || source.Values[0] == "" {
		return result, errors.New("evaluation: unresolved IFEval paragraph operands")
	}
	// The retained corpus declares ASCII target words. Other vocabularies need
	// a bound Unicode lowercase contract before admission.
	for _, r := range source.Values[0] {
		if r > unicode.MaxASCII {
			return result, errors.New("evaluation: unsupported non-ASCII IFEval paragraph operand")
		}
	}
	return result, nil
}

func (rule compiledInstructionRule) matchesIFEvalParagraph(response string) bool {
	paragraphs := strings.Split(response, "\n\n")
	count := 0
	for _, paragraph := range paragraphs {
		if trimIFEvalSpace(paragraph) != "" {
			count++
		}
	}
	if count != rule.source.Count.Value || rule.source.Ordinal > count {
		return false
	}
	// Native counts nonempty paragraphs but indexes the original split.
	paragraph := trimIFEvalSpace(paragraphs[rule.source.Ordinal-1])
	if paragraph == "" {
		return false
	}
	if end := strings.IndexFunc(paragraph, isIFEvalSpace); end >= 0 {
		paragraph = paragraph[:end]
	}
	word := strings.TrimLeft(strings.TrimLeft(paragraph, "'"), `"`)
	if end := strings.IndexAny(word, `.,?!'"`); end >= 0 {
		word = word[:end]
	}
	return lowerIFEvalASCIIComparison(word) == strings.ToLower(rule.source.Values[0])
}

func ifevalParagraphFor(id string, kwargs map[string]json.RawMessage) ([]instructionRule, error) {
	var count, ordinal int
	var first string
	for name, operand := range map[string]any{"num_paragraphs": &count, "nth_paragraph": &ordinal, "first_word": &first} {
		if err := json.Unmarshal(kwargs[name], operand); err != nil {
			return nil, unmappedOperand(id, name, err)
		}
	}
	rule := instructionRule{Name: id, Kind: ifevalIndexedParagraph, Values: []string{first}, Count: &countRule{Relation: relationEqual, Value: count}, Ordinal: ordinal}
	if _, err := compileIFEvalParagraph(rule); err != nil {
		return nil, fmt.Errorf("%w: %s: %w", errIFEvalUnmapped, id, err)
	}
	return []instructionRule{rule}, nil
}
