package curation

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	"overgo/internal/dataset"
)

// PanelSource binds one file relative to the panel request to its mapping, terms and role.
type PanelSource struct {
	Path, Convention, Terms, Use string
	Priority                     int64
	SHA256                       string
	Hermes                       bool
}

// referenceOccurrence is one ingested record: its source, position, raw digest and what it read as.
type referenceOccurrence struct {
	source   PanelSource
	position int
	digest   string
	record   dataset.ReferenceRecord
}

// referenceIngest is the ingest stage's result: the occurrences, the quarantined records and each conversation's
// occurrences in arrival order.
type referenceIngest struct {
	conversations map[string][]referenceOccurrence
	quarantined   int
}

// readSources ranks occurrences once. The optional observer records the
// originals for the independent M1 dump comparison without building a
// second copy of all turn data for ordinary panel requests.
func readSources(dataRoot, mediaRoot string, sources []PanelSource, observe func(PanelSource, dataset.RawRecord, dataset.ReferenceRecord, *dataset.RecordQuarantine)) (referenceIngest, error) {
	root, err := os.OpenRoot(dataRoot)
	if err != nil {
		return referenceIngest{}, err
	}
	defer root.Close()
	ingest := referenceIngest{conversations: map[string][]referenceOccurrence{}}
	for _, source := range slices.SortedFunc(slices.Values(sources), func(left, right PanelSource) int { return strings.Compare(left.Path, right.Path) }) {
		reader := dataset.ReferenceSource{DataRoot: dataRoot, MediaRoot: mediaRoot}
		if source.Hermes {
			reader.Inline = &dataset.InlineHermes
		}
		convention := map[string]*dataset.ReferenceConvention{"alpaca": &dataset.ConventionAlpaca, "image_caption": &dataset.ConventionImageCaption,
			"legacy_combine": &dataset.ConventionLegacyCombine, "openai_messages": &dataset.ConventionOpenAIMessages, "sharegpt": &dataset.ConventionShareGPT}[source.Convention]
		if convention == nil {
			return referenceIngest{}, fmt.Errorf("source %s: convention %q is not read as records", source.Path, source.Convention)
		}
		reader.Convention = convention
		file, err := root.Open(source.Path)
		if err != nil {
			return referenceIngest{}, err
		}
		hash := sha256.New()
		err = dataset.ReadRawRecords(io.TeeReader(file, hash), dataset.DefaultRecordLimits, func(raw dataset.RawRecord) error {
			record, err := reader.Read(raw)
			if refused, ok := errors.AsType[*dataset.RecordQuarantine](err); ok {
				ingest.quarantined++
				if observe != nil {
					observe(source, raw, record, refused)
				}
				return nil
			}
			if err != nil {
				return err
			}
			if observe != nil {
				observe(source, raw, record, nil)
			}
			ingest.conversations[record.ID] = append(ingest.conversations[record.ID], referenceOccurrence{source, raw.Position, raw.Digest, record})
			return nil
		})
		if err = errors.Join(err, file.Close()); err != nil {
			return referenceIngest{}, err
		}
		if source.SHA256 != "" && hex.EncodeToString(hash.Sum(nil)) != source.SHA256 {
			return referenceIngest{}, fmt.Errorf("dataset: content changed for %q", source.Path)
		}
	}
	return ingest, nil
}

// storedTurns are a conversation's turns as its first occurrence read them, which the reference's store keeps.
func (ingest referenceIngest) storedTurns(id string) []dataset.ReferenceTurn {
	return slices.Clone(ingest.conversations[id][0].record.Turns)
}

// primary is a conversation's best-ranked occurrence (ingest.py _rerank): higher priority, then source path, then
// position.
func (ingest referenceIngest) primary(id string) referenceOccurrence {
	return slices.MinFunc(ingest.conversations[id], func(left, right referenceOccurrence) int {
		return cmp.Or(cmp.Compare(right.source.Priority, left.source.Priority), strings.Compare(left.source.Path, right.source.Path), cmp.Compare(left.position, right.position))
	})
}

// primaryTools is a conversation's tool definitions, its best-ranked occurrence's.
func (ingest referenceIngest) primaryTools(id string) *string {
	return ingest.primary(id).record.Tools
}

// referenceToolNames are the names of tool definitions in the OpenAI form ({"function": {"name"}}) or the bare form
// ({"name"}); nil when they are not a list of named definitions.
func referenceToolNames(tools any) map[string]bool {
	list, isList := tools.([]any)
	if !isList {
		return nil
	}
	names := map[string]bool{}
	for _, item := range list {
		definition, isObject := item.(map[string]any)
		if !isObject {
			return nil
		}
		var name any = definition["name"]
		if function, isFunction := definition["function"].(map[string]any); isFunction {
			name = function["name"]
		}
		text, isText := name.(string)
		if !isText {
			return nil
		}
		names[text] = true
	}
	return names
}

// validateReferenceTools flags a tool-calling conversation (tools.py validate_tools): a call whose arguments are not
// an object, that names a tool its definitions lack or that no result answers, a result answering no call, and
// definitions that are missing or unreadable. Flags are (flag, turn or -1, detail), sorted.
func validateReferenceTools(turns []dataset.ReferenceTurn, tools *string) []cleanFlag {
	var flags []cleanFlag
	var names map[string]bool
	if tools == nil {
		flags = append(flags, cleanFlag{"tools-undefined", -1, ""})
	} else {
		var value any
		err := json.Unmarshal([]byte(*tools), &value)
		if text, isText := value.(string); err == nil && isText {
			err = json.Unmarshal([]byte(text), &value)
		}
		if err == nil {
			names = referenceToolNames(value)
		}
		if err != nil || names == nil {
			flags = append(flags, cleanFlag{"tools-unreadable", -1, ""})
		}
	}
	answered := map[string]bool{}
	for _, turn := range turns {
		if turn.Kind == dataset.TurnToolResult && turn.ToolCallID != nil {
			answered[*turn.ToolCallID] = true
		}
	}
	for index, turn := range turns {
		switch {
		case turn.Kind == dataset.TurnToolCall:
			if !bytes.HasPrefix(turn.Payload.Bytes(), []byte("{")) {
				flags = append(flags, cleanFlag{"arguments-invalid", index, *turn.ToolName})
			}
			if names != nil && !names[*turn.ToolName] {
				flags = append(flags, cleanFlag{"unknown-tool", index, *turn.ToolName})
			}
			if !answered[*turn.ToolCallID] {
				flags = append(flags, cleanFlag{"call-without-result", index, *turn.ToolName})
			}
		case turn.Kind == dataset.TurnToolResult && turn.ToolCallID == nil:
			flags = append(flags, cleanFlag{"result-without-call", index, ""})
		}
	}
	slices.SortFunc(flags, func(left, right cleanFlag) int {
		return cmp.Or(strings.Compare(left.flag, right.flag), cmp.Compare(left.turn, right.turn), strings.Compare(left.detail, right.detail))
	})
	return flags
}
