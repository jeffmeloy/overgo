package trainingworkflow

import (
	"errors"
	"maps"
	"slices"
	"strings"

	"overgo/internal/curation"
	"overgo/internal/dataset"
	"overgo/internal/strictjson"
)

func visitScoredValue(name, key string, data []byte, visit func(TrainingItem) error) error {
	var value any
	if err := strictjson.DecodeBytes(data, &value); err != nil {
		return err
	}
	return walkScoredValue(name, strings.ToLower(key), value, visit)
}

// Only question fields identify a task inside a longer prompt. A choice
// label, category or other short metadata value must never block prose.
func walkScoredValue(name, key string, value any, visit func(TrainingItem) error) error {
	switch v := value.(type) {
	case map[string]any:
		for _, k := range slices.Sorted(maps.Keys(v)) {
			if err := walkScoredValue(name, strings.ToLower(k), v[k], visit); err != nil {
				return err
			}
		}
	case []any:
		if key == "messages" || key == "conversations" {
			var doc dataset.Conversation
			for _, entry := range v {
				turn, ok := entry.(map[string]any)
				if !ok {
					return errors.New("training input: malformed scored conversation")
				}
				role, _ := turn["role"].(string)
				content, _ := turn["content"].(string)
				if key == "conversations" {
					role, _ = turn["from"].(string)
					content, _ = turn["value"].(string)
					switch role {
					case "human":
						role = "user"
					case "gpt":
						role = "assistant"
					}
				}
				doc.Messages = append(doc.Messages, dataset.ChatMessage{Role: role, Content: content})
				if role == "user" {
					if err := walkScoredValue(name, "prompt", content, visit); err != nil {
						return err
					}
				}
			}
			item, err := curation.ConversationItem(doc)
			if err != nil {
				return err
			}
			return visit(contentItem(name, item))
		}
		for _, element := range v {
			if err := walkScoredValue(name, key, element, visit); err != nil {
				return err
			}
		}
	case string:
		if key == "sha256" {
			return visit(TrainingItem{Name: name, Digest: v})
		}
		if strings.TrimSpace(v) == "" {
			return nil
		}
		item, err := TextItem(name, v)
		if err != nil {
			return err
		}
		switch key {
		case "", "question", "prompt", "input", "problem", "text", "context", "narrative", "instruction", "query", "passage":
		default:
			item.Content = curation.OverlapItem{}
		}
		return visit(item)
	}
	return nil
}
