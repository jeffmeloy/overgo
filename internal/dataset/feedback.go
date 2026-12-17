package dataset

import "overgo/internal/artifact"

// FeedbackMessage is one context message of a feedback or pair export (export/context.py messages): role and content,
// and for a tool turn its kind and tool fields, which the template does not render.
type FeedbackMessage struct {
	Role        string  `json:"role"`
	Content     string  `json:"content"`
	Kind        string  `json:"kind,omitempty"`
	ToolName    *string `json:"tool_name,omitempty"`
	ToolCallID  *string `json:"tool_call_id,omitempty"`
	PayloadJSON *string `json:"payload_json,omitempty"`
}

// FeedbackContext is the context every completion of a turn shares: the original system prompt (null when there is
// none) and the turns before it.
type FeedbackContext struct {
	System   *string           `json:"system"`
	Messages []FeedbackMessage `json:"messages"`
}

// Key hashes the original system prompt and the completed turns, including tool identities.
func (c FeedbackContext) Key() (string, error) {
	var system any
	if c.System != nil {
		system = *c.System
	}
	turns := make([]any, len(c.Messages))
	for i, m := range c.Messages {
		kind := m.Kind
		if kind == "" {
			kind = artifact.RecordTurnText
		}
		turn := map[string]any{"kind": kind, "role": m.Role, "text": m.Content}
		for key, value := range map[string]*string{"tool_name": m.ToolName, "tool_call_id": m.ToolCallID, "payload_json": m.PayloadJSON} {
			if value != nil {
				turn[key] = *value
			}
		}
		turns[i] = turn
	}
	canonical, err := artifact.EncodeRecordJSON(map[string]any{"system": system, "turns": turns})
	if err != nil {
		return "", err
	}
	return artifact.SHA256Hex(canonical.Bytes()), nil
}

// RolloutReward is the reward the reference scores rollouts by (export/feedback.py REWARD_FORMULA).
const RolloutReward = "reward = -(reward-set hits per 1000 prose words) - meaning_penalty * (attempt failed the meaning check)"
