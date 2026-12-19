package evaluation

import (
	"fmt"
	"slices"
	"strings"
)

// MediaKind is the kind of media a case's prompt rides.
type MediaKind string

const (
	// MediaVideo is a case that asks about one video clip.
	MediaVideo MediaKind = "video"
	// MediaImage is a case that asks about one still image.
	MediaImage MediaKind = "image"
	// MediaAudio is a case that asks about one recording.
	MediaAudio MediaKind = "audio"
)

// NamedMedia is one medium a case's prompt names.
type NamedMedia struct {
	Kind MediaKind
	Name string
}

// mediaPromptOpening and mediaPromptClosing frame the one line that names a
// case's media: a suite stays a plain text document, and a runtime that holds
// the media resolves the name against its own root.
const (
	mediaPromptOpening = "<overgo-media "
	mediaPromptClosing = ">"
	// mediaPromptFields is the kind and the name the line holds.
	mediaPromptFields = 2
)

// mediaPrompt is the prompt of a case that asks its question of the named
// media: the line that names it, then the question.
func mediaPrompt(kind MediaKind, name, question string) string {
	return fmt.Sprintf("%skind=%s name=%s%s\n%s", mediaPromptOpening, kind, name, mediaPromptClosing, question)
}

// mediaPrompts is the prompt of a case that asks its question of several media, each named on a line of its own in the
// order a model is shown them; of one medium it is mediaPrompt's.
func mediaPrompts(media []NamedMedia, question string) string {
	for _, named := range slices.Backward(media) {
		question = mediaPrompt(named.Kind, named.Name, question)
	}
	return question
}

// ParseMediaPrompts reads every medium a prompt names, in order, and the question after them; a prompt that names none
// is its own question.
func ParseMediaPrompts(prompt string) (media []NamedMedia, question string) {
	for {
		kind, name, rest, named := ParseMediaPrompt(prompt)
		if !named {
			return media, prompt
		}
		media, prompt = append(media, NamedMedia{Kind: kind, Name: name}), rest
	}
}

// ParseMediaPrompt reads what mediaPrompt wrote, and reports false for a
// prompt that names no media. A name holds no whitespace, so the line
// holds exactly the kind and the name.
func ParseMediaPrompt(prompt string) (kind MediaKind, name, question string, ok bool) {
	line, question, found := strings.Cut(prompt, "\n")
	line, opened := strings.CutPrefix(line, mediaPromptOpening)
	line, closed := strings.CutSuffix(line, mediaPromptClosing)
	if !found || !opened || !closed {
		return "", "", "", false
	}
	fields := strings.Fields(line)
	kindField, hasKind := strings.CutPrefix(fieldAt(fields, 0), "kind=")
	nameField, hasName := strings.CutPrefix(fieldAt(fields, 1), "name=")
	if len(fields) != mediaPromptFields || !hasKind || !hasName || nameField == "" || !slices.Contains([]MediaKind{MediaVideo, MediaImage, MediaAudio}, MediaKind(kindField)) {
		return "", "", "", false
	}
	return MediaKind(kindField), nameField, question, true
}

func fieldAt(fields []string, index int) string {
	if index < len(fields) {
		return fields[index]
	}
	return ""
}
