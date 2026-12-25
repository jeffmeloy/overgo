package bookstudio

import (
	_ "embed"
	"fmt"
	"strings"
	"sync"

	"overgo/internal/strictjson"
)

//go:embed looks.json
var looksRecord []byte

// Look is the style a whole film is drawn in.
type Look struct {
	Name      string `json:"name,omitzero"`
	Medium    string `json:"medium"`
	Materials string `json:"materials,omitzero"`
	Light     string `json:"light,omitzero"`
	Lens      string `json:"lens,omitzero"`
	Details   string `json:"details,omitzero"`
	People    string `json:"people,omitzero"` // how bodies and faces are drawn, left out of pictures of empty places
}

// looksNow are the styles that a new film is offered.
var looksNow = sync.OnceValue(func() []Look {
	var read []Look
	if err := strictjson.DecodeBytes(looksRecord, &read); err != nil {
		panic(fmt.Errorf("looks.json, built into this program: %w", err))
	}
	return read
})

// Style is the look in one phrase, as every shot's text has it.
func (l Look) Style() string {
	return phrase("; ", l.Medium, l.Materials, l.Light, l.Lens, phrase(", ", l.People, l.Details))
}

// phrase joins the parts that say something.
func phrase(between string, parts ...string) string {
	var said []string
	for _, part := range parts {
		if part = strings.TrimRight(strings.TrimSpace(part), ".;,"); part != "" {
			said = append(said, part)
		}
	}
	return strings.Join(said, between)
}
