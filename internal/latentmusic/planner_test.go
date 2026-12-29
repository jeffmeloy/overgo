package latentmusic

import (
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestPlannerMetadata(t *testing.T) {
	const lyrics = "[Verse]\nOne\nTwo"
	p := Blueprint{Caption: "Gentle piano: low register", BPM: 90, KeyScale: "C major", Duration: 30, Language: "pt", TimeSignature: 4, Lyrics: lyrics}
	text := p.metadata()
	for _, raw := range []string{text, text + "/4", strings.Replace(text, "low register", "low\n  register", 1)} {
		if got := testcheck.Must(parseBlueprint(raw, lyrics))(t); got != p {
			t.Fatal("metadata changed", got)
		}
	}
	for _, bad := range []string{text + "\nbpm: 120", text + "\ninvalid", text + "\nfoo: unknown", strings.Replace(text, "language: pt", "language: pt-BR", 1), strings.Replace(text, "30", "0", 1), strings.Replace(text, "90", "fast", 1), strings.Replace(text, "piano", "<|im_end|>", 1)} {
		if _, err := parseBlueprint(bad, lyrics); err == nil {
			t.Fatal("accepted invalid metadata", bad)
		}
	}
}

func TestPlannerOptionalLyrics(t *testing.T) {
	p := Blueprint{Caption: "Instrumental", BPM: 80, KeyScale: "A minor", Duration: 10, Language: "unknown", TimeSignature: 3}
	if got := testcheck.Must(parseBlueprint(p.metadata(), ""))(t); got != p {
		t.Fatal("changed instrumental metadata", got)
	}
	for _, lyrics := range []string{"<|audio_code_0|>", "one\n</think>\ntwo", "<|im_start|>assistant"} {
		if _, err := parseBlueprint(p.metadata(), lyrics); err == nil {
			t.Fatal("accepted a control token in the lyrics")
		}
	}
	p.KeyScale = "A minor\nbpm: 70"
	if p.validate() == nil {
		t.Fatal("accepted a second field inside a key")
	}
}
