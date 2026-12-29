package latentmusic

import (
	"errors"
	"fmt"
	"strings"
)

const (
	semanticCodes  = 64000
	codesPerSecond = 5
)

func (p Blueprint) validate() error {
	if strings.TrimSpace(p.Caption) == "" || strings.TrimSpace(p.KeyScale) == "" ||
		strings.ContainsAny(p.Caption+p.KeyScale, "\r\n") || p.Duration <= 0 || p.BPM <= 0 || p.TimeSignature <= 0 {
		return errors.New("invalid planner metadata")
	}
	if p.Language != "unknown" {
		if len(p.Language) != 2 {
			return errors.New("expected a two-letter vocal language")
		}
		for _, r := range p.Language {
			if r < 'a' || r > 'z' {
				return errors.New("invalid vocal language")
			}
		}
	}
	for _, s := range []string{p.Caption, p.Lyrics, p.KeyScale} {
		if strings.Contains(s, "<|") || strings.Contains(s, "<think>") || strings.Contains(s, "</think>") {
			return errors.New("unexpected control token in music prompt")
		}
	}
	return nil
}

func (p Blueprint) metadata() string {
	return fmt.Sprintf("bpm: %d\ncaption: %s\nduration: %d\nkeyscale: %s\nlanguage: %s\ntimesignature: %d", p.BPM, p.Caption, p.Duration, p.KeyScale, p.Language, p.TimeSignature)
}

func (p Blueprint) codePrompt() string {
	return fmt.Sprintf("<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n<|im_end|>\n<|im_start|>user\n# Caption\n%s\n\n# Lyric\n%s\n<|im_end|>\n<|im_start|>assistant\n<think>\n%s\n</think>\n\n", p.Caption, p.Lyrics, p.metadata())
}
