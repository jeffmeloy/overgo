package latentmusic

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
)

const (
	semanticCodes  = 64000
	codesPerSecond = 5
)

// parseBlueprint reads the flat metadata section of the planner's assistant
// turn. Lyrics stay with the user turn, including line breaks and markers.
func parseBlueprint(section, lyrics string) (Blueprint, error) {
	fields := make(map[string]string)
	var last string
	for line := range strings.SplitSeq(strings.TrimSpace(section), "\n") {
		if strings.HasPrefix(line, "  ") && last == "caption" {
			fields[last] += " " + strings.TrimSpace(line)
			continue
		}
		k, v, ok := strings.Cut(line, ": ")
		if !ok || fields[k] != "" || strings.TrimSpace(v) == "" {
			return Blueprint{}, fmt.Errorf("invalid planner field %q", k)
		}
		fields[k] = strings.TrimSpace(v)
		last = k
	}
	p := Blueprint{Caption: fields["caption"], KeyScale: fields["keyscale"], Language: fields["language"], Lyrics: lyrics}
	for k, dst := range map[string]*int{"bpm": &p.BPM, "duration": &p.Duration, "timesignature": &p.TimeSignature} {
		v := fields[k]
		if k == "timesignature" {
			v = strings.TrimSuffix(v, "/4")
		}
		n, err := strconv.Atoi(v)
		if err != nil {
			return Blueprint{}, fmt.Errorf("invalid planner %s: %w", k, err)
		}
		*dst = n
	}
	if len(fields) != 6 {
		return Blueprint{}, errors.New("expected six planner fields")
	}
	if err := p.validate(); err != nil {
		return Blueprint{}, err
	}
	return p, nil
}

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
