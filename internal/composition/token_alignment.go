package composition

import (
	"errors"
	"fmt"
	"strings"
)

// TokenAlignment pairs donor and native positions that have read the same byte prefix.
// Content marks pairs wholly inside the user's prompt on both sides.
type TokenAlignment struct {
	Pairs    [][2]int `json:"pairs"`
	Content  []bool   `json:"content"`
	Excluded []string `json:"excluded,omitempty"`
}

// AlignTokens compares endpoints recovered from each tokenizer, never token numbers across vocabularies.
func AlignTokens(prompt, text, witness string, donor, native []int) (TokenAlignment, error) {
	start, end, err := promptSpan(text, witness, prompt)
	if err != nil {
		return TokenAlignment{}, err
	}
	for _, ends := range [][]int{native, donor} {
		if len(ends) == 0 {
			return TokenAlignment{}, errors.New("composition: missing token positions")
		}
		last := 0
		for _, at := range ends {
			if at <= last || at > len(text) {
				return TokenAlignment{}, fmt.Errorf("composition: invalid token end at byte %d", at)
			}
			last = at
		}
	}
	var binding TokenAlignment
	paired := map[string][]int{}
	for d, n := 0, 0; d < len(donor) || n < len(native); {
		switch {
		case n == len(native) || d < len(donor) && donor[d] < native[n]:
			paired["donor"] = append(paired["donor"], d)
			d++
		case d == len(donor) || native[n] < donor[d]:
			paired["native"] = append(paired["native"], n)
			n++
		default:
			began := 0
			if n > 0 && d > 0 {
				began = min(native[n-1], donor[d-1])
			}
			binding.Pairs = append(binding.Pairs, [2]int{d, n})
			binding.Content = append(binding.Content, began >= start && native[n] <= end)
			d, n = d+1, n+1
		}
	}
	for _, side := range []string{"donor", "native"} {
		if len(paired[side]) > 0 {
			binding.Excluded = append(binding.Excluded, fmt.Sprintf("%s positions %v pair with nothing", side, paired[side]))
		}
	}
	return binding, nil
}

// promptSpan is where text holds the prompt: the one way to take a stretch out of text that leaves witness, the text
// the same template renders for an empty prompt, and leaves exactly the prompt as the template renders it, its
// surrounding whitespace trimmed (MOSS's template trims a message's content). A text that leaves witness more than one
// way with a stretch that is not empty places the prompt ambiguously.
func promptSpan(text, witness, prompt string) (int, int, error) {
	if len(text) < len(witness) {
		return 0, 0, errors.New("the request is shorter than its template's empty rendering")
	}
	cut := len(text) - len(witness)
	var starts []int
	for start := 0; start+cut <= len(text); start++ {
		if text[:start] == witness[:start] && text[start+cut:] == witness[start:] {
			starts = append(starts, start)
		}
	}
	switch {
	case len(starts) == 0:
		return 0, 0, errors.New("the request is not its template's empty rendering with the prompt in it")
	case cut == 0:
		if strings.TrimSpace(prompt) != "" {
			return 0, 0, errors.New("composition: template discarded the prompt")
		}
		return starts[0], starts[0], nil
	case len(starts) > 1:
		return 0, 0, fmt.Errorf("the prompt fits the template at %d places", len(starts))
	case text[starts[0]:starts[0]+cut] != strings.TrimSpace(prompt):
		return 0, 0, fmt.Errorf("the template rendered the prompt as %q", text[starts[0]:starts[0]+cut])
	}
	return starts[0], starts[0] + cut, nil
}
