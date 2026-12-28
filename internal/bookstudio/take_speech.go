package bookstudio

import (
	"cmp"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/recipecontract"
	"overgo/internal/speechactivity"
)

// TakeSpeech describes the raw take, before narration is mixed in. A nil
// Activity means no detector read it. An empty, non-nil slice means quiet.
// Word times, if available, are on the same sample clock as Activity.
type TakeSpeech struct {
	Events   speechactivity.EventSegments
	Text     string
	Words    []recipecontract.AlignedText
	Activity []recipecontract.SampleSpan
	Samples  uint64
}

// SpeechComparison keeps the word accounting used by the recognizer
// controls. Matches maps each normalized script word to a heard word, or
// -1 for an omission or substitution. No timing participates in matching.
type SpeechComparison struct {
	Matches              []int
	Inserted             []string
	Deleted, Substituted int
	Found                []Finding
}

// Compare compares all lines together, so a word in a later line cannot
// be charged as an insertion into the first. Repeated words consume separate
// occurrences. Prefer substitutions to a deletion and an insertion on ties.
func (s TakeSpeech) Compare(lines []string) SpeechComparison {
	var result SpeechComparison
	report := func(code, detail string) {
		result.Found = append(result.Found, Finding{Code: code, Detail: detail, Fix: "Listen to the original take before choosing it."})
	}
	want, got := comparable(strings.Join(lines, " "), s.Text)
	expected, heard := strings.Fields(want), strings.Fields(got)
	if !result.align(expected, heard) {
		report("sound_unknown", "The transcript is too long to compare with the script")
		return result
	}
	valid := func(span recipecontract.SampleSpan) bool { return span.Start < span.End && span.End <= s.Samples }
	var timed []string
	for _, w := range s.Words {
		if !valid(w.Span) || strings.TrimSpace(w.Text) == "" {
			report("sound_unknown", "The word times do not fit this take")
			return result
		}
		timed = append(timed, w.Text)
	}
	if len(timed) > 0 && strings.Join(timed, " ") != strings.Join(strings.Fields(s.Text), " ") {
		report("sound_unknown", "The timed words differ from the transcript")
		return result
	}
	// A speaker overlap is one stretch of speech. A pause at a word
	// boundary is not a second occurrence of the adjoining word.
	spans := slices.Clone(s.Activity)
	slices.SortFunc(spans, func(a, b recipecontract.SampleSpan) int { return cmp.Compare(a.Start, b.Start) })
	merged := spans[:0]
	for _, span := range spans {
		if !valid(span) {
			report("sound_unknown", "The speech intervals do not fit this take")
			return result
		}
		if n := len(merged); n > 0 && span.Start < merged[n-1].End {
			merged[n-1].End = max(merged[n-1].End, span.End)
		} else {
			merged = append(merged, span)
		}
	}
	switch {
	case s.Activity != nil && len(merged) == 0 && len(heard) > 0:
		report("sound_unknown", "The recognizer returned words where no speech was detected")
	case len(expected) == 0 && (len(merged) > 0 || len(heard) > 0):
		report("unexpected_speech", fmt.Sprintf("No dialogue was requested. Detected speech intervals: %d. Heard: %q", len(merged), s.Text))
	case len(heard) == 0 && (s.Activity == nil || len(merged) > 0):
		report("sound_unknown", "No words could be read and silence was not established")
	case len(expected) > 0 && len(heard) == 0:
		report("missing_speech", "No speech was detected for the scripted dialogue")
	default:
		if len(result.Inserted) != 0 {
			report("extra_words", fmt.Sprintf("The recognizer heard extra words: %q", strings.Join(result.Inserted, " ")))
		}
		if len(s.Words) == 0 {
			return result
		}
		for _, span := range merged {
			if !slices.ContainsFunc(s.Words, func(w recipecontract.AlignedText) bool {
				return w.Span.Start < span.End && span.Start < w.Span.End
			}) {
				report("unexpected_speech", fmt.Sprintf("Speech at samples %d to %d falls outside all the heard words", span.Start, span.End))
			}
		}
	}
	return result
}

func (c *SpeechComparison) align(a, b []string) bool {
	// Retain just a direction per cell for the traceback. The script and
	// server reply are external, so bound that table by one document.
	if len(a) > 0 && len(b) > artifact.MaxContentBytes/len(a) {
		return false
	}
	moves := make([]byte, len(a)*len(b))
	c.Matches = make([]int, len(a))
	row := make([]int, len(a)+1)
	for i := range row {
		row[i] = i
	}
	for j, word := range b {
		diagonal := row[0]
		row[0]++
		for i, want := range a {
			cost, move := diagonal, byte('=')
			if want != word {
				cost, move = diagonal+1, 's'
				if row[i]+1 < cost {
					cost, move = row[i]+1, 'd'
				}
				if row[i+1]+1 < cost {
					cost, move = row[i+1]+1, 'i'
				}
			}
			moves[j*len(a)+i] = move
			diagonal, row[i+1] = row[i+1], cost
		}
	}
	for i, j := len(a), len(b); i > 0 || j > 0; {
		var move byte
		if i > 0 && j > 0 {
			move = moves[(j-1)*len(a)+i-1]
		}
		switch {
		case i == 0 || move == 'i':
			j--
			c.Inserted = append(c.Inserted, b[j])
		case j == 0 || move == 'd':
			i--
			c.Matches[i] = -1
			c.Deleted++
		default:
			i--
			j--
			c.Matches[i] = j
			if move == 's' {
				c.Matches[i] = -1
				c.Substituted++
			}
		}
	}
	slices.Reverse(c.Inserted)
	return true
}
