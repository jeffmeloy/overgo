package bookstudio

import (
	"errors"
	"strconv"
	"strings"
)

// IDs belong to one script. Only use a measured offscreen voice when the
// writer has the same description and sample, without a preset override.
type recordedVoice struct {
	Profile string `json:"profile"`
	Sample  string `json:"sample"`
	Rate    limit  `json:"rate"`
}

func (s *Script) speakingRate(voice string) float64 {
	now := limitsNow()
	if voice == "" {
		return now.SpokenWordsPerSecond.Value
	}
	if s == nil {
		return now.NarratedWordsPerSecond.Value
	}
	v := s.voice(voice)
	if v == nil || v.Preset != "" {
		return now.NarratedWordsPerSecond.Value
	}
	for _, known := range now.RecordedVoices {
		if v.Profile == known.Profile && v.Sample == known.Sample {
			return known.Rate.Value
		}
	}
	return now.NarratedWordsPerSecond.Value
}

// timeLines follows the mixer: quiet before each recording, then one
// tail after the last. Speech drawn in the picture shares one lead-in.
func (s *Script) timeLines(shot *Shot) (seconds float64, spoken, narrated int) {
	now := limitsNow()
	for _, b := range shot.Beats {
		if b.Line == "" {
			continue
		}
		words := spokenWords(strings.Fields(b.Line))
		if b.narrated() {
			narrated += words
			seconds += now.SecondsBeforeLine.Value
		} else {
			spoken += words
		}
		seconds += float64(words) / s.speakingRate(b.Voice)
	}
	if spoken+narrated > 0 {
		if narrated == 0 {
			seconds += now.SecondsBeforeLine.Value
		}
		seconds += now.SecondsAfterLines.Value
	}
	return max(seconds, shot.Seconds), spoken, narrated
}

// numberWords counts English cardinals, with a scale word for every
// nonzero group above the units (thousand, million, ...).
func numberWords(n int) int {
	words := 0
	for scale := 0; n > 0; n, scale = n/1000, 1 {
		group := n % 1000
		if group == 0 {
			continue
		}
		words += scale
		if group >= 100 {
			words += 2
		}
		if rest := group % 100; rest > 0 {
			words++
			if rest > 20 && rest%10 != 0 {
				words++
			}
		}
	}
	return max(1, words)
}

// wordCost counts "2:23 AM" as "two twenty three A M" and keeps it
// together when a long line is divided. The original words go to the actor.
func wordCost(words []string) (cost, width int) {
	token := strings.Trim(words[0], ".,!?;()[]\"“”'‘’")
	if token == "" || token[0] < '0' || token[0] > '9' {
		return 1, 1
	}
	width = 1
	if len(words) > 1 {
		switch strings.ToUpper(strings.TrimRight(words[1], ".,!?;")) {
		case "AM", "PM", "A.M", "P.M":
			cost, width = 2, 2
		}
	}
	if hour, minute, clock := strings.Cut(token, ":"); clock {
		h, e1 := strconv.Atoi(hour)
		m, e2 := strconv.Atoi(minute)
		if e1 != nil || e2 != nil || h >= 24 || len(minute) != 2 || m < 0 || m >= 60 {
			return 1, 1
		}
		cost += numberWords(h)
		if m > 0 {
			cost += numberWords(m)
			if m < 10 { // "oh five"
				cost++
			}
		}
		return cost, width
	}
	digits, rest, compound := strings.Cut(token, "-")
	for _, suffix := range []string{"st", "nd", "rd", "th"} {
		if before, ok := strings.CutSuffix(digits, suffix); ok {
			digits = before
			break
		}
	}
	// An ordinary word can start with a digit, as in "3D". Only a
	// complete integer (possibly with a known suffix) gets expanded.
	n, err := strconv.Atoi(strings.ReplaceAll(digits, ",", ""))
	if errors.Is(err, strconv.ErrSyntax) || errors.Is(err, strconv.ErrRange) {
		return 1, 1
	}
	if compound && rest != "" {
		cost++
	}
	return cost + numberWords(n), width
}

func spokenWords(words []string) int {
	n := 0
	for len(words) > 0 {
		cost, width := wordCost(words)
		n += cost
		words = words[width:]
	}
	return n
}
