package bookstudio

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"sort"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/recipecontract"
	"overgo/internal/speechactivity"
)

// A label is local to one analysis. Neither a recognizer's speaker token
// nor the default presenter is a casting decision.
type suggestedTurn struct {
	From  int    `json:"from"`
	To    int    `json:"to"`
	Label string `json:"label"`
}

type turnSuggestions struct {
	Revision int             `json:"revision"`
	Turns    []suggestedTurn `json:"turns"`
}

// Read only on request. Rechecking for new analyses never edits the film.
func (st *Studio) suggestTurns(ctx context.Context, f *Film) (turnSuggestions, error) {
	out := turnSuggestions{Revision: f.Revision}
	if f.Soundtrack == nil {
		return out, errors.New("choose a recording first")
	}
	rate := f.Soundtrack.Rate
	mix := f.Soundtrack.Mix
	voice := 0
	// A single native recording can become several working WAVs. Its analysis
	// is on the native sample clock, while each WAV starts again at zero.
	read := func(file artifact.ID, origin, end, hz int) ([]suggestedTurn, error) {
		samples := ((end-origin)*hz + rate/2) / rate
		runs, activity, err := speechactivity.SavedAnalysis(ctx, st.Store, file, samples)
		if err != nil {
			return nil, err
		}
		at := func(sample uint64) int { return min(end, max(0, origin+(int(sample)*rate+hz/2)/hz)) }
		var voices []suggestedTurn
		for _, turns := range runs {
			voices = append(voices, anonymousTurns(turns, samples, at, &voice)...)
		}
		if len(voices) == 0 {
			for _, seg := range activity {
				if seg.Span.End <= uint64(samples) {
					voices = append(voices, suggestedTurn{at(seg.Span.Start), at(seg.Span.End), "Unknown voice"})
				}
			}
		}
		return voices, nil
	}
	for i := 0; i < len(mix); i++ {
		piece := mix[i]
		var voices []suggestedTurn
		var err error
		if piece.Native.Valid() && (i == 0 || mix[i-1].Native != piece.Native || mix[i-1].SourceStart != piece.SourceStart) {
			last := i
			for last+1 < len(mix) && mix[last+1].Native == piece.Native && mix[last+1].SourceStart == piece.SourceStart {
				last++
			}
			voices, err = read(piece.Native, piece.SourceStart, mix[last].To, piece.SourceRate)
			if err != nil {
				return out, err
			}
			if len(voices) > 0 {
				i = last
			}
		}
		if len(voices) == 0 {
			voices, err = read(piece.File, piece.From, piece.To, rate)
			if err != nil {
				return out, err
			}
		}
		// Different analyses are alternatives, not simultaneous performers.
		slices.SortFunc(voices, func(a, b suggestedTurn) int {
			return cmp.Or(cmp.Compare(a.From, b.From), cmp.Compare(a.To, b.To), strings.Compare(a.Label, b.Label))
		})
		for _, turn := range slices.Compact(voices) {
			ranges := f.Production.Ranges
			start := sort.Search(len(ranges), func(i int) bool { return ranges[i].To > turn.From })
			for _, saved := range ranges[start:] {
				if saved.From >= turn.To {
					break
				}
				if turn.From < saved.From {
					out.Turns = append(out.Turns, suggestedTurn{turn.From, saved.From, turn.Label})
				}
				turn.From = saved.To
			}
			if turn.From < turn.To {
				out.Turns = append(out.Turns, turn)
			}
		}
	}
	return out, nil
}

// Divide a podcast into single and overlapping voices at every change of
// speaker. Count active intervals so a speaker overlapping itself stays one.
func anonymousTurns(turns []recipecontract.SpeechTurn, samples int, at func(uint64) int, voice *int) []suggestedTurn {
	type event struct{ at, voice, delta int }
	var events []event
	ids := map[string]int{}
	for _, t := range turns {
		if t.Span.End > uint64(samples) {
			continue
		}
		if ids[t.Speaker] == 0 {
			*voice++
			ids[t.Speaker] = *voice
		}
		id := ids[t.Speaker]
		events = append(events, event{at(t.Span.Start), id, 1}, event{at(t.Span.End), id, -1})
	}
	slices.SortFunc(events, func(a, b event) int { return cmp.Compare(a.at, b.at) })
	var result []suggestedTurn
	active := map[int]int{}
	start := 0
	for _, e := range events {
		if start < e.at && len(active) > 0 {
			var labels []string
			for _, id := range slices.Sorted(maps.Keys(active)) {
				labels = append(labels, fmt.Sprintf("Voice %d", id))
			}
			label := strings.Join(labels, " + ")
			if len(labels) > 1 {
				label = "Overlap · " + label
			}
			if n := len(result); n > 0 && result[n-1].To == start && result[n-1].Label == label {
				result[n-1].To = e.at
			} else {
				result = append(result, suggestedTurn{start, e.at, label})
			}
		}
		start = e.at
		active[e.voice] += e.delta
		if active[e.voice] == 0 {
			delete(active, e.voice)
		}
	}
	return result
}
