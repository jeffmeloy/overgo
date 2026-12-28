package trainingdata

import (
	"errors"
	"fmt"
	"slices"
)

// ConversationWindows holds variable length host batches. Positions count
// source records consumed (including skips) after each completed update.
type ConversationWindows struct {
	Tokens                 [][]int
	Trained                [][]bool
	Positions              []uint64
	TooLong                int
	Records, Used, Targets uint64
}

// PackConversations reads whole encoded records in order. An epoch ends
// its last batch even when another copy of the first record would fit.
// A full window needs no separator at its right edge. No padding is scored.
func PackConversations(documents [][]int, flags [][]bool, end, limit, updates int, start uint64) (ConversationWindows, error) {
	var out ConversationWindows
	if len(documents) == 0 || len(flags) != len(documents) || limit < 2 || updates < 1 || end < 0 {
		return out, errors.New("training data: invalid conversation window geometry")
	}
	capacity := 0
	for i, doc := range documents {
		if len(doc) != len(flags[i]) {
			return out, fmt.Errorf("training data: record %d mask length differs", i)
		}
		if len(doc) > limit {
			out.TooLong++
			continue
		}
		capacity = min(limit, capacity+len(doc)+1)
		if len(doc) < 2 || !slices.Contains(flags[i][1:], true) {
			return out, fmt.Errorf("training data: record %d has no target", i)
		}
	}
	if out.TooLong == len(documents) {
		return out, errors.New("training data: no conversation fits the window")
	}
	count := uint64(len(documents))
	pos := start
	out.Tokens = make([][]int, updates)
	out.Trained = make([][]bool, updates)
	out.Positions = make([]uint64, updates)
	for step := range updates {
		tokens := make([]int, 0, capacity)
		mask := make([]bool, 0, capacity)
		for len(tokens) < limit {
			i := pos % count
			doc := documents[i]
			if len(doc) <= limit {
				if len(tokens)+len(doc) > limit {
					break
				}
				first := len(tokens)
				tokens = append(tokens, doc...)
				mask = append(mask, flags[i]...)
				// The previous conversation must never predict the next opening.
				mask[first] = false
				if len(tokens) < limit {
					tokens = append(tokens, end)
					mask = append(mask, !slices.Contains(flags[i], false))
				}
				out.Records++
			}
			pos++
			if pos == 0 {
				return ConversationWindows{}, errors.New("training data: conversation position overflow")
			}
			if pos%count == 0 && len(tokens) > 0 {
				break
			}
		}
		out.Tokens[step], out.Trained[step], out.Positions[step] = tokens, mask, pos
		out.Used += uint64(len(tokens))
		for _, learn := range mask {
			if learn {
				out.Targets++
			}
		}
	}
	return out, nil
}
