package server

import (
	"context"
	"net/http"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/overgodb"
)

// ScorecardRow is one activated model and task on the user scorecard, its
// cells in the order a user meets them, and a chat model's first output at
// each longer prompt it was timed at, shortest first.
type ScorecardRow struct {
	Model   artifact.ID     `json:"model"`
	Name    string          `json:"name"`
	Task    string          `json:"task"`
	Recipe  artifact.ID     `json:"recipe,omitzero"`
	Cells   []ScorecardCell `json:"cells"`
	Lengths []ScorecardCell `json:"lengths,omitempty"`
}

// ScorecardCell is one metric's measured value with its unit, what it
// measures and the record it came from, or the reason no record measures it.
// A held-out quality also names the metric it measures and the direction it
// improves in ("maximize" or "minimize"), and a trained model's carries its
// base model's value on the same contract. A longer prompt's first output
// names the prompt's tokens.
type ScorecardCell struct {
	Metric    string      `json:"metric"`
	Value     float64     `json:"value"`
	Unit      string      `json:"unit,omitzero"`
	Label     string      `json:"label,omitzero"`
	Source    artifact.ID `json:"source,omitzero"`
	Reason    string      `json:"reason,omitzero"`
	Measure   string      `json:"measure,omitzero"`
	Direction string      `json:"direction,omitzero"`
	Base      *float64    `json:"base,omitempty"`
	Prompt    int         `json:"prompt,omitzero"`
}

// ScorecardReader reads the user scorecard from the store, writing nothing: what it hashes it adds to the memo, which the
// handler keeps.
type ScorecardReader func(context.Context, *overgodb.Store, *discovery.Memo) ([]ScorecardRow, error)

// ScorecardMove is one thing that moved between the two newest published
// scorecards: a row that came or went, or one of its cells that got better or
// worse, changed where its metric names no direction, gained or lost its
// measure, or has no comparison because the two measured it differently. A
// longer prompt's first output names the prompt's tokens.
type ScorecardMove struct {
	Name   string  `json:"name"`
	Task   string  `json:"task"`
	Kind   string  `json:"kind"`
	Metric string  `json:"metric,omitzero"`
	Before float64 `json:"before"`
	After  float64 `json:"after"`
	Unit   string  `json:"unit,omitzero"`
	Reason string  `json:"reason,omitzero"`
	Prompt int     `json:"prompt,omitzero"`
}

// ScorecardHistory is what moved from the previous published scorecard to
// the newest, with the commits each measured. Unavailable says why the two
// could not be compared when they could not; the scorecard itself still
// answers.
type ScorecardHistory struct {
	Previous    string          `json:"previous,omitzero"`
	Current     string          `json:"current,omitzero"`
	Moves       []ScorecardMove `json:"moves"`
	Unavailable string          `json:"unavailable,omitzero"`
}

// ScorecardHistoryReader reads what moved between the two newest published
// scorecards, as the store the handler holds judges their readings; nil until
// two are published. It opens no store of its own.
type ScorecardHistoryReader func(context.Context, *overgodb.Store) (*ScorecardHistory, error)

// scorecardResponse is the scorecard as the Library tab reads it, with what
// moved since the previous published one when there is one.
type scorecardResponse struct {
	Rows    []ScorecardRow    `json:"rows"`
	History *ScorecardHistory `json:"history,omitempty"`
}

// scorecardView answers GET /scorecard with the user scorecard read from the
// store.
func (h *Handler) scorecardView(response http.ResponseWriter, request *http.Request) {
	if h.config.Scorecard == nil {
		writeError(response, http.StatusNotFound, "not_found", "the scorecard needs the launcher's scorecard reader")
		return
	}
	if h.repository == nil {
		writeError(response, http.StatusServiceUnavailable, "repository_unavailable", "the scorecard reads the OvergoDB store, and this server has none")
		return
	}
	rows, err := h.config.Scorecard(request.Context(), h.repository, h.catalogMemo)
	h.keepMemo()
	if err != nil {
		writeError(response, http.StatusInternalServerError, "scorecard_unreadable", err.Error())
		return
	}
	answer := scorecardResponse{Rows: append([]ScorecardRow{}, rows...)}
	if h.config.ScorecardHistory != nil {
		// A published record that cannot be read costs the history its answer, never the scorecard its rows.
		if answer.History, err = h.config.ScorecardHistory(request.Context(), h.repository); err != nil {
			answer.History = &ScorecardHistory{Moves: []ScorecardMove{}, Unavailable: err.Error()}
		}
	}
	writeJSON(response, http.StatusOK, answer)
}
