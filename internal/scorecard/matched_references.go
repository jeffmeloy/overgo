package scorecard

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
)

// MatchedComparison is a reference binary's comparison with the native path on the same requests: the samples each
// side took of every measure, and what they were taken on. A reference that carries one is judged by these samples
// alone, never by a reading of the record's, which answers another request.
//
// A measure is frozen once every reading that proves it is at least as good as every one of the reference's. The
// reference stays in the document and is shown, and the measure owes it no further run of the reference binary: its
// later readings are held to the reference's kept samples by the same test that froze it, and to its own readings at
// the freeze (Prior). Readings that overlap the reference's prove nothing either way and stay owed, as a loss does.
// Nothing but samples freezes a measure: a level somebody accepted has no reference samples to rank against.
//
// The readings are few, so the tests assume no shape of them. Three timings beside three say at one chance in twenty
// that the newer are worse only when every one is worse than every one before, and a single timing beside a single
// one says nothing a count of them could: with nothing changed it is behind every other time. So what a session
// yields once, its first result and its peaks of memory, is read from repeated sessions, four beside four at one
// chance in seventy, and a reading taken once is held as strictly as it reads (SQA-994). A count of fixed requests
// (counted) is not such a sample: one reading of it worse than every reading it froze on is a fall (SQA-983).
type MatchedComparison struct {
	Bound MatchedBinding `json:"bound"`
	// Unsupported is the reference's own refusal to start the request. It ran none of it, so nothing is matched and
	// nothing owed.
	Unsupported string           `json:"unsupported,omitzero"`
	Measures    []MatchedMeasure `json:"measures,omitempty"`
	// stale says the evidence was taken on another reference binary or driver than the document pins.
	stale string
}

// MatchedBinding names what a comparison was measured on, each by a digest or an identity: the exact requests, the
// model's files, the environment both sides ran in, the reference binary, the outputs of both sides, the scored
// artifacts its quality was read from, and the live proof that the native path served them.
type MatchedBinding struct {
	Request     string `json:"request"`
	Model       string `json:"model"`
	Environment string `json:"environment"`
	Binary      string `json:"binary"`
	Outputs     string `json:"outputs"`
	Scores      string `json:"scores"`
	Proof       string `json:"proof"`
}

// MatchedMeasure is one measure's samples on both sides. Start says what a load or a first result started from: a
// started process whose files the page cache still held is no load from dropped files, and a ready server asked its
// first request is no process start, whose startup both sides would have to read by one clock.
type MatchedMeasure struct {
	Name      string              `json:"name"`
	Start     string              `json:"start,omitzero"`
	Unit      string              `json:"unit"`
	Direction runrecord.Direction `json:"direction"`
	Native    []float64           `json:"native"`
	Reference []float64           `json:"reference"`
	// Prior holds the native readings the measure is held to, once newer ones stand in Native: the ones that froze
	// it, or later ones that beat those outright. The refresh that replaces Native writes it.
	Prior []float64 `json:"prior,omitempty"`
	// Accepted is the reason on record for a debt the measure keeps (Unanswered). It freezes nothing.
	Accepted *Acceptance `json:"accepted,omitempty"`
}

// Acceptance answers for one debt of a matched measure: the debt as Owed words it, and why it is left standing, what
// closing it would cost or what it was traded for. The measure stays owed and is shown owed, with the reason beside it.
type Acceptance struct {
	Owed string `json:"owed"`
	Why  string `json:"why"`
}

// The measures a matched comparison may hold, and the starts a load or first result names.
var (
	matchedMeasures = []string{"quality", "load", "first result", "warm", "host memory", "card memory", "failures", "save"}
	matchedStarts   = []string{"process", "ready", string(runrecord.LoadStartDropped)}
	// counted are the measures that count fixed requests, with no timing noise of their own.
	counted = []string{"quality", "failures"}
)

// inFull writes readings as they were measured, a large one in full.
func inFull(readings []float64) string {
	written := make([]string, len(readings))
	for i, reading := range readings {
		written[i] = strconv.FormatFloat(reading, 'f', -1, 64)
	}
	return "[" + strings.Join(written, " ") + "]"
}

// Label names the measure with the start a load or first result was taken from.
func (m MatchedMeasure) Label() string {
	if m.Start != "" {
		return m.Name + " from a " + m.Start + " start"
	}
	return m.Name
}

// ranks says whether every one of samples is at least as good as every one of bars (holds), or every one worse
// (loses). Overlapping samples are neither.
func ranks(direction runrecord.Direction, samples, bars []float64) (holds, loses bool) {
	holds, loses = true, true
	for _, sample := range samples {
		for _, bar := range bars {
			if worse(direction, sample, bar, 0) {
				holds = false
			} else {
				loses = false
			}
		}
	}
	return holds, loses
}

// Owed says why the measure still owes its reference, or itself, and nothing when it is frozen and holds. Whatever
// refreshes a comparison from newer draws asks it of the entry it replaces, to keep the readings a measure froze on.
func (m MatchedMeasure) Owed() string {
	proof := m.Native
	if len(m.Prior) > 0 {
		proof = m.Prior
	}
	if len(proof) == 0 || len(m.Reference) == 0 {
		return "no reading of the reference stands beside it"
	}
	switch holds, loses := ranks(m.Direction, proof, m.Reference); {
	case loses:
		return "every reading is worse than the reference's"
	case !holds:
		return "its readings overlap the reference's"
	}
	if len(m.Prior) == 0 {
		return ""
	}
	if _, loses := ranks(m.Direction, m.Native, m.Prior); loses {
		return "every reading is worse than its own when its reference was frozen"
	}
	if slices.Contains(counted, m.Name) && slices.ContainsFunc(m.Native, func(reading float64) bool {
		_, loses := ranks(m.Direction, []float64{reading}, m.Prior)
		return loses
	}) {
		return "a newer count is worse than every one it froze on"
	}
	if holds, _ := ranks(m.Direction, m.Native, m.Reference); !holds {
		return "its newer readings no longer clear the reference's"
	}
	return ""
}

// Unanswered says what the measure owes that no reason on record answers, and nothing for a measure that is frozen
// and holds. A reason answers the one debt it names: a measure that came to owe something else, an overlap that
// became a loss, answers for itself again, and so does a frozen one still carrying a reason. No reason answers for a
// side with no reading.
func (m MatchedMeasure) Unanswered() string {
	owed, reason := m.Owed(), m.Accepted
	switch {
	case owed == "" && reason != nil:
		return "it carries a reason for a debt it no longer has: " + reason.Owed
	case owed == "" || len(m.Native) > 0 && len(m.Reference) > 0 && reason != nil && reason.Owed == owed && strings.TrimSpace(reason.Why) != "":
		return ""
	}
	return owed
}

// validate holds a matched comparison to a whole binding and to measures the scorecard knows, each once, and says
// whether its evidence stands on the reference binary and driver the document pins.
func (c *MatchedComparison) validate(ref WorkflowReference, server *serverReference) error {
	b := c.Bound
	for _, bound := range []string{b.Request, b.Model, b.Environment, b.Binary, b.Outputs, b.Scores, b.Proof} {
		if strings.TrimSpace(bound) == "" {
			return fmt.Errorf("scorecard: matched comparison for %q %s binds nothing for a part of what it measured", ref.Model, ref.Variant)
		}
	}
	if (c.Unsupported == "") == (len(c.Measures) == 0) {
		return fmt.Errorf("scorecard: matched comparison for %q %s holds measures of a request the reference refused, or none", ref.Model, ref.Variant)
	}
	var seen []string
	for _, m := range c.Measures {
		started := m.Name == "load" || m.Name == "first result"
		if !slices.Contains(matchedMeasures, m.Name) || slices.Contains(seen, m.Label()) || strings.TrimSpace(m.Unit) == "" ||
			m.Direction != runrecord.DirectionMinimize && m.Direction != runrecord.DirectionMaximize ||
			started != slices.Contains(matchedStarts, m.Start) || !started && m.Start != "" {
			return fmt.Errorf("scorecard: matched measure %q for %q %s is unknown, repeated or incomplete", m.Label(), ref.Model, ref.Variant)
		}
		seen = append(seen, m.Label())
	}
	if server == nil || b.Binary != server.Image || ref.Driver != server.Driver {
		c.stale = "its evidence was taken on another reference binary or driver than the one pinned"
	}
	return nil
}

// matchedGaps files a gap for each measure of the comparison that is not frozen, or whose newer readings fell below
// its own frozen ones or back into the reference's. A frozen measure that holds files none: its reference is kept
// and no longer owed.
func (ref WorkflowReference) matchedGaps() []Gap {
	var gaps []Gap
	for _, m := range ref.Matched.Measures {
		why := ref.Matched.stale
		if why == "" {
			why = m.Owed()
		}
		if why == "" {
			continue
		}
		var target float64
		if len(m.Reference) > 0 {
			target = slices.Min(m.Reference)
			if m.Direction == runrecord.DirectionMaximize {
				target = slices.Max(m.Reference)
			}
		}
		gaps = append(gaps, Gap{
			Key:    ref.key(m.Label()),
			Kind:   metric.Reference,
			Target: target,
			Title:  fmt.Sprintf("Match %s %s on %s (%s)", ref.Reference, m.Label(), ref.Model, ref.Variant),
			Detail: fmt.Sprintf("- %s %s (%s): %s against %s's %s %s: %s%s\n", ref.Model, m.Label(), ref.Variant, inFull(m.Native), ref.Reference, inFull(m.Reference), m.Unit, why, m.onRecord()),
		})
	}
	return gaps
}

// onRecord is the reason an owed measure is shown with, where one answers its debt.
func (m MatchedMeasure) onRecord() string {
	if m.Accepted == nil || m.Unanswered() != "" {
		return ""
	}
	return " (on record: " + m.Accepted.Why + ")"
}

// matchedNote is the scorecard's line of a matched comparison: the reference it keeps, the measures frozen against
// it and the ones still owed.
func (ref WorkflowReference) matchedNote() string {
	if ref.Matched.Unsupported != "" {
		return fmt.Sprintf("- %s (%s): %s refused the request (%s), so nothing is matched and no parity is read from it.\n", ref.Model, ref.Variant, ref.Reference, ref.Matched.Unsupported)
	}
	owed := map[string]bool{}
	for _, gap := range ref.matchedGaps() {
		owed[gap.Key] = true
	}
	var frozen, open []string
	for _, m := range ref.Matched.Measures {
		if owed[ref.key(m.Label())] {
			open = append(open, m.Label()+m.onRecord())
		} else {
			frozen = append(frozen, fmt.Sprintf("%s (%s against %s %s)", m.Label(), inFull(m.Native), inFull(m.Reference), m.Unit))
		}
	}
	line := fmt.Sprintf("- %s (%s): %s is kept as measured (proof %s).", ref.Model, ref.Variant, ref.Reference, ref.Matched.Bound.Proof)
	if len(frozen) > 0 {
		line += " Frozen, and held to their own last readings: " + strings.Join(frozen, "; ") + "."
	}
	if len(open) > 0 {
		line += " Still owed: " + strings.Join(open, ", ") + "."
	}
	return line + "\n"
}
