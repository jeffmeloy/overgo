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
// one says nothing a count of them could. A count of fixed requests (counted) is not such a sample: one reading of it
// worse than every reading it froze on is a fall (SQA-983).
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

func (m MatchedMeasure) label() string {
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
	if _, loses := ranks(m.Direction, m.Native, m.Prior); loses && !m.keepsItsMargin() {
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

// keepsItsMargin says a timing or a size read once, against the one reading it froze on, still stands nearer that
// reading than any of the reference's: it gave back less than it keeps. One reading against one falls behind by turns
// with nothing changed, and nothing in two readings says how far that goes: the same commit's Klein drew 7681 and then
// 7723 MiB of card, and the Z-Image it holds to 7 GiB 6596 and then 6598. So a fall is owed where it is most of the way
// back to the reference, as the 3828 MiB a resident prompt encoder would add to Z-Image's 9374 against 13744 is, and
// until then the reference's own readings hold the measure. A count has no such noise and is held to every reading.
func (m MatchedMeasure) keepsItsMargin() bool {
	if len(m.Native) != 1 || len(m.Prior) != 1 || slices.Contains(counted, m.Name) {
		return false
	}
	back, _ := m.Direction.Advantage(m.Prior[0], m.Native[0])
	return !slices.ContainsFunc(m.Reference, func(reference float64) bool {
		keeps, _ := m.Direction.Advantage(m.Native[0], reference)
		return keeps <= back
	})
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
		if !slices.Contains(matchedMeasures, m.Name) || slices.Contains(seen, m.label()) || strings.TrimSpace(m.Unit) == "" ||
			m.Direction != runrecord.DirectionMinimize && m.Direction != runrecord.DirectionMaximize ||
			started != slices.Contains(matchedStarts, m.Start) || !started && m.Start != "" {
			return fmt.Errorf("scorecard: matched measure %q for %q %s is unknown, repeated or incomplete", m.label(), ref.Model, ref.Variant)
		}
		seen = append(seen, m.label())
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
			Key:    ref.key(m.label()),
			Kind:   metric.Reference,
			Target: target,
			Title:  fmt.Sprintf("Match %s %s on %s (%s)", ref.Reference, m.label(), ref.Model, ref.Variant),
			Detail: fmt.Sprintf("- %s %s (%s): %s against %s's %s %s: %s\n", ref.Model, m.label(), ref.Variant, inFull(m.Native), ref.Reference, inFull(m.Reference), m.Unit, why),
		})
	}
	return gaps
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
		if owed[ref.key(m.label())] {
			open = append(open, m.label())
		} else {
			frozen = append(frozen, fmt.Sprintf("%s (%s against %s %s)", m.label(), inFull(m.Native), inFull(m.Reference), m.Unit))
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
