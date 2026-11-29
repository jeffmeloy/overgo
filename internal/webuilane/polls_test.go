package webuilane

import "testing"

// ownIntervals are the things the page still does on an interval, with why each can be told by no event of the
// server's: every other is heard on the event stream.
var ownIntervals = map[string]struct {
	count int
	why   string
}{
	"model_picker.js": {1, "the loading control counts the seconds a model has been loading, a clock no event carries"},
	"offline.js":      {1, "the offline probe asks a server that answers nothing whether it has come back, when no stream is there to hear"},
	"mod/runtime.js":  {1, "the Runtime tab's monitor reads the card's load, temperature and power, which change continuously and are sampled, while the tab shows"},
}

// TestThePagePollsNothingItsStreamTells holds the page to hearing what the server can say (page-speed/events): no
// script asks on an interval for what the event stream tells, the few intervals named here with their reason apart.
// The status line had asked every ten seconds whether the server, its model or its memory had changed, and the
// Requests tab every two seconds whether the log had: the second follows the log's own changes, said on the stream,
// and the first the stream's coming up, going idle and going down and the sessions it tells (page-speed/status-events).
// The status line's interval had stayed a while after the Requests tab's went: eight browser tests leaned on the ten
// seconds of patience it gave every wait, until the wait counted a frame, a played sound and a worklet as work.
func TestThePagePollsNothingItsStreamTells(t *testing.T) {
	t.Parallel()
	for name, source := range clientJavaScript(t) {
		counted, _, _ := scriptCensus(name, source)
		if allowed := ownIntervals[name]; counted.IntervalTimers != allowed.count {
			t.Errorf("%s starts %d intervals; want %d (%s)", name, counted.IntervalTimers, allowed.count, allowed.why)
		}
	}
}
