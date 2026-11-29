package main

import (
	"bytes"
	"io"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestTheShareCardCommandMarksTheCardAsItIsTold holds the loop's -share-card to marking the machine's card as it is
// told and saying which it now is (card-held/served): on marks it shared and off as one run's at a time, and any
// other word is refused and marks nothing, so a slip of the hand shares no card.
func TestTheShareCardCommandMarksTheCardAsItIsTold(t *testing.T) {
	t.Parallel()
	var marks []bool
	mark := func(shared bool) (string, error) {
		marks = append(marks, shared)
		return "the-card", nil
	}
	for _, told := range []struct{ setting, want string }{{"on", "the card the-card is shared"}, {"off", "the card the-card is one run's at a time"}} {
		var said bytes.Buffer
		testcheck.NoError(t, shareCard(told.setting, mark, &said))
		if !strings.Contains(said.String(), told.want) {
			t.Errorf("-share-card %s said %q, want it to say %q", told.setting, said.String(), told.want)
		}
	}
	if err := shareCard("yes", mark, io.Discard); err == nil {
		t.Error("-share-card yes was taken, want it refused: the command takes on or off")
	}
	if !slices.Equal(marks, []bool{true, false}) {
		t.Errorf("the command marked the card %v, want shared and then not, and nothing for a word it refused", marks)
	}
}
