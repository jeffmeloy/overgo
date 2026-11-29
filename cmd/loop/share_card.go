package main

import (
	"fmt"
	"io"
)

// shareCard marks this machine's card as shared between runs, or as one run's at a time, by mark
// (landing.ShareCard), and says which it now is (card-held/served). A program from before the sharing code holds the
// card's turn and no part of it, and would run beside a share believing it had the card alone, so the mark is the
// owner's to set once every checkout that uses the card holds the code. Any setting but on and off is refused.
func shareCard(setting string, mark func(shared bool) (string, error), said io.Writer) error {
	shared, known := map[string]bool{"on": true, "off": false}[setting]
	if !known {
		return fmt.Errorf("loop: -share-card takes on or off, not %q", setting)
	}
	card, err := mark(shared)
	if err != nil {
		return err
	}
	how := "one run's at a time: every run holds the whole card"
	if shared {
		how = "shared: a run that states a claim holds it beside others whose memory fits, and a run that states none holds it alone"
	}
	_, err = fmt.Fprintf(said, "loop: the card %s is %s\n", card, how)
	return err
}
