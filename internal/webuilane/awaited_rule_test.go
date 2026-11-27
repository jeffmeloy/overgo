package webuilane

import (
	"strings"
	"testing"
)

// awaitingFile is the one script that keeps the page's count of the work it awaits.
const awaitingFile = "workflow.js"

// TestAwaitedWorkIsCountedOnThePageItself holds the count of work the page awaits to the one script that keeps it
// (page-waits/awaited): every other script counts through overgo.awaited, which adds to the page's own count and
// answers the function that takes it back. A tab's script is handed a workspace of its own, an object under the
// page's, so a count it adds to there is the tab's and no one reads it: the Library counted a download it followed
// so (2026-11-27), the wait went on calling the page idle while the download ran, and the test that waits for the
// download failed one run of every browser test in five, after a fix that had seemed to cure it.
func TestAwaitedWorkIsCountedOnThePageItself(t *testing.T) {
	t.Parallel()
	keeps := false
	for name, source := range clientJavaScript(t) {
		if name == awaitingFile {
			keeps = strings.Contains(source, "window.overgo.awaited = function") && strings.Contains(source, "window.overgo.awaiting++")
			continue
		}
		for number, line := range strings.Split(source, "\n") {
			for _, change := range []string{"awaiting++", "awaiting--", "awaiting +=", "awaiting -=", "awaiting ="} {
				if strings.Contains(line, change) {
					t.Errorf("%s:%d changes the count of awaited work itself (%s): count through overgo.awaited, which counts on the page", name, number+1, change)
				}
			}
		}
	}
	if !keeps {
		t.Errorf("%s does not keep the page's count of awaited work behind overgo.awaited", awaitingFile)
	}
}
