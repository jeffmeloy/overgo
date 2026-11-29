package webuilane

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// rectangleCount is the test of what a page shows that this rule refuses, spelled in two so the rule does not read
// itself as a use of it.
const rectangleCount = "getClientRects()" + ".length"

// bareTabWait matches a wait for a tab named by a variable that reads the panel's class alone: the selector closes
// straight after .active, where a wait for something inside the panel, or one that reads the panel's busy mark, goes on.
var bareTabWait = regexp.MustCompile("#panel-[`\"'] ?\\+ ?[A-Za-z]+ ?\\+ ?[`\"']\\.active[`\"']")

// TestABrowserTestAsksTheBrowserWhatShows holds the browser tests to two helpers every page the lane opens carries
// (page-parts/shown): laneShown, the browser's own answer to whether a person sees an element, and laneTabBuilt, the
// wait for a tab whose mount has ended (TabBuilt on the Go side). The button rule's test was wrong both ways on
// 2026-11-25: it called a button in a closed fold shown, since the button keeps a rectangle, and it read the Agent tab
// once no request was in flight, half built three runs in ten; it failed 4 runs in 12, and its passes were the half
// built reads. The layout audit already asked the browser and said why, in a comment; thirteen older uses of a
// rectangle count stood in eight tests. No browser test and no file of the lane counts rectangles to say what shows,
// and no walk of the tabs waits on a panel's class alone.
func TestABrowserTestAsksTheBrowserWhatShows(t *testing.T) {
	t.Parallel()
	var files []string
	for _, pattern := range []string{filepath.Join("..", "server", "*_test.go"), "*.go"} {
		files = append(files, testcheck.Must(filepath.Glob(pattern))(t)...)
	}
	asked := 0
	for _, file := range files {
		source := string(testcheck.Must(os.ReadFile(file))(t))
		asked += strings.Count(source, "laneShown(") + strings.Count(source, "TabBuilt(")
		for number, line := range strings.Split(source, "\n") {
			if strings.Contains(line, rectangleCount) {
				t.Errorf("%s:%d counts rectangles to say what shows, and an element in a closed fold keeps one: ask laneShown", filepath.ToSlash(file), number+1)
			}
			if bareTabWait.MatchString(line) {
				t.Errorf("%s:%d waits for a tab by its panel's class, written by hand, which stands before the tab is built: wait by webuilane.TabBuilt, or by TabOpen where the test reads the tab while it mounts", filepath.ToSlash(file), number+1)
			}
		}
	}
	if asked == 0 {
		t.Fatal("no browser test asks laneShown or waits by TabBuilt: the rule was held against nothing")
	}
	// The two helpers are what the rule sends a test to, so it holds them too: every page the lane opens carries
	// them, the first asking the browser, the second reading the panel's busy mark; and the waits a test writes on
	// the Go side say which they mean.
	for _, held := range []string{
		"window.laneShown = (node) => !!node && node.checkVisibility(",
		"window.laneTabBuilt = (tab) => !!document.querySelector(\"#panel-\" + tab + \".active:not([aria-busy])\")",
	} {
		if !strings.Contains(idleScript, held) {
			t.Errorf("the script every page carries does not hold %s", held)
		}
	}
	if built, open := TabBuilt("library"), TabOpen("library"); built != `laneTabBuilt("library")` || open != `!!document.querySelector("#panel-library.active")` {
		t.Errorf("the wait for a built tab is %s and for an open one %s", built, open)
	}
	// The rule reads what it refuses: a rectangle count, and a wait on a variable tab's class alone.
	if !strings.Contains("node."+rectangleCount+" > 0", rectangleCount) || !bareTabWait.MatchString("settle(`!!document.querySelector(\"#panel-` + tab + `.active\")`)") ||
		bareTabWait.MatchString("settle(`!!document.querySelector('#panel-` + panel + `.active select')`)") {
		t.Fatal("the rule does not read the two forms it refuses, or refuses a wait for something inside a panel")
	}
}
