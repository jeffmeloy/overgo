package webuilane

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
)

// PageOpenRecord is the file that keeps what opening the page cost each time it was measured, a JSON line a
// measurement (internal/server's TestWebUIBrowserPageOpenIsMeasured appends them), as a path in the repository.
const PageOpenRecord = "docs/verification/webui-load.jsonl"

// pageOpenCost is what one open moved, as a record's line keeps it.
type pageOpenCost struct {
	Requests    int `json:"requests"`
	Transferred int `json:"transferred"`
}

// pageOpenMeasured is one line of the record: the commit measured, and its first open and its second.
type pageOpenMeasured struct {
	Commit string       `json:"commit"`
	First  pageOpenCost `json:"first"`
	Second pageOpenCost `json:"second"`
}

// PageOpenSentence is the README's sentence on what opening the page costs, written from the record's first line and
// its last: what an open and a second open move now, and what each moved when the record began (page-close/do). The
// bytes are the record's, to the nearest thousand; the time an open took is the measuring machine's and is not said.
func PageOpenSentence(record []byte) (string, error) {
	var lines []pageOpenMeasured
	for line := range bytes.SplitSeq(bytes.TrimSpace(record), []byte("\n")) {
		var measured pageOpenMeasured
		if err := json.Unmarshal(line, &measured); err != nil {
			return "", fmt.Errorf("page-open record: %w", err)
		}
		lines = append(lines, measured)
	}
	if len(lines) < 2 {
		return "", errors.New("page-open record: a first and a last measurement are needed, and the record holds fewer than two")
	}
	began, now := lines[0], lines[len(lines)-1]
	for _, cost := range []pageOpenCost{began.First, began.Second, now.First, now.Second} {
		if cost.Requests <= 0 || cost.Transferred <= 0 {
			return "", errors.New("page-open record: a measurement holds no requests or no bytes")
		}
	}
	const thousand = 1000
	kilobytes := func(count int) string { return fmt.Sprintf("%d kB", (count+thousand/2)/thousand) }
	return fmt.Sprintf("Opening the workbench moves %s in %d requests and opening it again %s in %d; when the measuring began an open moved %s and a second open %s (the first and last lines of [the page-open record](%s)).",
		kilobytes(now.First.Transferred), now.First.Requests, kilobytes(now.Second.Transferred), now.Second.Requests,
		kilobytes(began.First.Transferred), kilobytes(began.Second.Transferred), PageOpenRecord), nil
}
