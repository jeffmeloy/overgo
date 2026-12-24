package main

import (
	"context"
	"slices"
	"strings"
	"testing"

	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
)

// TestACitationLeavesTheTasksSourceInTheWindow holds the window a cited reply shows the worker: the text first, cut
// to a quarter of the window, then the task's own excerpts from the best down while they fit; the same excerpts for
// another text of the same length; and the reply itself where nothing is cited.
func TestACitationLeavesTheTasksSourceInTheWindow(t *testing.T) {
	t.Parallel()
	files := map[string]string{}
	q := repairRequest{failure: "failed TestYield", inputBytes: 1 << 10}
	for _, name := range []string{"a.go", "b.go", "c.go", "d.go", "e.go"} {
		q.paths = append(q.paths, name)
		files[name] = strings.Repeat("// yield "+name+"\n", q.inputBytes/4/len("// yield a.go\n")-1)
	}
	q.pages = q.excerpts(files)
	var shown []string
	show := func(_ context.Context, _ []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
		shown = q.pages
		return repairTurn{}, nil
	}
	window := func(text string) []string {
		t.Helper()
		_ = testcheck.Must(cited(show, text)(t.Context(), nil, q))(t)
		return slices.Clone(shown)
	}
	if plain := window(""); !slices.Equal(plain, q.pages) || len(plain) < 4 {
		t.Fatalf("with nothing cited the window shows %d excerpts of %d; want the task's own four or more", len(plain), len(q.pages))
	}
	lesson := window(strings.Repeat("l", q.inputBytes))
	placebo := window(strings.Repeat("p", q.inputBytes))
	size := 0
	for _, page := range lesson {
		size += len(page)
	}
	source := size - len(lesson[0])
	switch {
	case len(lesson[0]) != q.inputBytes/4 || !strings.HasPrefix(lesson[0], "l"):
		t.Fatalf("the cited text takes %d bytes of a %d byte window; want it first and cut to a quarter", len(lesson[0]), q.inputBytes)
	case !slices.Equal(lesson[1:], q.pages[:len(lesson)-1]) || size > q.inputBytes:
		t.Fatalf("beside the text the window shows %d bytes in %d excerpts; want the task's best excerpts within the window", size, len(lesson)-1)
	case 2*source < q.inputBytes || !slices.Equal(lesson[1:], placebo[1:]):
		t.Fatalf("the task's source keeps %d bytes of %d beside a lesson and %d excerpts beside a placebo of its length; want over half and the same excerpts", source, q.inputBytes, len(placebo)-1)
	}
}
