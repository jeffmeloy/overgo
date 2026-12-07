package plan

import (
	"testing"

	"overgo/internal/testcheck"
)

// TestLoopViewAndStop: a worktree's loop view names the row it works next
// and its last landing, with no supervisor running; a stop from the
// workbench holds it as a user stop while the next row stays shown, and a
// second stop leaves the first in place.
func TestLoopViewAndStop(t *testing.T) {
	t.Parallel()
	document := Plan{Campaign: "loop", Items: []Item{
		{ID: "next", Steps: []Step{{ID: "do", Title: "Do the next thing", Verify: "go test ./..."}}},
	}}
	repository := planRepository(t, document)
	git(t, repository, "commit", "-q", "--allow-empty", "-m", "Land the earlier row\n\nCause: fixture.\n\n"+LandedRowTrailer+": earlier/do")
	landed := git(t, repository, "rev-parse", "HEAD")
	git(t, repository, "commit", "-q", "--allow-empty", "-m", "a commit that lands no row")
	view := func() LoopView {
		t.Helper()
		read := testcheck.Must(ReadLoopView(t.Context(), repository))(t)
		return read
	}
	first := view()
	if first.Stopped || first.Row != "next/do" || first.RowTitle != "Do the next thing" ||
		first.Landing.Commit != landed || first.Landing.Row != "earlier/do" || first.Landing.Subject != "Land the earlier row" || first.Landing.At == "" {
		t.Fatalf("view = %+v", first)
	}
	testcheck.NoError(t, StopLoop(t.Context(), repository, "stopped from the workbench"))
	stopped := view()
	if !stopped.Stopped || stopped.StopReason != "requested: stopped from the workbench" || stopped.Row != "next/do" {
		t.Fatalf("stopped view = %+v", stopped)
	}
	held, err := ReadStop(t.Context(), repository, "", ExecutionUnattended)
	if err != nil || !held.Blocked || held.Event.Worker != workbenchWorker {
		t.Fatalf("stop = %+v, %v", held, err)
	}
	testcheck.NoError(t, StopLoop(t.Context(), repository, "a second stop"))
	if again, err := ReadStop(t.Context(), repository, "", ExecutionUnattended); err != nil || again.ID != held.ID {
		t.Fatalf("a second stop replaced the first: %+v, %v", again, err)
	}
}
