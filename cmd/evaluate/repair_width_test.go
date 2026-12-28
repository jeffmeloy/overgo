package main

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"testing"
	"testing/synctest"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

func TestPanelAttemptsAtWidthKeepSequentialOrder(t *testing.T) {
	t.Parallel()
	store, id, protocol, tools := repairWorkerFixture(t)
	protocol.Turns, protocol.Rule, protocol.Shown = 1, searchRule, "fixture"
	// Hold a completed prefix, then run two pairs and a short final group.
	p := presenceReading{Started: time.Now(), CardWall: time.Second, Verdict: "checkpoint"}
	for i := range 6 {
		name := fmt.Sprintf("TestFixture%d", i)
		p.Cases = append(p.Cases, presenceCase{Base: name, Checks: []string{"go test ./cmd/evaluate -run ^" + name + "$"}})
		p.Attempts = append(p.Attempts, presenceAttempt{Base: name, PredictedFailure: name, PredictedWall: protocol.Wall,
			Undo: []string{name}, UndoStreams: []string{"failed"}, PositiveStreams: []string{"passed", "neighbor"}, Wall: time.Second, CPU: time.Second})
	}
	protocol.Selection = testcheck.Must(artifact.JSONID(artifact.KindEvidence, p.Cases))(t).String()
	protocol.Controls = testcheck.Must(p.controlID())(t).DigestHex()
	p.Protocol, p.Attempts[0].Outcome = protocol, interrupted
	first := testcheck.Must(p.checkpoint(protocol))(t)
	end := len(p.Attempts)
	failure := errors.New("scripted reply failure")
	solve := func(ctx context.Context, store artifact.Repository, attempts []presenceAttempt, wait func(int)) func(int) error {
		return func(i int) error {
			reply := func(_ context.Context, _ []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
				wait(i)
				turn := repairTurn{PromptTokens: 1, Generation: time.Second, Reply: modelapi.ChatMessage{Content: q.failure}}
				if i == 2 {
					return turn, failure
				}
				turn.Reply.ToolCalls = []modelapi.ChatToolCall{{Type: modelapi.ChatToolTypeFunction, Function: modelapi.ChatToolFunction{Name: "repair.check", Arguments: "{}"}}}
				return turn, nil
			}
			return attempts[i].solve(ctx, repairJudge{}, nil, store, id, protocol, tools, reply)
		}
	}
	control := slices.Clone(p.Attempts)
	sequential := panelAttempts(first, end, 1, solve(t.Context(), store, control, func(int) {}))
	if !slices.Equal(sequential, []error{nil, failure, nil, nil, nil}) {
		t.Fatal(sequential)
	}
	dir := t.TempDir()
	db := overgodbtest.Open(t, dir)
	panel := testcheck.Must(artifact.ParseID(presencePanel))(t)
	testcheck.Must(db.Commit(t.Context(), artifact.Batch{Key: "fixture", Artifacts: []artifact.Descriptor{{ID: panel}}}))(t)
	testcheck.NoError(t, db.Close())
	var claim, final artifact.ID
	synctest.Test(t, func(t *testing.T) {
		release := make(chan struct{})
		var entered [6]bool
		private, _, _, _ := repairWorkerFixture(t)
		run := solve(t.Context(), private, p.Attempts, func(i int) {
			entered[i] = true
			if i == first {
				<-release
			}
		})
		publish := func(ctx context.Context) error {
			var err error
			final, err = p.publish(ctx, dir, "evaluation.test-panel", final)
			if !claim.Valid() {
				claim = final
			}
			return err
		}
		done := make(chan error, 1)
		go func() {
			done <- p.runPanel(t.Context(), first, end, 2, nil, func() time.Duration { return time.Second }, publish, run)
		}()
		synctest.Wait()
		// The second request failed while the first was still in progress.
		if entered != [6]bool{false, true, true} || len(p.Attempts[2].Turns) != 1 || len(p.Attempts[1].Turns) != 0 {
			t.Errorf("wrong overlap or failure order: %v", entered)
		}
		close(release)
		if err := <-done; !errors.Is(err, failure) {
			t.Fatalf("lost failure: %v", err)
		}
	})
	for i, a := range p.Attempts {
		want := control[i]
		if a.Base != want.Base || a.Outcome != want.Outcome || !reflect.DeepEqual(a.Turns, want.Turns) {
			t.Fatalf("attempt %d = %+v, sequential %+v", i, a, want)
		}
		if i >= first && i != 2 && (a.Outcome != "turn limit" || a.Turns[0].Result != "failed "+a.Base) {
			t.Fatalf("wrong tool result for attempt %d: %+v", i, a)
		}
	}
	reader := overgodbtest.OpenReadOnly(t, dir)
	for _, tc := range []struct {
		record artifact.ID
		next   int
	}{{claim, first + 2}, {final, end}} {
		held := testcheck.Must(artifact.RequireJSON[presenceReading](t.Context(), reader, presenceEvidence, tc.record))(t)
		if tc.record == claim && held.CardWall != time.Second+protocol.Wall || tc.record == final && held.CardWall != time.Second {
			t.Fatalf("wrong reserved or measured card charge through %d: %v", tc.next, held.CardWall)
		}
		if _, err := held.checkpoint(protocol); err == nil || held.verify(protocol) == nil {
			t.Fatal("a claim advanced without forfeit")
		}
		if next := testcheck.Must(held.forfeit(protocol))(t); next != tc.next {
			t.Fatalf("resumed at %d, want %d", next, tc.next)
		}
		for i := first; i < end; i++ {
			want := ""
			if i < tc.next {
				want = interrupted
				if tc.next == end && i != 2 {
					want = control[i].Outcome
				}
			}
			if held.Attempts[i].Outcome != want {
				t.Fatalf("forfeit through %d: attempt %d = %q, want %q", tc.next, i, held.Attempts[i].Outcome, want)
			}
		}
	}
}
