package main

import (
	"errors"
	"flag"
	"io"
	"slices"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/trainingworkflow"
)

// TestEveryRecordedRouteParsesItsProof holds every cmd/train route to a recorded command its proof can run (SQA-715):
// a route records the command that trained a checkpoint only where it runs as a proof bounded to the proof's steps
// (-proof, -steps), and a recorded command, with the proof's flags after it, parses on the route's own flags; 13 of the
// 20 routes had recorded commands whose proof failed on its first flag. Each route's flags are read by asking it for
// its help, which it answers before it trains.
func TestEveryRecordedRouteParsesItsProof(t *testing.T) {
	t.Parallel()
	recorded := 0
	for _, name := range slices.Sorted(func(yield func(string) bool) {
		for name := range trainRoutes {
			if !yield(name) {
				return
			}
		}
	}) {
		flags := flag.NewFlagSet(routeFlag+" "+name, flag.ContinueOnError)
		flags.SetOutput(io.Discard)
		if err := trainRoutes[name](t.Context(), flags, []string{"-h"}); !errors.Is(err, flag.ErrHelp) {
			t.Errorf("the %s route answered its help with %v; want its flags, before it trains", name, err)
			continue
		}
		out := t.TempDir()
		if flags.Lookup("out") == nil {
			continue
		}
		testcheck.NoError(t, flags.Set("out", out))
		testcheck.NoError(t, recordRoute(flags, []string{name, "-out", out}))
		command, found, err := trainingworkflow.ReadRecordedCommand(out)
		testcheck.NoError(t, err)
		provable := flags.Lookup("proof") != nil && flags.Lookup("steps") != nil
		if found != provable {
			t.Errorf("the %s route recorded its command: %t; want %t, as it runs as a proof bounded to its steps", name, found, provable)
			continue
		}
		if !found {
			continue
		}
		recorded++
		proof := flag.NewFlagSet(name, flag.ContinueOnError)
		proof.SetOutput(io.Discard)
		flags.VisitAll(func(declared *flag.Flag) { proof.Var(declared.Value, declared.Name, declared.Usage) })
		if err := proof.Parse(append(slices.Clone(command.Args), "-proof", "-steps", "3", "-out", "checkpoint")); err != nil {
			t.Errorf("the %s route's recorded command, with the proof's flags, does not parse: %v", name, err)
		}
	}
	if recorded == 0 {
		t.Fatal("no route records its command, so no checkpoint is proved from one")
	}
}
