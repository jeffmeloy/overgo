package main

import (
	"errors"
	"flag"
	"io"
	"slices"
	"testing"
)

// TestEveryRecordedRouteParsesItsProof holds every cmd/train route to a recorded command its proof can run (SQA-715):
// the recipe a route's run verifies keeps its command only where the route runs as a proof bounded to the proof's steps
// and output (-proof, -steps, -out), and the proof of a recorded command (trainingworkflow.RecordedCommand.ProofArgs)
// parses on the route's own flags; 13 of the 20 routes had recorded commands whose proof failed on its first flag. Each
// route's flags are read by asking it for its help, which it answers before it trains.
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
		run := routeCommand(flags, []string{name, "-out", "published", "-steps", "450"})
		provable := flags.Lookup("proof") != nil && flags.Lookup("steps") != nil && flags.Lookup("out") != nil
		if run.Provable != provable || run.Proof {
			t.Errorf("the %s route's run is a command a proof can re-run: %t, and a proof: %t; want %t and no proof, as it runs as a proof bounded to its steps and output", name, run.Provable, run.Proof, provable)
			continue
		}
		if !run.Provable {
			continue
		}
		recorded++
		proof := flag.NewFlagSet(name, flag.ContinueOnError)
		proof.SetOutput(io.Discard)
		flags.VisitAll(func(declared *flag.Flag) { proof.Var(declared.Value, declared.Name, declared.Usage) })
		args := run.Command.ProofArgs("3", "checkpoint")
		if want := []string{"run", "./cmd/train", routeFlag, name}; !slices.Equal(args[:len(want)], want) {
			t.Errorf("the %s route's proof runs %q; want it run through the route", name, args)
			continue
		}
		if err := proof.Parse(args[4:]); err != nil {
			t.Errorf("the %s route's recorded command, with the proof's flags, does not parse: %v", name, err)
		}
	}
	if recorded == 0 {
		t.Fatal("no route records its command, so no checkpoint is proved from one")
	}
}
