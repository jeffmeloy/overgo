// Command gate lands one plan row through the small gate in internal/landing.
package main

import (
	"errors"
	"flag"

	"overgo/internal/clioptions"
)

func main() {
	clioptions.MainNamed("gate", run)
}

func run() error {
	messageFile := flag.String("message-file", "", "optional words of the lead for the message the landing writes itself, from a file, or - for standard input")
	planRef := flag.String("plan", "", "item/step this commit serves (or several joined by commas), or \"plan\" for a plan-and-register-only landing without a step")
	preflight := flag.Bool("preflight", false, "run only the cheap stages (space, format, fix, vet, rules, the invariant tests, the row's verify) over the same tree and commit nothing; go run ./cmd/loop -preflight runs it as a commit does, the committed checker in the commit's environment")
	flag.Parse()
	if *planRef == "" || flag.NArg() != 0 {
		return errors.New("usage: gate -plan <item>/<step>|plan [-message-file <file, or ->] [-preflight]")
	}
	return land(*planRef, *messageFile, *preflight)
}
