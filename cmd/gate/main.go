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
	from := flag.String("from", "", "land the change a ref holds in place of the working tree's: a branch or commit of this repository, or <clone directory>[:<branch>] fetched from a clone; the working tree's own edits stay as they are")
	preflight := flag.Bool("preflight", false, "run only the cheap stages (space, format, fix, vet, rules, the invariant tests, the row's verify) over the same tree and commit nothing")
	flag.Parse()
	if *planRef == "" || flag.NArg() != 0 {
		return errors.New("usage: gate -plan <item>/<step>|plan [-from <ref, or clone directory[:branch]>] [-message-file <file, or ->] [-preflight]")
	}
	return land(*planRef, *from, *messageFile, *preflight)
}
