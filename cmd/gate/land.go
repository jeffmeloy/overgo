package main

import (
	"context"
	"fmt"
	"io"
	"os"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/quietmachine"
)

// land runs the small gate over the working tree, or the change from holds, for one plan row. A message
// file of "-" is read from standard input; with none the landing's own
// message stands alone.
func land(reference, from, messageFile string, preflight bool) error {
	var message []byte
	var err error
	switch messageFile {
	case "":
	case "-":
		message, err = io.ReadAll(os.Stdin)
	default:
		message, err = os.ReadFile(messageFile)
	}
	if err != nil {
		return err
	}
	commit, err := landing.Run(context.Background(), landing.Options{Repo: ".", Ref: reference, From: from, Message: message, Log: os.Stderr, Preflight: preflight, Quiet: quietmachine.Current(), Free: landing.VolumeFree, Dispatch: &plan.DispatchRequest{}, HoldScope: true})
	// A commit on the trunk is said whatever failed after it moved there, so no caller reads a landing as refused.
	if commit != "" {
		fmt.Printf("land: %s landed as %s\n", reference, commit)
	}
	if err != nil || !preflight {
		return err
	}
	fmt.Printf("land: %s passes the cheap stages; nothing was committed\n", reference)
	return nil
}
