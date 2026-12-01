package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/landing"
	"overgo/internal/processcontrol"
)

// unattendedLimits holds the user-configured duration limits for unattended
// steps, lanes, and cycle phases. Zero means no limit (the default).
type unattendedLimits struct {
	Step  time.Duration
	Lane  time.Duration
	Phase time.Duration
}

// errLimitReached is the context cancellation cause attached when a user's
// unattended duration flag expires.
var errLimitReached = errors.New("unattended limit reached")

// limitContext derives a context bounded by limit via clioptions.Limited; when
// limit is zero, no clock ends the work.
func limitContext(parent context.Context, limit time.Duration, kind, stage string) (context.Context, context.CancelFunc) {
	cause := fmt.Errorf("%w: %s limit %s at %s", errLimitReached, kind, limit, stage)
	return clioptions.Limited(parent, limit, cause)
}

// limitExceeded reports whether ctx ended because an unattended limit flag
// expired.
func limitExceeded(ctx context.Context) bool {
	return ctx.Err() != nil && errors.Is(context.Cause(ctx), errLimitReached)
}

// recordLimitRefusal appends an external refusal for a step, lane, or cycle
// phase ended by one of the driver's limit flags, naming its stage.
func recordLimitRefusal(root, reference, kind, stage string, limit time.Duration) error {
	refusal := landing.Refusal{
		Reference: reference,
		Class:     stage,
		External:  fmt.Sprintf("ended by the user's -%s-limit (%s) at stage %s; raise or clear -%s-limit to allow longer runs", kind, limit, stage, kind),
		Cause:     fmt.Sprintf("%s: ended by -%s-limit (%s)", stage, kind, limit),
		By:        []string{stage},
	}
	_, err := landing.RecordRefusal(root, refusal)
	return err
}

// runLimited runs work under a context bounded by limit (none when zero). If
// the limit expires, it records an external refusal with stage in root's
// process state and returns the limit error joined with work's error.
func runLimited(parent context.Context, root, reference, kind, stage string, limit time.Duration, work func(ctx context.Context) error) error {
	ctx, cancel := limitContext(parent, limit, kind, stage)
	defer cancel()
	err := work(ctx)
	if limitExceeded(ctx) {
		recErr := recordLimitRefusal(root, reference, kind, stage, limit)
		return errors.Join(context.Cause(ctx), err, recErr)
	}
	return err
}

// runToolEnvContext supervises one tool under ctx, the caller's environment,
// and streams.
func runToolEnvContext(ctx context.Context, environment []string, input io.Reader, stdout, stderr io.Writer, arguments ...string) error {
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path:   arguments[0],
		Env:    environment,
		Args:   arguments[1:],
		Stdin:  input,
		Stdout: stdout,
		Stderr: stderr,
	})
	if err == nil && receipt.ExitCode != 0 {
		err = toolExit(receipt.ExitCode)
	}
	return err
}
