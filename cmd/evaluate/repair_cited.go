package main

import (
	"context"
	"strings"

	"overgo/internal/modelapi"
)

// cited is reply with text placed first in the worker's window, in the place of the excerpts it displaces. The text
// is cut to one excerpt's share of the window, a quarter (repair_source.go cuts four), and the task's own excerpts,
// which come best first, are kept from the front while they fit beside it: three quarters of the window stay for the
// task's source whatever is cited. Two texts of one length leave the same excerpts, so a cited lesson and a placebo
// differ in what they say and not in how much source the worker sees. First in the window, the text is the last
// thing an overfull prompt drops (nativeRepairTurn). No text is the reply unchanged.
func cited(reply repairReply, text string) repairReply {
	if text == "" {
		return reply
	}
	return func(ctx context.Context, offered []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
		text := strings.ToValidUTF8(text[:min(len(text), q.inputBytes/4)], "")
		kept, size := 0, len(text)
		for kept < len(q.pages) && size+len(q.pages[kept]) <= q.inputBytes {
			size += len(q.pages[kept])
			kept++
		}
		q.pages = append([]string{text}, q.pages[:kept]...)
		return reply(ctx, offered, q)
	}
}
