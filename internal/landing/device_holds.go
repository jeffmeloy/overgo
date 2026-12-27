package landing

import (
	"fmt"
	"strings"
	"time"

	"overgo/internal/processcontrol"
)

// DeviceHolds reports elapsed wall across the user's devices on this machine.
// LaneWait is summed queue time already inside re-test walls, including yields.
// It cannot identify the blocker, and is never added to the wall of a hold.
type DeviceHolds struct {
	UnknownWaits  int                      `json:"unknown_waits,omitzero"`
	LaneWait      time.Duration            `json:"lane_wait_ns"`
	Since         time.Time                `json:"since,omitzero"`
	Released      int                      `json:"released"`
	Active        []processcontrol.CardUse `json:"active,omitempty"`
	Unknown       int                      `json:"unknown_release"`
	Wall          time.Duration            `json:"wall_ns"`
	OtherwiseIdle time.Duration            `json:"otherwise_idle_ns"`
	Unread        string                   `json:"unread,omitempty"`
}

func deviceHolds(since, now time.Time, busy []span, retests []retestLogRun) DeviceHolds {
	var holds DeviceHolds
	for _, run := range retests {
		if !run.began.Before(since) && !run.began.After(now) {
			holds.LaneWait += run.cardWait
			holds.UnknownWaits += run.unknownWaits
		}
	}
	activity, err := processcontrol.RecentCardActivity(now)
	if err != nil {
		holds.Unread = err.Error()
	} else {
		holds.reconcile(since, now, busy, activity)
	}
	return holds
}

func (holds *DeviceHolds) reconcile(since, now time.Time, busy []span, activity processcontrol.CardActivity) {
	if activity.Since.IsZero() || activity.Since.After(now) {
		return
	}
	if activity.Since.After(since) {
		since = activity.Since
	}
	holds.Since = since
	var occupied []span
	for _, use := range activity.Uses {
		end := use.Released
		switch {
		case use.Since.After(now):
			continue
		case use.Since.IsZero() || !end.IsZero() && end.Before(use.Since):
			holds.Unknown++
			continue
		case end.After(now):
			// The release was recorded between the status timestamp and the read.
			use.Released = time.Time{}
			holds.Active = append(holds.Active, use)
			end = now
		case end.IsZero():
			active, err := use.Active()
			if err != nil {
				holds.Unread = err.Error()
			}
			if !active {
				holds.Unknown++
				continue
			}
			holds.Active = append(holds.Active, use)
			end = now
		case !end.After(since):
			continue
		default:
			holds.Released++
		}
		occupied = append(occupied, span{use.Since, end})
	}
	holds.Wall = now.Sub(since) - uncovered(since, now, occupied)
	holds.OtherwiseIdle = uncovered(since, now, busy) - uncovered(since, now, append(busy, occupied...))
}

func (holds DeviceHolds) String() string {
	var line strings.Builder
	line.WriteString(fmt.Sprintf("GPU turn waits logged within re-tests (summed): %s. GPU holds outside tests and commit checks", holds.LaneWait))
	if holds.Since.IsZero() {
		line.WriteString(": unknown")
	} else {
		line.WriteString(fmt.Sprintf(" observed since %s: %s wall (%s included in reported idle time), %d released, %d active, %d unknown releases",
			holds.Since.Local().Format(time.DateTime), holds.Wall.Round(time.Millisecond), holds.OtherwiseIdle.Round(time.Millisecond),
			holds.Released, len(holds.Active), holds.Unknown))
		for _, use := range holds.Active {
			line.WriteString(fmt.Sprintf(", %s (pid %d)", use.Command, use.Process))
		}
	}
	if holds.UnknownWaits > 0 {
		line.WriteString(fmt.Sprintf(", %d unreadable waits", holds.UnknownWaits))
	}
	if holds.Unread != "" {
		line.WriteString(", unread: " + holds.Unread)
	}
	return line.String()
}
