package processcontrol

import (
	"context"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"slices"
	"time"

	"overgo/internal/jsonfile"
)

// CardUse is one owner's hold outside tests and commit checks. No command
// arguments are retained. A missing release is never inferred from a PID alone.
type CardUse struct {
	Card     string    `json:"card"`
	Command  string    `json:"command"`
	Process  int       `json:"process"`
	Start    int64     `json:"process_start"`
	Since    time.Time `json:"since"`
	Released time.Time `json:"released,omitzero"`
}

// Active requires both the original process and its locked membership, including
// for shares where the last writer of the common turn record may be someone else.
func (use CardUse) Active() (bool, error) {
	if !use.Released.IsZero() || use.Start == 0 || !Running(use.Process, use.Start) {
		return false, nil
	}
	members, err := turnMembers(use.Card, unixHolderToken, false)
	return slices.Contains(members, uint32(use.Process)), err
}

// Keep a rolling day's observations beside the machine's locks, private to
// this user across checkouts. The snapshot confers no admission or credit.
func cardUsePath() string {
	return filepath.Join(unixMachineResourceDir, fmt.Sprintf("card-use-%d.json", os.Getuid()))
}

// CardActivity says how far back the observations go. An absent snapshot
// leaves Since zero, so a reader reports missing evidence.
type CardActivity struct {
	Since time.Time `json:"since"`
	Uses  []CardUse `json:"uses"`
}

// RecentCardActivity reads the most recent day without opening a device.
func RecentCardActivity(now time.Time) (CardActivity, error) {
	return readCardActivity(cardUsePath(), now)
}

func readCardActivity(path string, now time.Time) (CardActivity, error) {
	var activity CardActivity
	kept, err := jsonfile.DecodeKept(path, &activity)
	if err != nil || !kept {
		return activity, err
	}
	if activity.Since.IsZero() {
		return CardActivity{}, fmt.Errorf("card use in %s has no start", path)
	}
	// A UTC calendar day keeps the observation span stable across local clock changes.
	if cutoff := now.UTC().AddDate(0, 0, -1); activity.Since.Before(cutoff) {
		activity.Since = cutoff
	}
	activity.Uses = slices.DeleteFunc(activity.Uses, func(use CardUse) bool {
		if !use.Released.IsZero() {
			return use.Released.Before(activity.Since)
		}
		return use.Since.Before(activity.Since) && !Running(use.Process, use.Start)
	})
	return activity, nil
}

func recordCardUse(path, name string) func() {
	use := CardUse{Card: name, Command: filepath.Base(os.Args[0]), Process: os.Getpid(), Since: time.Now()}
	use.Start, _ = ProcessStart(use.Process)
	save := func() {
		err := ResourceTransaction(path, func() error {
			activity, err := readCardActivity(path, time.Now())
			if err != nil {
				return err
			}
			if activity.Since.IsZero() {
				activity.Since = use.Since
			}
			activity.Uses = slices.DeleteFunc(activity.Uses, func(previous CardUse) bool {
				return previous.Process == use.Process && previous.Card == name && previous.Since.Equal(use.Since)
			})
			activity.Uses = append(activity.Uses, use)
			return jsonfile.WriteCompact(path, activity, privateFileMode)
		})
		if err != nil {
			log.Printf("processcontrol: card hold not recorded: %v", err)
		}
	}
	save()
	return func() {
		use.Released = time.Now()
		save()
	}
}

// AwaitCardRelease waits for live non-check owners without taking a turn,
// requesting memory or appearing as a foreground waiter.
func AwaitCardRelease(ctx context.Context, output io.Writer) error {
	return awaitCardRelease(ctx, cardUsePath(), output)
}

func awaitCardRelease(ctx context.Context, path string, output io.Writer) error {
	for {
		if err := context.Cause(ctx); err != nil {
			return err
		}
		activity, err := readCardActivity(path, time.Now())
		if err != nil {
			return err
		}
		waited := false
		for _, use := range activity.Uses {
			active, err := use.Active()
			if err != nil {
				return err
			}
			if !active {
				continue
			}
			// Shares each have their own locked membership. The common
			// turn record can already belong to another process.
			pattern, err := unixLockPath(use.Card, fmt.Sprintf("%s%d.*", unixHolderToken, use.Process))
			if err != nil {
				return err
			}
			members, err := filepath.Glob(pattern)
			if err != nil {
				return err
			}
			fmt.Fprintf(output, "waiting for %s (pid %d) to release the card\n", use.Command, use.Process)
			for _, member := range members {
				if err := waitForRelease(ctx, member); err != nil {
					return err
				}
			}
			// Re-read after each owner. Other work may have arrived.
			waited = true
			break
		}
		if !waited {
			return nil
		}
	}
}
