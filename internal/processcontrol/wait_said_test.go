//go:build windows || linux

package processcontrol

// waitSaid is where a riding probe's TakeTurn writes: anything it says is a wait, which the probe reports.
type waitSaid chan string

func (said waitSaid) Write(line []byte) (int, error) {
	select {
	case said <- "would wait for its parent":
	default:
	}
	return len(line), nil
}
