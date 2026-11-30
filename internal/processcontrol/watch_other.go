//go:build !windows && !linux

package processcontrol

// WatchChanges reports no change on this system, so a fall is read where the watch starts and stops.
func WatchChanges(string, func()) (func() error, error) {
	return func() error { return nil }, nil
}
