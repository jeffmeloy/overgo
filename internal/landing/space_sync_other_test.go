//go:build !linux

package landing

// syncVolume is a no-op off Linux.
func syncVolume(string) error { return nil }
