//go:build linux

package landing

import "syscall"

// syncVolume flushes pending filesystem accounting on Linux so delayed-allocation volumes such as btrfs reflect recent
// writes in statfs immediately during space-watch tests.
func syncVolume(string) error {
	syscall.Sync()
	return nil
}
