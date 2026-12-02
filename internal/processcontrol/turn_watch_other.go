//go:build !windows && !linux

package processcontrol

func watchTurnDir(string, func()) (func(), error) {
	return func() {}, nil
}

func waitProcessExit(_ uint32, done <-chan struct{}) { <-done }
