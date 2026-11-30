//go:build windows

package artifact

// ExecutableName returns name with the host executable suffix appended.
func ExecutableName(name string) string { return name + ".exe" }
