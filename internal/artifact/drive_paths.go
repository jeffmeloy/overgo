package artifact

import (
	"path"
	"path/filepath"
	"runtime"
	"strings"
	"unicode"

	"overgo/internal/envsetting"
)

// IsWindowsDrivePath reports whether raw starts with an ASCII Windows drive
// letter followed by ':' and a slash or backslash (e.g. "C:\..." or "c:/...").
func IsWindowsDrivePath(raw string) bool {
	if len(raw) < 3 || raw[1] != ':' || (raw[2] != '\\' && raw[2] != '/') {
		return false
	}
	letter := raw[0]
	return (letter >= 'A' && letter <= 'Z') || (letter >= 'a' && letter <= 'z')
}

// NormalizeSlashes converts both host path separators and Windows backslashes
// in raw into forward slashes.
func NormalizeSlashes(raw string) string {
	return strings.ReplaceAll(filepath.ToSlash(raw), "\\", "/")
}

// POSIXDriveToWindows rewrites a POSIX shell spelling of a Windows drive path
// (such as "/c/Users/...") into its Windows drive form ("c:/Users/...") when
// running on Windows; other paths and non-Windows hosts are returned unchanged.
func POSIXDriveToWindows(raw string) string {
	rest, rooted := strings.CutPrefix(raw, "/")
	drive, after, nested := strings.Cut(rest, "/")
	if runtime.GOOS != "windows" || !rooted || !nested || len(drive) != 1 || !unicode.IsLetter(rune(drive[0])) {
		return raw
	}
	return drive + ":/" + after
}

// SameRecordedLocation reports whether two recorded model locations name the
// same file or directory, accounting for cross-OS Windows drive-path spelling
// when a Windows-recorded location is compared against a Unix path.
func SameRecordedLocation(expected, actual string) bool {
	if expected == actual {
		return true
	}
	if runtime.GOOS == "windows" || !IsWindowsDrivePath(expected) {
		return false
	}
	lowerExpected := strings.ToLower(NormalizeSlashes(expected))
	lowerActual := strings.ToLower(NormalizeSlashes(actual))
	if rest := strings.TrimPrefix(lowerExpected[2:], "/"); rest != "" && strings.HasSuffix(lowerActual, "/"+rest) {
		return true
	}
	for _, marker := range []string{"/models/", "/checkpoints/", "/datasets/", "/references/"} {
		if _, suffix, ok := strings.Cut(lowerExpected, marker); ok && strings.HasSuffix(lowerActual, marker+suffix) {
			return true
		}
	}
	return false
}

// parentLocationPath returns the parent directory of raw, splitting Windows
// backslashes even on Unix hosts.
func parentLocationPath(raw string) string {
	if runtime.GOOS != "windows" && IsWindowsDrivePath(raw) {
		return path.Dir(NormalizeSlashes(raw))
	}
	return filepath.Dir(raw)
}

// LocalLocationCandidates returns local filesystem paths to probe for a
// recorded location value, mapping Windows drive-rooted store locations to this
// host's data root or mounted Windows volume when running off Windows.
func LocalLocationCandidates(raw string) []string {
	candidates := []string{raw}
	if runtime.GOOS == "windows" || !IsWindowsDrivePath(raw) {
		return candidates
	}
	slashed := NormalizeSlashes(raw)
	lower := strings.ToLower(slashed)
	if dataRoot := strings.TrimSpace(envsetting.Neutral("OVERGO_DATA_ROOT", "maps recorded store locations onto this host's data root")); dataRoot != "" {
		if _, after, ok := strings.Cut(lower, "/overgo_data/"); ok {
			rel := slashed[len(slashed)-len(after):]
			candidates = append(candidates, filepath.Join(dataRoot, filepath.FromSlash(rel)))
		}
	}
	// Check standard Linux mount point for the Windows system drive when present.
	if rest := strings.TrimPrefix(slashed[2:], "/"); rest != "" {
		candidates = append(candidates, filepath.Join("/mnt/windows", filepath.FromSlash(rest)))
	}
	return candidates
}
