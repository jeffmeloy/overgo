package pathidentity

import "path/filepath"

// Relative is path spelled from root where path is root itself (".") or lies under it, by spelling alone, both
// cleaned; false where it lies outside root. Two paths no spelling relates (filepath.Rel refuses one absolute and one
// relative, another volume, or a relative root that climbs past the path) are such a case: a path that cannot be
// spelled from root is not in it. A store holds Windows-era roots (C:\Users\jeffm), which on Linux are relative
// paths no absolute path lies in, and returning Rel's refusal as a failure failed every scorecard build that met one
// (unrelatable-roots). The one answer every containment check reads; a path that must lie under a root says its own
// refusal where this answers false.
func Relative(root, path string) (string, bool) {
	relative, err := filepath.Rel(filepath.Clean(root), filepath.Clean(path))
	if err != nil || !filepath.IsLocal(relative) {
		return "", false
	}
	return relative, true
}

// Within says path is root itself or lies under it, by spelling alone (Relative).
func Within(root, path string) bool {
	_, within := Relative(root, path)
	return within
}
