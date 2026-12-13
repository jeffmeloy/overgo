package repoanalysis

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"unicode"
)

// referenceRoots are the top-level directories a repository path in prose
// starts with.
var referenceRoots = []string{"cmd/", "internal/", "docs/", "fixtures/", "scripts/"}

// testDeclaration opens a test function in a test file.
const testDeclaration = "func Test"

// shortestName is the shortest last path segment prose means as a name; a
// one-letter segment is a placeholder.
const shortestName = 2

// DeadReferences are the references in the texts that name what the
// repository no longer holds: a path that does not exist, or a test no test
// file declares. Prose drifts from code; this names where, one per line as
// "<text>: <reference>". In a session's memory that is a line to fix; in a
// record of a run it is history, and the record stays as it was written.
// What cannot be read is named in the same form, "<text>: <reference> is
// unread: <why>", or "<folder>: its tests are unread: <why>", and is read
// neither as dead nor as alive: a tree whose tests cannot be read judges no
// test name.
func DeadReferences(root string, texts map[string]string) []string {
	declared := map[string]bool{}
	var dead []string
	testsRead := true
	for _, top := range []string{"cmd", "internal"} {
		// A tree that holds no such folder declares no test in it.
		gone, err := absentPath(filepath.Join(root, top))
		if err == nil && gone {
			continue
		}
		if err == nil {
			err = filepath.WalkDir(filepath.Join(root, top), func(name string, entry fs.DirEntry, err error) error {
				if err != nil {
					return err
				}
				if entry.IsDir() || !strings.HasSuffix(name, "_test.go") {
					return nil
				}
				data, err := os.ReadFile(name)
				if err != nil {
					return err
				}
				for rest := string(data); ; {
					at := strings.Index(rest, testDeclaration)
					if at < 0 {
						break
					}
					rest = rest[at+len("func "):]
					declared[rest[:strings.IndexFunc(rest, func(r rune) bool { return !isNameRune(r) })]] = true
				}
				return nil
			})
		}
		if err != nil {
			dead, testsRead = append(dead, top+": its tests are unread: "+err.Error()), false
		}
	}
	for source, text := range texts {
		seen := map[string]bool{}
		for word := range strings.FieldsSeq(text) {
			reference, named := reference(word)
			if !named || seen[reference] {
				continue
			}
			seen[reference] = true
			if strings.HasPrefix(reference, "Test") {
				if testsRead && !declared[reference] {
					dead = append(dead, source+": "+reference)
				}
			} else if gone, err := absentPath(filepath.Join(root, filepath.FromSlash(reference))); err != nil {
				dead = append(dead, source+": "+reference+" is unread: "+err.Error())
			} else if gone {
				dead = append(dead, source+": "+reference)
			}
		}
	}
	slices.Sort(dead)
	return dead
}

// absentPath says no file lies at path: none does where the path names nothing, runs through a file, or is longer
// than a name may be; a path that cannot be read otherwise is an error.
func absentPath(path string) (bool, error) {
	_, err := os.Stat(path)
	if errors.Is(err, fs.ErrNotExist) || errors.Is(err, syscall.ENOTDIR) || errors.Is(err, syscall.ENAMETOOLONG) {
		return true, nil
	}
	if err != nil {
		return false, fmt.Errorf("repoanalysis: %s: %w", path, err)
	}
	return false, nil
}

// reference reads one word of prose as a repository path or a test name.
// A prefix or a template (the name followed by * or <), a number (a path
// segment that starts with a digit) and a one-letter placeholder name
// nothing.
func reference(word string) (string, bool) {
	start := strings.IndexFunc(word, func(r rune) bool { return unicode.IsLetter(r) })
	if start < 0 {
		return "", false
	}
	word = word[start:]
	end := strings.IndexFunc(word, func(r rune) bool { return !isNameRune(r) && r != '/' && r != '.' && r != '-' })
	name := word
	if end >= 0 {
		name, word = word[:end], word[end:]
		if strings.ContainsAny(word[:1], "*<") {
			return "", false
		}
	}
	name = strings.TrimRight(name, ".-/")
	if strings.HasPrefix(name, "Test") && len(name) > len("Test") && unicode.IsUpper(rune(name[len("Test")])) && !strings.ContainsAny(name, "/.-") {
		return name, true
	}
	if !slices.ContainsFunc(referenceRoots, func(root string) bool { return strings.HasPrefix(name, root) }) {
		return "", false
	}
	_, rest, _ := strings.Cut(name, "/")
	last := name[strings.LastIndex(name, "/")+1:]
	if rest == "" || unicode.IsDigit(rune(rest[0])) || len(last) < shortestName {
		return "", false
	}
	return name, true
}

func isNameRune(r rune) bool { return r == '_' || unicode.IsLetter(r) || unicode.IsDigit(r) }
