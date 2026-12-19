package pathidentity

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// WalkFiles calls fn for every entry under root that is no directory, in filepath.WalkDir's order, following links:
// what holds a tree by its files holds what its links name too. A link to a file is given as the file it names (its
// entry is that file's, by os.Stat); a linked directory's files are given under the link's name; and a link that names
// nothing readable is given as the link itself, with the error of asking. A directory a link led to is walked once a
// walk, by its resolved path, and root's own is never walked through a link, so a link back into what is walked ends
// there. An entry skip names, other than root, is left out with everything under it. fn is also given what WalkDir
// gives its function for a directory that cannot be read, and its error ends the walk. An entry that is no link costs
// no call beyond WalkDir's: digests of trees with links in them had held each link by its own name's size and time,
// and nothing under a linked directory (SQA-924).
func WalkFiles(root string, skip func(name string) bool, fn func(path string, entry fs.DirEntry, err error) error) error {
	walk := linkedWalk{root: root, skip: skip, fn: fn}
	return walk.under(root, root)
}

// linkedWalk is one WalkFiles: where it began, what it leaves out and gives, and the resolved directories its links
// led to.
type linkedWalk struct {
	root string
	skip func(name string) bool
	fn   func(path string, entry fs.DirEntry, err error) error
	seen map[string]bool
}

// under walks the directory at dir, each entry named as under named: dir itself for the root, and the resolved
// directory of a link otherwise, named by the link.
func (walk *linkedWalk) under(dir, named string) error {
	return filepath.WalkDir(dir, func(path string, entry fs.DirEntry, err error) error {
		shown := named + strings.TrimPrefix(path, dir)
		switch {
		case entry == nil || err != nil:
			return walk.fn(shown, entry, err)
		case path != dir && walk.skip != nil && walk.skip(entry.Name()):
			if entry.IsDir() {
				return filepath.SkipDir
			}
			return nil
		case entry.IsDir():
			return nil
		case entry.Type()&fs.ModeSymlink == 0:
			return walk.fn(shown, entry, nil)
		}
		info, err := os.Stat(path)
		if err != nil {
			return walk.fn(shown, entry, err)
		}
		if !info.IsDir() {
			return walk.fn(shown, fs.FileInfoToDirEntry(info), nil)
		}
		resolved, again, err := walk.resolved(path)
		if err != nil {
			return walk.fn(shown, entry, err)
		}
		if again {
			return nil
		}
		return walk.under(resolved, shown)
	})
}

// resolved is the directory the link at path names, and whether the walk has been there: through this link or
// another, or, for a link under the root, as the root.
func (walk *linkedWalk) resolved(path string) (directory string, again bool, err error) {
	directory, err = filepath.EvalSymlinks(path)
	if err != nil {
		return "", false, err
	}
	if walk.seen == nil {
		walk.seen = map[string]bool{}
		if path != walk.root {
			top, err := filepath.EvalSymlinks(walk.root)
			if err != nil {
				return "", false, err
			}
			walk.seen[top] = true
		}
	}
	again = walk.seen[directory]
	walk.seen[directory] = true
	return directory, again, nil
}
