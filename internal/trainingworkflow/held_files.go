package trainingworkflow

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"overgo/internal/dataroot"
	"overgo/internal/trainingdata"
)

// Only the explicitly held trees are inputs. Never search neighboring datasets
// or evaluation stores for names that happen to look like held-out splits.
func visitHeldFiles(ctx context.Context, roots dataroot.Roots, visit func(TrainingItem) error) error {
	if err := ctx.Err(); err != nil || roots.Datasets == "" {
		return err
	}
	// Note both reads even when the datasets directory is still absent.
	dirs := []string{roots.Dataset("held-out"), roots.Dataset("heldout")}
	base, err := os.OpenRoot(filepath.Dir(roots.Datasets))
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	defer base.Close()
	datasets, err := heldDirectory(base, filepath.Base(roots.Datasets))
	if err != nil || datasets == nil {
		return err
	}
	defer datasets.Close()
	for _, directory := range dirs {
		dir := filepath.Base(directory)
		root, err := heldDirectory(datasets, dir)
		if err != nil {
			return err
		}
		if root == nil {
			continue
		}
		defer root.Close()
		err = fs.WalkDir(root.FS(), ".", func(file string, entry fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if err := ctx.Err(); err != nil {
				return err
			}
			if dataroot.IsAdmin(entry.Name()) {
				if entry.IsDir() {
					return fs.SkipDir
				}
				return nil
			}
			if entry.IsDir() {
				return nil
			}
			name := path.Join(string(dataroot.RoleDatasets), dir, file)
			if !entry.Type().IsRegular() {
				return fmt.Errorf("training input: unsupported held-out entry %q", name)
			}
			if err := visitHeldFile(ctx, root, file, name, entry, visit); err != nil {
				return fmt.Errorf("training input: held-out file %q: %w", name, err)
			}
			return nil
		})
		if err != nil {
			return err
		}
	}
	return nil
}

// Open each directory relative to its parent. A missing optional directory
// is harmless, but a link (including a dangling one) is not a directory.
func heldDirectory(parent *os.Root, name string) (*os.Root, error) {
	info, err := parent.Lstat(name)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("training input: %q is not a directory", filepath.Join(parent.Name(), name))
	}
	root, err := parent.OpenRoot(name)
	if err != nil {
		return nil, err
	}
	// A link swapped in between Lstat and OpenRoot could name a sibling.
	opened, err := root.Stat(".")
	if err != nil || !os.SameFile(info, opened) {
		root.Close()
		return nil, errors.Join(err, fmt.Errorf("training input: directory %q changed", name))
	}
	return root, nil
}

func visitHeldFile(ctx context.Context, root *os.Root, file, name string, entry fs.DirEntry, visit func(TrainingItem) error) error {
	ext := strings.ToLower(path.Ext(file))
	var process trainingdata.Processor
	switch ext {
	case ".png", ".jpeg", ".jpg":
		process = trainingdata.ImageProcessor(trainingdata.RoleInput)
	case ".wav":
		// Every supported WAV sample occupies at least one byte.
		info, err := entry.Info()
		if err != nil {
			return err
		}
		process = trainingdata.AudioProcessor(trainingdata.RoleInput, uint64(info.Size()))
	case ".bin", ".txt", ".md", ".json", ".jsonl", ".ndjson":
	default:
		return fmt.Errorf("unsupported held-out format %q", ext)
	}
	data, err := root.ReadFile(filepath.FromSlash(file))
	if err != nil {
		return err
	}
	if len(data) == 0 {
		return errors.New("empty file")
	}
	if err := visit(BytesItem(name, data)); err != nil {
		return err
	}
	if ext == ".bin" {
		return nil
	}
	if process != nil {
		example, err := process(ctx, trainingdata.RawRecord{ID: name, Data: data})
		if err != nil {
			return err
		}
		item, err := MediaItem(name, example.Values[0])
		if err != nil {
			return err
		}
		return visit(item)
	}
	if !utf8.Valid(data) || bytes.IndexByte(data, 0) >= 0 {
		return errors.New("invalid held-out text")
	}
	text, err := TextItem(name, string(data))
	if err != nil {
		return err
	}
	if err := visit(text); err != nil {
		return err
	}
	switch ext {
	case ".json":
		return visitScoredValue(name, "", data, visit)
	case ".jsonl", ".ndjson":
		number := 0
		for line := range bytes.Lines(data) {
			number++
			if err := ctx.Err(); err != nil {
				return err
			}
			if len(bytes.TrimSpace(line)) == 0 {
				continue
			}
			if err := visitScoredValue(fmt.Sprintf("%s:%d", name, number), "", line, visit); err != nil {
				return err
			}
		}
	}
	return nil
}
