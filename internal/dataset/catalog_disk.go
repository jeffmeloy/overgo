package dataset

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
)

// RegistrationCandidate is a directory registration compiled without committing
// a batch. Path is relative to the datasets directory. Previous identifies a
// stale version that a real registration would supersede.
type RegistrationCandidate struct {
	CatalogEntry
	Path     string       `json:"path"`
	Previous *artifact.ID `json:"previous,omitempty"`
}

// These are the individual source directories, including held-out splits.
// The names describe where to look, never which uses are allowed.
var requiredDirectories = []struct{ name, path string }{
	{"ami", "ami"}, {"ami-annotations", "ami-annotations"},
	{"librispeech_asr-clean-train.100", "librispeech_asr-clean-xet/clean/train.100"},
	{"librispeech_asr-clean-train.360", "librispeech_asr-clean-xet/clean/train.360"},
	{"VidGen", "VidGen"}, {"vidgen-codec-frames-256", "VidGen_codec_frames_256"},
	{"VidGen_frames", "VidGen_frames"}, {"VidGen_frames_seed17", "VidGen_frames_seed17"},
	{"VidGen_frames_seed17_256", "VidGen_frames_seed17_256"}, {"VidGen_matching", "VidGen_matching"},
	{"VidGen_retrieval", "VidGen_retrieval"}, {"VidGen_scenes", "VidGen_scenes"},
}

func (r *CatalogAudit) inspectRoot(ctx context.Context, root string) error {
	children, err := os.ReadDir(dataroot.ReadPath(root))
	if err != nil {
		return err
	}
	covered := map[string]bool{}
	entries := make([]CatalogEntry, len(r.Entries))
	byName := map[string]int{}
	for i, row := range r.Entries {
		entries[i] = row.Entry
		byName[row.Entry.Name] = i
		if !row.Available || row.Status != CatalogEntryPublished {
			continue
		}

		rel, err := filepath.Rel(root, row.Location)
		if err != nil {
			return err
		}
		if filepath.IsLocal(rel) {
			first, _, _ := strings.Cut(filepath.ToSlash(rel), "/")
			covered[first] = true
		}
	}
	for _, child := range children {
		if !covered[child.Name()] && !dataroot.IsAdmin(child.Name()) {
			r.Unregistered = append(r.Unregistered, child.Name())
		}
	}
	if err := r.Manifest.inspect(root); err != nil {
		return err
	}
	if index, ok := byName["manifest"]; ok {
		r.Manifest.RegisteredBytes = entries[index].Bytes
	}
	r.Manifest.Stale = r.Manifest.Present && (r.Manifest.Missing > 0 || r.Manifest.RegisteredBytes > 0 && r.Manifest.RegisteredBytes != uint64(r.Manifest.Bytes))
	for _, dir := range requiredDirectories {
		if err := ctx.Err(); err != nil {
			return err
		}
		path := filepath.Join(root, dir.path)
		index, registered := byName[dir.name]
		if registered {
			row, files := r.Entries[index], r.Sources[index].Files
			// A partial checkout can still be a nonempty directory. Never
			// propose replacing the old inventory with the files left over.
			if row.Status != CatalogEntryPublished || row.Location != path || files.Missing != 0 {
				r.MissingRequired = append(r.MissingRequired, dir.path)
				continue
			}
			if files.matches(row.Entry) {
				continue
			}
		}
		info, err := os.Lstat(dataroot.ReadPath(path))
		if errors.Is(err, os.ErrNotExist) || err == nil && !info.IsDir() {
			r.MissingRequired = append(r.MissingRequired, dir.path)
			continue
		}
		if err != nil {
			return err
		}
		inv, formats, size, err := directoryInventory(path)
		if err != nil {
			return err
		}
		_, entry, err := directoryEntry(dir.name, inv, formats, size, "")
		if err != nil {
			return err
		}
		candidate := RegistrationCandidate{CatalogEntry: entry, Path: dir.path}
		if registered {
			candidate.Previous = artifact.IDPointer(entries[index].Dataset)
			entries[index] = entry
		} else {
			entries = append(entries, entry)
		}
		r.Candidates = append(r.Candidates, candidate)
	}
	if len(r.Candidates) > 0 {
		catalog, err := NewCatalog(entries)
		if err != nil {
			return err
		}
		r.CandidateCatalog = artifact.IDPointer(catalog.ID)
	}
	return nil
}

// ManifestAudit measures stale references. No legacy declaration is a source of rights.
type ManifestAudit struct {
	Stale           bool   `json:"stale"`
	RegisteredBytes uint64 `json:"registered_bytes,omitempty"`
	Present         bool   `json:"present"`
	Bytes           int64  `json:"bytes"`
	Entries         int    `json:"entries"`
	References      int    `json:"references"`
	Missing         int    `json:"missing"`
}

func (m *ManifestAudit) inspect(root string) error {
	path := filepath.Join(root, "manifest.json")
	info, err := os.Stat(dataroot.ReadPath(path))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	m.Present, m.Bytes = true, info.Size()
	var legacy struct {
		Datasets []struct {
			Path string `json:"default_path"`
		} `json:"datasets"`
	}
	if err := jsonfile.Decode(path, &legacy); err != nil {
		return err
	}
	m.Entries = len(legacy.Datasets)
	for _, item := range legacy.Datasets {
		if item.Path == "" {
			continue
		}
		m.References++
		rel, ok := strings.CutPrefix(item.Path, "datasets/")
		if !ok || !filepath.IsLocal(rel) {
			return fmt.Errorf("dataset: invalid legacy manifest path %q", item.Path)
		}
		if _, err := os.Stat(dataroot.ReadPath(filepath.Join(root, rel))); errors.Is(err, os.ErrNotExist) {
			m.Missing++
		} else if err != nil {
			return err
		}
	}
	return nil
}
