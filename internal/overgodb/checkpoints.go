package overgodb

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/fsatomic"
	"overgo/internal/strictjson"
)

// Per-projection checkpoints are derived acceleration state, never
// transaction authority: each file carries one projection's canonical
// body anchored to the journal head, sequence, log offset, anchor
// digest, and the projection's schema version, with a payload digest
// over the body. A corrupt, stale or unknown-version member discards
// the whole set and open falls back to the next verified anchor -- the
// monolithic snapshot, then full replay. Canonical form is proved where
// the set is written; a projection whose checkpoint shape changes
// advances its version, which TestCheckpointShapeIsVersioned enforces.

const (
	checkpointDirectory = "checkpoints"
	checkpointExtension = ".checkpoint"
)

type checkpointHeader struct {
	Name          string            `json:"name"`
	Version       uint16            `json:"version"`
	Sequence      uint64            `json:"sequence"`
	Head          artifact.CommitID `json:"head"`
	LogOffset     int64             `json:"log_offset"`
	LogAnchor     string            `json:"log_anchor"`
	PayloadDigest string            `json:"payload_digest"`
}

// checkpointGeneration names the directory of the set written at sequence;
// the width keeps the names in sequence order.
func checkpointGeneration(sequence uint64) string {
	return fmt.Sprintf("%020d", sequence)
}

// writeProjectionCheckpoints writes one checkpoint per registered
// projection into a generation of its own, each member staged and renamed.
// A write that is interrupted leaves a generation the loader refuses for a
// missing or torn member and the generation before it intact, so the open
// that follows replays only the journal since that one. Older generations,
// and the flat set a store held before generations, go once this one is
// complete.
func writeProjectionCheckpoints(
	root string,
	state *catalogState,
	sequence uint64,
	head artifact.CommitID,
	offset int64,
	anchor string,
) error {
	parent := filepath.Join(root, checkpointDirectory)
	directory := filepath.Join(parent, checkpointGeneration(sequence))
	if err := os.MkdirAll(directory, storeDirectoryMode); err != nil {
		return fmt.Errorf("overgodb: create checkpoint directory: %w", err)
	}
	for index, registered := range projections(state) {
		payload, err := registered.view.checkpoint()
		if err != nil {
			return fmt.Errorf("overgodb: checkpoint %s: %w", registered.name, err)
		}
		// An open trusts digest and version, so the body is held here, once,
		// to restoring into the bytes it was written from.
		proof := projections(new(catalogState))[index].view
		if err := proof.restore(payload); err != nil {
			return fmt.Errorf("overgodb: checkpoint %s does not restore: %w", registered.name, err)
		}
		if canonical, err := proof.checkpoint(); err != nil || !bytes.Equal(canonical, payload) {
			return fmt.Errorf("overgodb: checkpoint %s is non-canonical", registered.name)
		}
		digest := sha256.Sum256(payload)
		header, err := json.Marshal(checkpointHeader{
			Name: registered.name, Version: registered.version, Sequence: sequence, Head: head,
			LogOffset: offset, LogAnchor: anchor, PayloadDigest: hex.EncodeToString(digest[:]),
		})
		if err != nil {
			return fmt.Errorf("overgodb: checkpoint header %s: %w", registered.name, err)
		}
		document := append(header, '\n')
		document = append(document, payload...)
		destination := filepath.Join(directory, registered.name+checkpointExtension)
		staging, err := os.CreateTemp(directory, ".staging-*")
		if err != nil {
			return fmt.Errorf("overgodb: stage checkpoint %s: %w", registered.name, err)
		}
		stagingPath := staging.Name()
		writeErr := writeAll(staging, document)
		syncErr := staging.Sync()
		closeErr := staging.Close()
		if err := errors.Join(writeErr, syncErr, closeErr); err != nil {
			_ = os.Remove(stagingPath)
			return fmt.Errorf("overgodb: write checkpoint %s: %w", registered.name, err)
		}
		_ = os.Remove(destination)
		if err := os.Rename(stagingPath, destination); err != nil {
			_ = os.Remove(stagingPath)
			return fmt.Errorf("overgodb: publish checkpoint %s: %w", registered.name, err)
		}
	}
	if err := fsatomic.SyncDirectory(directory); err != nil {
		return err
	}
	entries, err := os.ReadDir(parent)
	if err != nil {
		return err
	}
	for _, entry := range entries {
		// A generation a reader still holds open stays until the next write;
		// the loader takes the newest, so a leftover costs only its bytes.
		if entry.Name() != filepath.Base(directory) {
			_ = os.RemoveAll(filepath.Join(parent, entry.Name()))
		}
	}
	return fsatomic.SyncDirectory(parent)
}

// loadProjectionCheckpoints assembles catalog state from the newest
// generation that is complete and mutually consistent, falling back through
// older ones and last to the flat set a store held before generations. When
// none verifies it returns loaded=false with the newest one's reason, and
// the caller falls back to an earlier verified anchor.
func loadProjectionCheckpoints(root string) (catalogState, replayAnchor, bool, string) {
	var refused string
	for _, generation := range slices.Backward(checkpointGenerations(root)) {
		state, anchor, loaded, reason := loadCheckpointSet(checkpointMembers(root, generation))
		if loaded {
			return state, anchor, true, ""
		}
		refused = cmp.Or(refused, reason)
	}
	return catalogState{}, replayAnchor{}, false, refused
}

// checkpointGenerations names the generations under root, oldest first. The
// empty name leads them: the flat set a store held before generations.
func checkpointGenerations(root string) []string {
	entries, _ := os.ReadDir(filepath.Join(root, checkpointDirectory))
	generations := []string{""}
	for _, entry := range entries {
		if entry.IsDir() {
			generations = append(generations, entry.Name())
		}
	}
	slices.Sort(generations)
	return generations
}

// checkpointMembers reads the members of one generation under root by name.
func checkpointMembers(root, generation string) func(name string) ([]byte, error) {
	directory := filepath.Join(root, checkpointDirectory, generation)
	return func(name string) ([]byte, error) {
		return os.ReadFile(filepath.Join(directory, name+checkpointExtension))
	}
}

// loadCheckpointSet loads every member at once: each restores a facet of its
// own, and decoding them is nearly all an open costs. The members are judged
// in registration order, so the reason named never depends on which finished
// first.
func loadCheckpointSet(read func(name string) ([]byte, error)) (catalogState, replayAnchor, bool, string) {
	state := newCatalogState()
	members := projections(&state)
	anchors := make([]replayAnchor, len(members))
	defects := make([]string, len(members))
	var loading sync.WaitGroup
	for index, registered := range members {
		loading.Go(func() { anchors[index], defects[index] = loadCheckpoint(registered, read) })
	}
	loading.Wait()
	anchor := anchors[0]
	for index, registered := range members {
		if defects[index] == "" && anchors[index] != anchor {
			defects[index] = fmt.Sprintf("checkpoint %s anchors a different head", registered.name)
		}
		if defects[index] != "" {
			return catalogState{}, replayAnchor{}, false, defects[index]
		}
	}
	return state, anchor, true, ""
}

// restorer is the restore of a checkpoint body the projection wrote at version: its own, or its earlier version's.
func (r registeredProjection) restorer(version uint16) (func(data []byte) error, bool) {
	switch {
	case version == r.version:
		return r.view.restore, true
	case r.earlier != 0 && version == r.earlier:
		return r.restoreEarlier, true
	}
	return nil, false
}

// loadCheckpoint verifies one member against its header and restores its
// facet.
func loadCheckpoint(registered registeredProjection, read func(name string) ([]byte, error)) (replayAnchor, string) {
	document, err := read(registered.name)
	if err != nil {
		return replayAnchor{}, fmt.Sprintf("checkpoint %s unreadable: %v", registered.name, err)
	}
	line, payload, found := bytes.Cut(document, []byte{'\n'})
	if !found {
		return replayAnchor{}, fmt.Sprintf("checkpoint %s has no header", registered.name)
	}
	var header checkpointHeader
	if err := strictjson.DecodeBytes(line, &header); err != nil {
		return replayAnchor{}, fmt.Sprintf("checkpoint %s header: %v", registered.name, err)
	}
	restore, reads := registered.restorer(header.Version)
	if header.Name != registered.name || !reads {
		return replayAnchor{}, fmt.Sprintf("checkpoint %s names %s version %d; this reader speaks version %d",
			registered.name, header.Name, header.Version, registered.version)
	}
	digest := sha256.Sum256(payload)
	if hex.EncodeToString(digest[:]) != header.PayloadDigest {
		return replayAnchor{}, fmt.Sprintf("checkpoint %s payload digest differs", registered.name)
	}
	anchorDigest, err := hex.DecodeString(header.LogAnchor)
	if err != nil || len(anchorDigest) != sha256.Size {
		return replayAnchor{}, fmt.Sprintf("checkpoint %s anchor digest invalid", registered.name)
	}
	anchor := replayAnchor{sequence: header.Sequence, head: header.Head, offset: header.LogOffset}
	copy(anchor.digest[:], anchorDigest)
	if err := restore(payload); err != nil {
		return replayAnchor{}, fmt.Sprintf("checkpoint %s restore: %v", registered.name, err)
	}
	return anchor, ""
}

// decodeCheckpointEntries decodes a checkpoint body that is an array of objects or of strings on every processor at
// once. The writer proves each body is its canonical encoding (writeProjectionCheckpoints), with no space between
// values, so the array's entries are separated by the bytes that close one and open the next: for objects `},{"name":`
// with the first object's first name, for strings `","`. Those bytes can also fall inside an entry, between objects
// nested in it or after an escaped quote in a string, and then the entry is cut short where no part of it decodes.
// Each entry decodes on its own; when one does not, the body is decoded whole, which also names its error.
func decodeCheckpointEntries[T any](body []byte) ([]T, error) {
	starts, cut := checkpointEntryStarts(body)
	if !cut {
		var entries []T
		err := json.Unmarshal(body, &entries)
		return entries, err
	}
	entries := make([]T, len(starts))
	parts := min(runtime.GOMAXPROCS(0), len(starts))
	failures := make([]error, parts)
	var decoding sync.WaitGroup
	for part := range parts {
		decoding.Go(func() {
			for index := len(starts) * part / parts; index < len(starts)*(part+1)/parts; index++ {
				// An entry ends at the comma before the next one, and the last at the array's close.
				end := len(body) - len("]")
				if index+1 < len(starts) {
					end = starts[index+1] - len(",")
				}
				if err := json.Unmarshal(body[starts[index]:end], &entries[index]); err != nil {
					failures[part] = err
					return
				}
			}
		})
	}
	decoding.Wait()
	if cut := errors.Join(failures...); cut != nil {
		// The whole body says whether it decodes where an entry cut from it did not, and why not.
		var whole []T
		err := json.Unmarshal(body, &whole)
		return whole, err
	}
	return entries, nil
}

// checkpointEntryStarts finds where each entry of an array of objects or strings begins, each part of the body
// searched on a processor of its own; false for a body that is neither, or an empty one.
func checkpointEntryStarts(body []byte) ([]int, bool) {
	var separator []byte
	switch opening, _, named := bytes.Cut(body, []byte(`":`)); {
	case named && bytes.HasPrefix(opening, []byte(`[{"`)) && bytes.HasSuffix(body, []byte("}]")):
		separator = slices.Concat([]byte("},"), opening[len("["):], []byte(`":`))
	case bytes.HasPrefix(body, []byte(`["`)) && bytes.HasSuffix(body, []byte(`"]`)):
		separator = []byte(`","`)
	default:
		return nil, false
	}
	// Either separator closes an entry and its comma: the next entry begins past them.
	next := len("},")
	parts := runtime.GOMAXPROCS(0)
	found := make([][]int, parts)
	var searching sync.WaitGroup
	for part := range parts {
		searching.Go(func() {
			// A part holds the separators that begin in its bytes.
			from, to := len(body)*part/parts, len(body)*(part+1)/parts
			for from < to {
				at := bytes.Index(body[from:min(len(body), to+len(separator)-1)], separator)
				if at < 0 {
					return
				}
				found[part] = append(found[part], from+at+next)
				from += at + 1
			}
		})
	}
	searching.Wait()
	return slices.Concat(append([][]int{{len("[")}}, found...)...), true
}
