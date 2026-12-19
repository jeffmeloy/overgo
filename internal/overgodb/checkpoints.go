package overgodb

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/corepool"
	"overgo/internal/fsatomic"
	"overgo/internal/strictjson"
)

// Per-projection checkpoints are derived acceleration state, never
// transaction authority: each file carries one projection's canonical
// binary body (checkpoint_binary.go) anchored to the journal head,
// sequence, log offset, anchor digest, and the projection's schema
// version, with a payload digest over the body. A store written before
// binary checkpoints holds JSON members, a JSON header line then the
// body, which the loader reads still. A corrupt, stale or unknown-version member discards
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

// jsonGenerationSuffix names the JSON generation a writer writes beside the binary one at the same anchor: it sorts
// after the binary generation's name, so the trunk before binary checkpoints, which takes the newest name, opens the
// JSON one at the newest anchor with nothing to replay, and this reader takes the binary one (checkpointGenerations).
const jsonGenerationSuffix = "-json"

// writeProjectionCheckpoints writes one checkpoint per registered
// projection into a generation of its own, each member staged and renamed:
// the binary generation, and while the store holds a JSON generation its
// JSON twin at the same anchor, both encoded from the state in memory and
// never from one another. Existing JSON stores retain a rollback generation.
// A new store writes only binary checkpoints.
// A write that is interrupted leaves a generation the loader
// refuses for a missing or torn member and the generation before it intact,
// so the open that follows replays only the journal since that one. Older
// generations, and the flat set a store held before generations, go once
// this one is complete.
func writeProjectionCheckpoints(
	root string,
	state *catalogState,
	sequence uint64,
	head artifact.CommitID,
	offset int64,
	anchor string,
) error {
	decoded, err := hex.DecodeString(anchor)
	if err != nil {
		return fmt.Errorf("overgodb: checkpoint anchor %q is no digest: %w", anchor, err)
	}
	if len(decoded) != sha256.Size {
		return fmt.Errorf("overgodb: checkpoint anchor has %d bytes, want %d", len(decoded), sha256.Size)
	}
	header := binaryCheckpointHeader{sequence: sequence, head: head, logOffset: offset, logAnchor: [sha256.Size]byte(decoded)}
	parent := filepath.Join(root, checkpointDirectory)
	written := []string{checkpointGeneration(sequence)}
	// Publish the rollback copy first. At the same sequence the binary
	// directory may still hold the only generation an old reader accepts.
	rollback, err := needsJSONRollback(root)
	if err != nil {
		return fmt.Errorf("overgodb: inspect checkpoint formats: %w", err)
	}
	if rollback {
		written = append(written, written[0]+jsonGenerationSuffix)
		if err := writeGeneration(filepath.Join(parent, written[1]), state, func(registered, proof registeredProjection) ([]byte, error) {
			return jsonDocument(registered, proof, header)
		}); err != nil {
			return err
		}
		if err := fsatomic.SyncDirectory(parent); err != nil {
			return err
		}
	}
	if err := writeGeneration(filepath.Join(parent, written[0]), state, func(registered, proof registeredProjection) ([]byte, error) {
		return binaryDocument(registered, proof, header)
	}); err != nil {
		return err
	}
	entries, err := os.ReadDir(parent)
	if err != nil {
		return err
	}
	for _, entry := range entries {
		if !slices.Contains(written, entry.Name()) {
			// A generation a reader still holds open stays until the next write;
			// the loader takes the newest, so a leftover costs only its bytes.
			_ = os.RemoveAll(filepath.Join(parent, entry.Name()))
		}
	}
	return fsatomic.SyncDirectory(parent)
}

// writeGeneration writes each registered projection of state as a member of the generation at directory, the member's
// document made by document from the projection and a projection of an empty state to prove it on.
func writeGeneration(directory string, state *catalogState, document func(registered, proof registeredProjection) ([]byte, error)) error {
	if err := os.MkdirAll(directory, storeDirectoryMode); err != nil {
		return fmt.Errorf("overgodb: create checkpoint directory: %w", err)
	}
	for index, registered := range projections(state) {
		written, err := document(registered, projections(new(catalogState))[index])
		if err != nil {
			return err
		}
		destination := filepath.Join(directory, registered.name+checkpointExtension)
		staging, err := os.CreateTemp(directory, ".staging-*")
		if err != nil {
			return fmt.Errorf("overgodb: stage checkpoint %s: %w", registered.name, err)
		}
		stagingPath := staging.Name()
		writeErr := writeAll(staging, written)
		syncErr := staging.Sync()
		closeErr := staging.Close()
		if err := errors.Join(writeErr, syncErr, closeErr); err != nil {
			return errors.Join(fmt.Errorf("overgodb: write checkpoint %s: %w", registered.name, err), fsatomic.Remove(stagingPath))
		}
		if err := fsatomic.Replace(stagingPath, destination); err != nil {
			return errors.Join(fmt.Errorf("overgodb: publish checkpoint %s: %w", registered.name, err), fsatomic.Remove(stagingPath))
		}
	}
	return fsatomic.SyncDirectory(directory)
}

// binaryDocument is the projection's binary member at the header's anchor. An open trusts digest and version, so the
// body is held here, once, to restoring into the bytes it was written from.
func binaryDocument(registered, proof registeredProjection, header binaryCheckpointHeader) ([]byte, error) {
	payload, err := registered.view.checkpoint()
	if err != nil {
		return nil, fmt.Errorf("overgodb: checkpoint %s: %w", registered.name, err)
	}
	if err := proof.view.restore(payload); err != nil {
		return nil, fmt.Errorf("overgodb: checkpoint %s does not restore: %w", registered.name, err)
	}
	if canonical, err := proof.view.checkpoint(); err != nil || !bytes.Equal(canonical, payload) {
		return nil, errors.Join(err, fmt.Errorf("overgodb: checkpoint %s is non-canonical", registered.name))
	}
	header.name, header.version, header.payloadDigest = registered.name, registered.version, sha256.Sum256(payload)
	return encodeBinaryMember(header, payload), nil
}

// jsonDocument is the projection's JSON member at the header's anchor, a header line then the body, at the last JSON
// version the projection writes, held to restoring into the bytes it was written from as a binary member is.
func jsonDocument(registered, proof registeredProjection, header binaryCheckpointHeader) ([]byte, error) {
	payload, err := registered.encodeJSON()
	if err != nil {
		return nil, fmt.Errorf("overgodb: JSON checkpoint %s: %w", registered.name, err)
	}
	if err := proof.json[proof.jsonVersion](payload); err != nil {
		return nil, fmt.Errorf("overgodb: JSON checkpoint %s does not restore: %w", registered.name, err)
	}
	if canonical, err := proof.encodeJSON(); err != nil || !bytes.Equal(canonical, payload) {
		return nil, errors.Join(err, fmt.Errorf("overgodb: JSON checkpoint %s is non-canonical", registered.name))
	}
	digest := sha256.Sum256(payload)
	line, err := json.Marshal(checkpointHeader{
		Name: registered.name, Version: registered.jsonVersion, Sequence: header.sequence, Head: header.head,
		LogOffset: header.logOffset, LogAnchor: hex.EncodeToString(header.logAnchor[:]), PayloadDigest: hex.EncodeToString(digest[:]),
	})
	if err != nil {
		return nil, fmt.Errorf("overgodb: JSON checkpoint header %s: %w", registered.name, err)
	}
	return append(append(line, '\n'), payload...), nil
}

// needsJSONRollback preserves rollback for legacy, mixed and torn generations.
// Only a recognized binary prefix rules a member out. An I/O error stops
// publication before the writer replaces or retires any generation.
func needsJSONRollback(root string) (bool, error) {
	generations, err := checkpointGenerations(root)
	if err != nil {
		return false, err
	}
	members := projections(new(catalogState))
	for _, generation := range generations {
		for _, member := range members {
			file, err := os.Open(filepath.Join(root, checkpointDirectory, generation, member.name+checkpointExtension))
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			if err != nil {
				return false, err
			}
			prefix, readErr := io.ReadAll(io.LimitReader(file, int64(len(binaryCheckpointMagic))))
			if err := errors.Join(readErr, file.Close()); err != nil {
				return false, err
			}
			if string(prefix) != binaryCheckpointMagic {
				return true, nil
			}
		}
	}
	return false, nil
}

// loadProjectionCheckpoints assembles catalog state from the newest
// generation that is complete and mutually consistent, falling back through
// older ones and last to the flat set a store held before generations. When
// none verifies it returns loaded=false with the newest one's reason, and
// the caller falls back to an earlier verified anchor.
func loadProjectionCheckpoints(root string) (catalogState, replayAnchor, bool, string) {
	generations, err := checkpointGenerations(root)
	if err != nil {
		return catalogState{}, replayAnchor{}, false, fmt.Sprintf("checkpoint directory unreadable: %v", err)
	}
	var refused string
	for _, generation := range slices.Backward(generations) {
		state, anchor, loaded, reason := loadCheckpointSet(checkpointMembers(root, generation))
		if loaded {
			return state, anchor, true, ""
		}
		refused = cmp.Or(refused, reason)
	}
	return catalogState{}, replayAnchor{}, false, refused
}

// checkpointGenerations names the generations under root, oldest first. The
// empty name leads them: the flat set a store held before generations. A JSON
// generation written beside a binary one at the same anchor comes before it,
// so a reader that takes the newest first takes the binary one.
func checkpointGenerations(root string) ([]string, error) {
	entries, err := os.ReadDir(filepath.Join(root, checkpointDirectory))
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	generations := []string{""}
	for _, entry := range entries {
		if entry.IsDir() {
			generations = append(generations, entry.Name())
		}
	}
	slices.SortFunc(generations, func(left, right string) int {
		leftBase, leftJSON := strings.CutSuffix(left, jsonGenerationSuffix)
		rightBase, rightJSON := strings.CutSuffix(right, jsonGenerationSuffix)
		if order := cmp.Compare(leftBase, rightBase); order != 0 {
			return order
		}
		switch {
		case leftJSON == rightJSON:
			return 0
		case leftJSON:
			return -1
		}
		return 1
	})
	return generations, nil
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
	anchors := make([]checkpointAnchor, len(members))
	defects := make([]string, len(members))
	var loading corepool.Group
	for index, registered := range members {
		loading.Go(func() { anchors[index], defects[index] = loadCheckpoint(registered, read) })
	}
	loading.Wait()
	anchor := anchors[0]
	for index, registered := range members {
		if defects[index] == "" && anchors[index].binary != anchor.binary {
			defects[index] = fmt.Sprintf("checkpoint %s mixes binary and JSON members", registered.name)
		}
		if defects[index] == "" && anchors[index].replayAnchor != anchor.replayAnchor {
			defects[index] = fmt.Sprintf("checkpoint %s anchors a different head", registered.name)
		}
		if defects[index] != "" {
			return catalogState{}, replayAnchor{}, false, defects[index]
		}
	}
	return state, anchor.replayAnchor, true, ""
}

// restorer is the restore of a checkpoint body the projection wrote at version: a binary body at its own version, a
// JSON body at one its JSON readers read.
func (r registeredProjection) restorer(version uint16, binaryForm bool) (func(data []byte) error, bool) {
	if binaryForm {
		return r.view.restore, version == r.version
	}
	restore, reads := r.json[version]
	return restore, reads
}

// checkpointAnchor keeps the member format alongside its journal position.
// A partial rewrite cannot serve as the binary twin of a JSON generation.
type checkpointAnchor struct {
	replayAnchor
	binary bool
}

// loadCheckpoint verifies one member against its header and restores its facet.
func loadCheckpoint(registered registeredProjection, read func(name string) ([]byte, error)) (checkpointAnchor, string) {
	document, err := read(registered.name)
	if err != nil {
		return checkpointAnchor{}, fmt.Sprintf("checkpoint %s unreadable: %v", registered.name, err)
	}
	header, payload, binaryForm, err := checkpointMember(document)
	if err != nil {
		return checkpointAnchor{}, fmt.Sprintf("checkpoint %s header: %v", registered.name, err)
	}
	restore, reads := registered.restorer(header.version, binaryForm)
	if header.name != registered.name || !reads {
		return checkpointAnchor{}, fmt.Sprintf("checkpoint %s names %s version %d; this reader speaks version %d",
			registered.name, header.name, header.version, registered.version)
	}
	if sha256.Sum256(payload) != header.payloadDigest {
		return checkpointAnchor{}, fmt.Sprintf("checkpoint %s payload digest differs", registered.name)
	}
	anchor := replayAnchor{sequence: header.sequence, head: header.head, offset: header.logOffset, digest: header.logAnchor}
	if err := restore(payload); err != nil {
		return checkpointAnchor{}, fmt.Sprintf("checkpoint %s restore: %v", registered.name, err)
	}
	return checkpointAnchor{anchor, binaryForm}, ""
}

// checkpointMember reads a member's header and body, binary or JSON (a JSON header line, then the body), and says
// which it is.
func checkpointMember(document []byte) (binaryCheckpointHeader, []byte, bool, error) {
	if header, payload, binaryForm, err := binaryMember(document); binaryForm || err != nil {
		return header, payload, binaryForm, err
	}
	line, payload, found := bytes.Cut(document, []byte{'\n'})
	if !found {
		return binaryCheckpointHeader{}, nil, false, errors.New("no header")
	}
	var header checkpointHeader
	if err := strictjson.DecodeBytes(line, &header); err != nil {
		return binaryCheckpointHeader{}, nil, false, err
	}
	digest, err := hex.DecodeString(header.PayloadDigest)
	if err != nil || len(digest) != sha256.Size {
		return binaryCheckpointHeader{}, nil, false, fmt.Errorf("payload digest invalid: %w", err)
	}
	anchor, err := hex.DecodeString(header.LogAnchor)
	if err != nil || len(anchor) != sha256.Size {
		return binaryCheckpointHeader{}, nil, false, fmt.Errorf("anchor digest invalid: %w", err)
	}
	return binaryCheckpointHeader{
		name: header.Name, version: header.Version, sequence: header.Sequence, head: header.Head, logOffset: header.LogOffset,
		logAnchor: [sha256.Size]byte(anchor), payloadDigest: [sha256.Size]byte(digest),
	}, payload, false, nil
}

// decodeCheckpointEntries decodes a checkpoint body that is an array of objects or of strings in parts, one a thread of
// the core pool (corepool). The writer proves each body is its canonical encoding (writeProjectionCheckpoints), with no
// space between values, so the array's entries are separated by the bytes that close one and open the next: for
// objects `},{"name":` with the first object's first name, for strings `","`. Those bytes can also fall inside an
// entry, between objects nested in it or after an escaped quote in a string, and then the entry is cut short where no
// part of it decodes. Each entry decodes on its own; when one does not, the body is decoded whole, which also names its
// error.
func decodeCheckpointEntries[T any](body []byte) ([]T, error) {
	starts, cut := checkpointEntryStarts(body)
	if !cut {
		var entries []T
		err := json.Unmarshal(body, &entries)
		return entries, err
	}
	entries := make([]T, len(starts))
	var failures sync.Mutex
	var failed error
	corepool.Cache.Split(len(starts), min(corepool.Cache.Size(), len(starts)), func(first, end int) {
		for index := first; index < end; index++ {
			// An entry ends at the comma before the next one, and the last at the array's close.
			stop := len(body) - len("]")
			if index+1 < len(starts) {
				stop = starts[index+1] - len(",")
			}
			if err := json.Unmarshal(body[starts[index]:stop], &entries[index]); err != nil {
				failures.Lock()
				failed = errors.Join(failed, err)
				failures.Unlock()
				return
			}
		}
	})
	if failed != nil {
		// The whole body says whether it decodes where an entry cut from it did not, and why not.
		var whole []T
		err := json.Unmarshal(body, &whole)
		return whole, err
	}
	return entries, nil
}

// checkpointEntryStarts finds where each entry of an array of objects or strings begins, the body searched in parts,
// one a thread of the core pool; false for a body that is neither, or an empty one.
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
	parts := corepool.Cache.Size()
	found := make([][]int, parts)
	corepool.Cache.Split(parts, parts, func(first, end int) {
		for part := first; part < end; part++ {
			// A part holds the separators that begin in its bytes.
			from, to := len(body)*part/parts, len(body)*(part+1)/parts
			for from < to {
				at := bytes.Index(body[from:min(len(body), to+len(separator)-1)], separator)
				if at < 0 {
					break
				}
				found[part] = append(found[part], from+at+next)
				from += at + 1
			}
		}
	})
	return slices.Concat(append([][]int{{len("[")}}, found...)...), true
}
