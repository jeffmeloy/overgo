package discovery

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodb"
)

const (
	// IdentityEvidenceMediaType names the persisted digest memo document.
	IdentityEvidenceMediaType = "application/vnd.overgo.file-identity-memo+json"
	// IdentityEvidenceSchema versions the persisted digest memo shape.
	IdentityEvidenceSchema = "overgo/file-identity-memo/v1"
	// IdentityEvidenceAlias is the store's pointer to the latest memo.
	IdentityEvidenceAlias = "discovery/file-identities/latest"
)

// Rows written before Version lack a trustworthy change time and miss on first use.
type identityRow struct {
	Path       string      `json:"path"`
	Kind       string      `json:"kind"`
	Digest     artifact.ID `json:"digest"`
	Size       uint64      `json:"size"`
	StatSize   int64       `json:"stat_size"`
	ModifiedNS int64       `json:"modified_ns"`
	Version    string      `json:"version,omitempty"`
}

// IdentityEvidence is the persisted digest memo: the identities the
// interactive surfaces hashed, so a fresh process answers the catalog
// from stat checks instead of re-hashing tens of gigabytes.
type IdentityEvidence struct {
	Rows []identityRow `json:"rows"`
	ID   artifact.ID   `json:"-"`
}

var identityEvidenceCodec = sync.OnceValue(func() artifact.DocumentCodec[IdentityEvidence] {
	return artifact.JSONDocumentCodec(
		"file identity memo", artifact.KindEvidence, IdentityEvidenceMediaType, IdentityEvidenceSchema,
		validateIdentityEvidence, func(value IdentityEvidence) artifact.ID { return value.ID },
		func(value *IdentityEvidence, id artifact.ID) { value.ID = id },
	)
})

func validateIdentityEvidence(value *IdentityEvidence) error {
	if value == nil {
		return errors.New("discovery: nil identity evidence")
	}
	previous := ""
	for _, row := range value.Rows {
		if row.Path == "" || row.Kind == "" || !row.Digest.Valid() || row.Size == 0 {
			return errors.New("discovery: invalid identity row")
		}
		if !filepath.IsAbs(row.Path) && !strings.Contains(row.Path, "/") && !strings.Contains(row.Path, "\\") {
			return errors.New("discovery: identity row path is not a location")
		}
		key := row.Path + "\x00" + row.Kind
		if key <= previous {
			return errors.New("discovery: unordered identity rows")
		}
		previous = key
	}
	return nil
}

// MemoEnvironment passes only the discovery document to a lane whose test
// binary cannot open the live store.
const MemoEnvironment = "OVERGO_TEST_FILE_IDENTITIES"

// WriteMemo gives the lane a private read-only seed containing just the
// digest document, without any model or activation records from the live store.
func WriteMemo(ctx context.Context, reader artifact.Reader, directory string) (bool, error) {
	evidence, found, err := identityEvidenceCodec().Resolve(ctx, reader, IdentityEvidenceAlias)
	if err != nil || !found {
		return false, err
	}
	batch, err := identityEvidenceCodec().Batch(IdentityEvidenceAlias, evidence, nil, []artifact.AliasBinding{artifact.AliasMoveFrom(IdentityEvidenceAlias, evidence.ID, nil)})
	if err != nil {
		return false, err
	}
	private, err := overgodb.Create(directory)
	if err != nil {
		return false, err
	}
	_, err = artifact.Publish(ctx, private, batch)
	return err == nil, errors.Join(err, private.Close())
}

// LoadMemo returns a memo seeded from the store's persisted identity
// evidence; an absent document yields an empty memo, the same cold start
// as before persistence existed, and an unreadable one an empty memo that
// says why (Unread). Every lookup still
// revalidates against the live stat, so loaded rows keep the exact
// claim: digest of these bytes as last read.
func LoadMemo(ctx context.Context, reader artifact.Reader) *Memo {
	memo := NewMemo()
	evidence, found, err := identityEvidenceCodec().Resolve(ctx, reader, IdentityEvidenceAlias)
	if err != nil {
		memo.unread = err
		return memo
	}
	if !found {
		return memo
	}
	// identityKey is a row's identity: its digest and kind.
	type identityKey struct {
		digest artifact.ID
		kind   string
	}
	// held are the identities a row recorded on this host holds.
	held := map[identityKey]bool{}
	for _, row := range evidence.Rows {
		memo.entries[row.Path+"\x00"+row.Kind] = memoEntry{
			identity: fileIdentity{id: row.Digest, size: row.Size, present: true},
			size:     row.StatSize,
			modified: time.Unix(0, row.ModifiedNS), version: row.Version,
		}
		if filepath.IsAbs(row.Path) {
			held[identityKey{row.Digest, row.Kind}] = true
		}
	}
	// No data root holds no models or checkpoints to find a Windows row's bytes in; one that cannot be read says why.
	localRoots := sync.OnceValues(func() (dataroot.Roots, error) {
		roots, _, err := dataroot.Held()
		return roots, err
	})
	// A Windows row read on another host is found where its bytes are now, by its trailing components under the data
	// root's models and checkpoints, if the live stat matches the recorded file version, so hundreds of
	// gigabytes of unchanged weights are not hashed again. One whose identity a row of this host holds is not looked
	// for: its bytes are found here already, and each LoadMemo had stat'ed about 2,266 absent paths for such rows,
	// which every m-reading test's record of its reads kept (SQA-735).
	for _, row := range evidence.Rows {
		if row.Version == "" || !artifact.IsWindowsDrivePath(row.Path) || filepath.IsAbs(row.Path) || held[identityKey{row.Digest, row.Kind}] {
			continue
		}
		entry := memo.entries[row.Path+"\x00"+row.Kind]
		roots, err := localRoots()
		if err != nil {
			memo.unread = err
			break
		}
		mapped := underModelRoots(row.Path, roots, func(candidate string) bool { return statMatches(candidate, entry) })
		if mapped == "" {
			continue
		}
		key := mapped + "\x00" + row.Kind
		if _, exists := memo.entries[key]; !exists {
			memo.entries[key] = entry
		}
	}
	memo.loaded = len(memo.entries)
	return memo
}

// statMatches says the file or model directory at candidate carries the file version entry was hashed
// under, a directory by its signature (Memo.Claim); one that cannot be read carries none.
func statMatches(candidate string, entry memoEntry) bool {
	v, err := modelartifact.ModelVersion(candidate)
	return err == nil && v != "" && v == entry.version
}

// RememberInventory publishes the identities an open already hashed, so the next open of these files claims them and
// reads nothing. A file that no longer stands at the version it was read under is not remembered.
func RememberInventory(ctx context.Context, repository artifact.Repository, inventory modelartifact.Inventory) error {
	memo := LoadMemo(ctx, repository)
	for _, location := range inventory.Locations {
		if location.Kind != artifact.LocationFile && location.Kind != artifact.LocationDirectory {
			continue
		}
		for _, component := range inventory.Components {
			if component.ID != location.Artifact {
				continue
			}
			info, err := os.Stat(location.Value)
			if err == nil && info.IsDir() {
				info, err = modelartifact.DirectorySignature(location.Value)
			}
			if err != nil {
				return err
			}
			version := modelartifact.SourceVersion(info)
			if slices.ContainsFunc(inventory.Claims, func(claim modelartifact.SourceClaim) bool {
				return claim.ID == component.ID && claim.Version != version
			}) {
				continue
			}
			memo.record(location.Value+"\x00"+component.ID.Kind().String(), info, fileIdentity{id: component.ID, size: component.Size, present: true})
		}
	}
	return PublishMemo(ctx, repository, memo)
}

// PublishMemo commits what memo hashed to the store and rebinds the alias: memo's identities are taken into the
// evidence the store holds now, loaded again, so a pass that published since memo was loaded keeps its identities too,
// and taken again where another publication came between (the alias's compare-and-set refuses it). A memo that hashed
// nothing since it was loaded publishes nothing, so interactive surfaces can call this after every catalog pass. Each
// publication had been the evidence its memo loaded with its own identities, and the later of two dropped what the
// earlier had hashed.
func PublishMemo(ctx context.Context, repository artifact.Repository, memo *Memo) error {
	if memo == nil {
		return nil
	}
	memo.mu.Lock()
	dirty := memo.dirty
	memo.mu.Unlock()
	if !dirty {
		return nil
	}
	for {
		merged := LoadMemo(ctx, repository)
		merged.absorb(memo)
		err := publishMemoRows(ctx, repository, merged)
		if errors.Is(err, overgodb.ErrAliasConflict) {
			continue
		}
		if err == nil {
			memo.mu.Lock()
			memo.dirty = false
			memo.mu.Unlock()
		}
		return err
	}
}

// publishMemoRows commits memo's identities as the identity evidence and moves the alias to it.
func publishMemoRows(ctx context.Context, repository artifact.Repository, memo *Memo) error {
	if memo == nil {
		return nil
	}
	memo.mu.Lock()
	dirty := memo.dirty
	rows := make([]identityRow, 0, len(memo.entries))
	for key, entry := range memo.entries {
		// An empty file is no row the evidence holds (validateIdentityEvidence): reading it again reads nothing.
		if !entry.identity.present || entry.identity.size == 0 {
			continue
		}
		path, kind, ok := strings.Cut(key, "\x00")
		if !ok {
			continue
		}
		rows = append(rows, identityRow{
			Path: path, Kind: kind, Digest: entry.identity.id, Size: entry.identity.size,
			StatSize: entry.size, ModifiedNS: entry.modified.UnixNano(), Version: entry.version,
		})
	}
	memo.mu.Unlock()
	if !dirty || len(rows) == 0 {
		return nil
	}
	slices.SortFunc(rows, func(a, b identityRow) int {
		return strings.Compare(a.Path+"\x00"+a.Kind, b.Path+"\x00"+b.Kind)
	})
	evidence, err := identityEvidenceCodec().New(IdentityEvidence{Rows: rows})
	if err != nil {
		return err
	}
	var previous *artifact.ID
	if current, bound, err := artifact.ResolveAlias(ctx, repository, IdentityEvidenceAlias); err != nil {
		return err
	} else if bound {
		if current == evidence.ID {
			return nil
		}
		previous = &current
	}
	batch, err := identityEvidenceCodec().Batch(
		"discovery/file-identities/"+evidence.ID.String(), evidence, nil,
		[]artifact.AliasBinding{artifact.AliasMoveFrom(IdentityEvidenceAlias, evidence.ID, previous)},
	)
	if err != nil {
		return err
	}
	_, err = artifact.Publish(ctx, repository, batch)
	if err == nil {
		memo.mu.Lock()
		memo.dirty = false
		memo.mu.Unlock()
	}
	return err
}
