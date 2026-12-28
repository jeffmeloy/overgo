package dataset

import (
	"context"
	"fmt"
	"io/fs"
	"path/filepath"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
)

// Curation and the catalog use the same two roles. A role by itself confers no rights.
const (
	UseTrain = "train"
	UseEval  = "eval"
)

func ValidSourceUse(use string) bool { return use == UseTrain || use == UseEval }

// CatalogSource is supplied evidence for one exact registration. Keeping it separate
// from the v1 documents lets old readers reproduce their canonical bytes and IDs.
type CatalogSource struct {
	Name               string      `json:"name"`
	Dataset            artifact.ID `json:"dataset"`
	Inventory          artifact.ID `json:"inventory,omitzero"`
	Source             string      `json:"source"`
	Terms              string      `json:"terms"`
	Use                string      `json:"use"`
	TrainingPermitted  bool        `json:"training_permitted"`
	TrainingProhibited bool        `json:"training_prohibited"`
}

// CatalogAudit counts names for publication and terms, distinct versions for files.
// Evidence describes the supplied declarations and observations, never admission.
type CatalogAudit struct {
	CatalogCoverage
	Aliases          int                     `json:"aliases"`
	MissingTerms     int                     `json:"missing_terms"`
	Files            FileAudit               `json:"files"`
	Sources          []SourceAudit           `json:"sources"`
	Unregistered     []string                `json:"unregistered"`
	CandidateCatalog *artifact.ID            `json:"candidate_catalog,omitempty"`
	Candidates       []RegistrationCandidate `json:"registration_candidates"`
	MissingRequired  []string                `json:"missing_required"`
	Manifest         ManifestAudit           `json:"manifest"`
	RolePlay         []ConversationAudit     `json:"role_play"`
}

type SourceAudit struct {
	Name             string         `json:"name"`
	AliasOf          string         `json:"alias_of,omitempty"`
	Declaration      *CatalogSource `json:"declaration,omitempty"`
	Bound            bool           `json:"bound"`
	TrainingEvidence bool           `json:"training_evidence"`
	Files            FileAudit      `json:"files"`
	RecordAudit
}

type RecordAudit struct {
	FirstProblem string `json:"first_problem,omitempty"`
	Canaries     int    `json:"canaries,omitempty"`
	Records      int    `json:"records,omitempty"`
	Excluded     int    `json:"excluded,omitempty"`
	SHA256       string `json:"sha256,omitempty"`
}

type FileAudit struct {
	Verified     int `json:"verified"`
	Unpinned     int `json:"unpinned"`
	Missing      int `json:"missing"`
	MetadataOnly int `json:"metadata_only"`
	Changed      int `json:"changed"`
	Added        int `json:"added"`
}

func (files FileAudit) matches(entry CatalogEntry) bool {
	return files == (FileAudit{Verified: int(entry.Files)})
}

// AuditCatalog compares the published inventories with disk. It opens no writer.
// An unavailable version still counts its missing files. Missing digests are an
// independent count, never evidence of a match even if size and mtime agree.
func AuditCatalog(ctx context.Context, reader artifact.Reader, root string, declarations []CatalogSource) (CatalogAudit, error) {
	var report CatalogAudit
	claims := make(map[string]*CatalogSource)
	prohibited := make(map[artifact.ID]bool)
	declared := make(map[artifact.ID]bool)
	keys := conversationKeys{}
	for _, s := range declarations {
		if !ValidName(s.Name) || !s.Dataset.Valid() || !s.Inventory.Valid() || claims[s.Name] != nil || s.Use != "" && !ValidSourceUse(s.Use) {
			return report, fmt.Errorf("dataset: invalid or repeated declaration for %q", s.Name)
		}
		claims[s.Name] = &s
		declared[s.Dataset] = true
		if s.TrainingProhibited || s.Use == UseEval || ProhibitedTerms(s.Terms) {
			prohibited[s.Dataset] = true
		}
	}
	seen := make(map[artifact.ID]int)
	var err error
	report.CatalogCoverage, err = inspectCatalog(ctx, reader, func(row CatalogCoverageEntry, inv Inventory) error {
		entry := row.Entry
		claim := claims[entry.Name]
		delete(claims, entry.Name)
		source := SourceAudit{Name: entry.Name, Declaration: claim}
		source.Bound = claim != nil && row.Status == CatalogEntryPublished && claim.Dataset == entry.Dataset && claim.Inventory == entry.Inventory
		terms := source.Bound && knownFact(claim.Terms)
		if !terms {
			report.MissingTerms++
		}
		if row.Status == CatalogEntryPublished {
			if index, ok := seen[entry.Dataset]; ok {
				first := report.Sources[index]
				source.AliasOf, source.Files, source.RecordAudit = first.Name, first.Files, first.RecordAudit
				report.Aliases++
			} else {
				seen[entry.Dataset] = len(report.Sources)
				if err := source.inspectFiles(ctx, row, inv, declared[entry.Dataset], keys.forSource(row)); err != nil {
					return err
				}
				report.Files.Verified += source.Files.Verified
				report.Files.Unpinned += source.Files.Unpinned
				report.Files.Missing += source.Files.Missing
				report.Files.MetadataOnly += source.Files.MetadataOnly
				report.Files.Changed += source.Files.Changed
				report.Files.Added += source.Files.Added
			}
		}
		source.TrainingEvidence = terms && knownFact(claim.Source) && claim.Use == UseTrain && claim.TrainingPermitted && !prohibited[entry.Dataset] &&
			source.Excluded == 0 && source.Canaries == 0 && entry.Files > 0 && source.Files.matches(entry)
		report.Sources = append(report.Sources, source)
		return nil
	})
	if err != nil {
		return CatalogAudit{}, err
	}
	for name := range claims {
		return CatalogAudit{}, fmt.Errorf("dataset: declaration for unregistered name %q", name)
	}
	report.RolePlay = keys.compare()
	if err := report.inspectRoot(ctx, root); err != nil {
		return CatalogAudit{}, err
	}
	return report, nil
}

// ProhibitedTerms recognizes explicit publisher restrictions on training.
func ProhibitedTerms(terms string) bool {
	switch strings.ToLower(strings.Join(strings.Fields(strings.NewReplacer("_", " ", "-", " ").Replace(terms)), "-")) {
	case "do-not-train", "no-training", "no-train", "training-prohibited", "eval-only", "evaluation-only", "prohibited":
		return true
	}
	return false
}

func knownFact(value string) bool {
	return ValidName(value) && !strings.EqualFold(value, legacyUnknownFact)
}

func (s *SourceAudit) inspectFiles(ctx context.Context, row CatalogCoverageEntry, inv Inventory, declared bool, keys map[string]bool) error {
	pending := make(map[string]InventoryFile, len(inv.Files))
	for _, file := range inv.Files {
		if !artifact.ValidHexDigest(file.Digest) {
			s.Files.Unpinned++
		}
		pending[file.Path] = file
	}
	if row.Available {
		err := dataroot.WalkData(dataroot.ReadPath(row.Location), func(path string, entry fs.DirEntry, err error) error {
			if err != nil || entry.IsDir() {
				return err
			}
			if err := ctx.Err(); err != nil {
				return err
			}
			name := entry.Name()
			if path != row.Location {
				relative, err := filepath.Rel(row.Location, path)
				if err != nil {
					return err
				}
				name = filepath.ToSlash(relative)
			}
			file, ok := pending[name]
			if !ok {
				s.Files.Added++
				return nil
			}
			delete(pending, name)
			info, err := entry.Info()
			if err != nil {
				return err
			}
			if !info.Mode().IsRegular() || uint64(info.Size()) != file.Bytes {
				s.Files.Changed++
				return nil
			}
			pinned := artifact.ValidHexDigest(file.Digest)
			if !pinned && file.ModifiedUnix != 0 && info.ModTime().Unix() != file.ModifiedUnix {
				s.Files.MetadataOnly++
			}
			var digest string
			extension := strings.ToLower(filepath.Ext(path))
			if keys != nil || row.Entry.Name == "qpqa_sharegpt" || declared && (extension == ".json" || extension == ".jsonl") {
				digest, err = s.readConversations(ctx, path, keys)
			} else if pinned {
				digest, err = HashFile(path)
			}
			if err != nil {
				return err
			}
			if row.Entry.Files == 1 {
				s.SHA256 = digest
			}
			if pinned {
				if strings.EqualFold(digest, file.Digest) {
					s.Files.Verified++
				} else {
					s.Files.Changed++
				}
			}
			return nil
		})
		if err != nil {
			return err
		}
	}
	s.Files.Missing = len(pending)
	return nil
}

// CheckTrainingUse validates all active bindings of a registered version.
// Local selections can be identified by bytes alone. Any explicit restriction
// still applies across aliases and a stale registration cannot become raw data.
func CheckTrainingUse(ctx context.Context, reader artifact.Reader, source artifact.ID, claims []CatalogSource) (artifact.ID, error) {
	catalog, found, err := ResolveCatalog(ctx, reader)
	if err != nil {
		return artifact.ID{}, err
	}
	if found && catalog.Type != TypeCatalog {
		return artifact.ID{}, fmt.Errorf("training input: active dataset catalog has type %s", catalog.Type)
	}
	bindings := map[string]CatalogEntry{}
	for _, entry := range catalog.Catalog {
		if entry.Dataset != source {
			continue
		}
		target, ok, err := reader.ResolveAlias(ctx, registeredAlias(entry.Name))
		if err != nil {
			return artifact.ID{}, err
		}
		if !ok || target != source {
			return artifact.ID{}, fmt.Errorf("training input: %s differs from its registered dataset", entry.Name)
		}
		inventory, status, detail := validateCatalogEntry(ctx, reader, entry)
		if status != CatalogEntryPublished || len(inventory.Files) == 0 {
			return artifact.ID{}, fmt.Errorf("training input: %s lacks a published inventory: %s", entry.Name, detail)
		}
		for _, file := range inventory.Files {
			if !artifact.ValidHexDigest(file.Digest) {
				return artifact.ID{}, fmt.Errorf("training input: %s is not pinned by its inventory", file.Path)
			}
		}
		bindings[entry.Name] = entry
	}
	if len(bindings) == 0 {
		desc, ok, err := reader.Artifact(ctx, source)
		if err != nil {
			return artifact.ID{}, err
		}
		if ok && desc.Schema == Schema {
			doc, ok, err := Load(ctx, reader, source)
			if err != nil {
				return artifact.ID{}, err
			}
			if !ok || doc.Type == TypeVersion && len(doc.Assets) == 1 && doc.Assets[0].Name == InventoryAssetName {
				return artifact.ID{}, fmt.Errorf("training input: no active inventory for %s", source)
			}
		}
	}
	for _, claim := range claims {
		entry, bound := bindings[claim.Name]
		if claim.Dataset != source && !bound {
			continue
		}
		if !ValidName(claim.Name) || !knownFact(claim.Source) || !knownFact(claim.Terms) || claim.Use != UseTrain || !claim.TrainingPermitted || claim.TrainingProhibited || ProhibitedTerms(claim.Terms) {
			return artifact.ID{}, fmt.Errorf("training input: %s lacks permission for %s", claim.Name, source)
		}
		if (len(bindings) > 0 || claim.Inventory.Valid()) && (!bound || claim.Dataset != source || entry.Inventory != claim.Inventory) {
			return artifact.ID{}, fmt.Errorf("training input: %s differs from its registered dataset or inventory", claim.Name)
		}
	}
	return catalog.ID, nil
}
