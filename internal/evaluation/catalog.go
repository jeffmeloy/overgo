package evaluation

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/strictjson"
)

const (
	benchmarkCatalogMediaType = "application/vnd.overgo.benchmark-catalog+json"
	benchmarkCatalogSchema    = "overgo/benchmark-catalog/v1"
	benchmarkCatalogAlias     = "evaluation/catalogs/active"
)

var benchmarkCatalogCodec = sync.OnceValue(func() artifact.DocumentCodec[benchmarkCatalog] {
	return artifact.JSONDocumentCodec(
		"benchmark catalog", artifact.KindDataset, benchmarkCatalogMediaType, benchmarkCatalogSchema,
		canonicalizeBenchmarkCatalog, func(value benchmarkCatalog) artifact.ID { return value.ID },
		func(value *benchmarkCatalog, id artifact.ID) { value.ID = id },
	)
})

type benchmarkDeclaration struct {
	Name       string                      `json:"name"`
	Dataset    artifact.ID                 `json:"dataset,omitzero"`
	Parameters artifact.ID                 `json:"parameters,omitzero"`
	Path       string                      `json:"path"`
	Spec       dataset.BenchmarkImportSpec `json:"spec"`
}

type benchmarkManifest struct {
	Datasets []benchmarkDeclaration `json:"datasets"`
}

type benchmarkEntry struct {
	Name       string      `json:"name"`
	Split      string      `json:"split"`
	Dataset    artifact.ID `json:"dataset"`
	Profile    artifact.ID `json:"profile"`
	Parameters artifact.ID `json:"parameters,omitzero"`
}

type benchmarkCatalog struct {
	ID      artifact.ID      `json:"-"`
	Version uint16           `json:"version"`
	Entries []benchmarkEntry `json:"entries"`
}

func CatalogLocalBenchmarks(ctx context.Context, repository artifact.Repository, manifestPath string) (artifact.ID, error) {
	if ctx == nil || repository == nil {
		return artifact.ID{}, errors.New("evaluation: benchmark catalog repository is absent")
	}
	data, err := os.ReadFile(dataroot.ReadPath(manifestPath))
	if err != nil {
		return artifact.ID{}, err
	}
	var manifest benchmarkManifest
	if err := strictjson.DecodeBytes(data, &manifest); err != nil {
		return artifact.ID{}, err
	}
	if len(manifest.Datasets) == 0 {
		return artifact.ID{}, errors.New("evaluation: benchmark catalog is empty")
	}
	return catalogBenchmarkDeclarations(ctx, repository, filepath.Dir(manifestPath), manifest.Datasets)
}

// catalogBenchmarkDeclarations imports every declaration and publishes
// the active catalog; an empty base requires absolute paths (the cache
// scan derives them), a manifest base anchors relative ones.
func catalogBenchmarkDeclarations(
	ctx context.Context,
	repository artifact.Repository,
	base string,
	declarations []benchmarkDeclaration,
) (artifact.ID, error) {
	standing := map[string]benchmarkEntry{}
	var previous artifact.ID
	exists := false
	catalog := benchmarkCatalog{Version: artifact.InitialDocumentVersion, Entries: make([]benchmarkEntry, 0, len(declarations))}
	// Publishing merges onto the standing catalog: a DNA corpus import
	// must not evict the lm_eval entries, and re-imports overwrite their
	// own names. Entries whose name a new declaration carries drop here
	// and re-enter from the fresh import below.
	if currentID, bound, err := artifact.ResolveAlias(ctx, repository, benchmarkCatalogAlias); err != nil {
		return artifact.ID{}, err
	} else if bound {
		previous, exists = currentID, true
		current, found, err := benchmarkCatalogCodec().Read(ctx, repository, currentID)
		if err != nil || !found {
			return artifact.ID{}, errors.Join(err, errors.New("evaluation: standing benchmark catalog is unreadable"))
		}
		replaced := make(map[string]bool, len(declarations))
		for _, declaration := range declarations {
			replaced[strings.TrimSpace(declaration.Name)] = true
		}
		for _, entry := range current.Entries {
			standing[entry.Name] = entry
			if !replaced[entry.Name] {
				catalog.Entries = append(catalog.Entries, entry)
			}
		}
	}
	for _, declaration := range declarations {
		name := strings.TrimSpace(declaration.Name)
		if name == "" {
			return artifact.ID{}, errors.New("evaluation: invalid benchmark declaration")
		}
		imported, err := benchmarkImportForDeclaration(ctx, repository, base, declaration)
		if err != nil {
			return artifact.ID{}, err
		}
		parameters := declaration.Parameters
		if prior, present := standing[name]; present && prior.Dataset == imported.ID && parameters.Kind() == artifact.KindInvalid {
			parameters = prior.Parameters
		}
		parameters, err = publishIFEvalParameterFile(ctx, repository, ifevalParameterFile, imported, parameters)
		if err != nil {
			return artifact.ID{}, err
		}
		if parameters.Kind() != artifact.KindInvalid {
			if _, err := readIFEvalParameters(ctx, repository, imported, parameters); err != nil {
				return artifact.ID{}, err
			}
		}
		catalog.Entries = append(catalog.Entries, benchmarkEntry{
			Name: name, Split: imported.Spec.Split, Dataset: imported.ID, Profile: imported.Profile, Parameters: parameters,
		})
	}
	catalog, err := benchmarkCatalogCodec().New(catalog)
	if err != nil {
		return artifact.ID{}, err
	}
	if exists && previous == catalog.ID {
		return catalog.ID, nil
	}
	var parents []artifact.ID
	for _, entry := range catalog.Entries {
		parents = append(parents, entry.Dataset)
		if entry.Parameters.Kind() != artifact.KindInvalid {
			parents = append(parents, entry.Parameters)
		}
	}
	alias := artifact.AliasMove(benchmarkCatalogAlias, catalog.ID, previous)
	batch, err := benchmarkCatalogCodec().Batch(
		"evaluation/catalog/"+catalog.ID.String(), catalog,
		artifact.DependencyLineage(catalog.ID, parents...), []artifact.AliasBinding{alias},
	)
	if err != nil {
		return artifact.ID{}, err
	}
	if _, err := artifact.CommitBatch(ctx, repository, batch); err != nil {
		return artifact.ID{}, err
	}
	return catalog.ID, nil
}

func canonicalizeBenchmarkCatalog(catalog *benchmarkCatalog) error {
	if catalog == nil || catalog.Version != artifact.InitialDocumentVersion || len(catalog.Entries) == 0 {
		return errors.New("evaluation: invalid benchmark catalog")
	}
	sort.Slice(catalog.Entries, func(i, j int) bool {
		if catalog.Entries[i].Name != catalog.Entries[j].Name {
			return catalog.Entries[i].Name < catalog.Entries[j].Name
		}
		return catalog.Entries[i].Split < catalog.Entries[j].Split
	})
	for index, entry := range catalog.Entries {
		if strings.TrimSpace(entry.Name) != entry.Name || entry.Name == "" || strings.TrimSpace(entry.Split) != entry.Split ||
			(entry.Parameters.Kind() != artifact.KindInvalid && entry.Parameters.Kind() != artifact.KindProfile) ||
			entry.Split == "" || entry.Dataset.Kind() != artifact.KindDataset || entry.Profile.Kind() != artifact.KindProfile ||
			index > 0 && catalog.Entries[index-1].Name == entry.Name && catalog.Entries[index-1].Split == entry.Split {
			return errors.New("evaluation: invalid benchmark catalog entry")
		}
	}
	return nil
}

func localBenchmarkPath(base, relative string) (string, error) {
	relative = filepath.Clean(strings.TrimSpace(relative))
	if relative == "." || filepath.IsAbs(relative) || !filepath.IsLocal(relative) {
		return "", errors.New("evaluation: benchmark path is not local")
	}
	return filepath.Join(base, relative), nil
}

func benchmarkImportForDeclaration(ctx context.Context, repository artifact.Repository, base string, declaration benchmarkDeclaration) (dataset.BenchmarkImport, error) {
	if declaration.Dataset.Kind() != artifact.KindInvalid {
		if declaration.Path != "" || !reflect.DeepEqual(declaration.Spec, dataset.BenchmarkImportSpec{}) {
			return dataset.BenchmarkImport{}, errors.New("evaluation: benchmark declaration combines an existing dataset and import inputs")
		}
		imported, found, err := dataset.ReadBenchmarkImport(ctx, repository, declaration.Dataset)
		if err != nil || !found {
			return imported, errors.Join(err, fmt.Errorf("evaluation: declared dataset %s is absent", declaration.Dataset))
		}
		return imported, nil
	}
	path := declaration.Path
	if base != "" {
		var err error
		path, err = localBenchmarkPath(base, path)
		if err != nil {
			return dataset.BenchmarkImport{}, err
		}
	}
	if base == "" && !filepath.IsAbs(path) {
		return dataset.BenchmarkImport{}, errors.New("evaluation: benchmark path must be absolute")
	}
	return dataset.ImportBenchmark(ctx, repository, path, declaration.Spec)
}

// VisitScoredInputs checks every bound suite and every direct import at the
// same store head. A catalog can be absent in a new private training store.
func VisitScoredInputs(ctx context.Context, reader *overgodb.HeadRead, visit func(dataset.BenchmarkImport, dataset.BenchmarkRecord) error) (artifact.ID, error) {
	catalog, _, err := benchmarkCatalogCodec().Resolve(ctx, reader, benchmarkCatalogAlias)
	if err != nil {
		return artifact.ID{}, err
	}
	bound := make(map[artifact.ID][]benchmarkEntry)
	for _, entry := range catalog.Entries {
		bound[entry.Dataset] = append(bound[entry.Dataset], entry)
	}
	// Collect IDs before opening any record. The document visitor holds a read lock.
	var ids []artifact.ID
	_, err = reader.VisitDocuments(ctx, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{dataset.BenchmarkImportContract()}, Order: overgodb.DocumentOldestFirst,
	}, func(view overgodb.DocumentView) error {
		ids = append(ids, view.Content.Descriptor.ID)
		return nil
	})
	if err != nil {
		return artifact.ID{}, err
	}
	for _, id := range ids {
		imported, ok, err := dataset.ReadBenchmarkImport(ctx, reader, id)
		if err != nil || !ok {
			return artifact.ID{}, errors.Join(err, fmt.Errorf("evaluation: missing benchmark import %s", id))
		}
		for _, entry := range bound[id] {
			if imported.Profile != entry.Profile || imported.Spec.Split != entry.Split {
				return artifact.ID{}, fmt.Errorf("evaluation: invalid import %s", entry.Name)
			}
		}
		delete(bound, id)
		if err := visitBenchmarkRecords(ctx, reader, imported, func(record dataset.BenchmarkRecord) error {
			return visit(imported, record)
		}); err != nil {
			return artifact.ID{}, err
		}
	}
	for _, entries := range bound {
		return artifact.ID{}, fmt.Errorf("evaluation: missing benchmark import %s", entries[0].Name)
	}
	return catalog.ID, nil
}

func visitBenchmarkRecords(ctx context.Context, reader artifact.Reader, imported dataset.BenchmarkImport, visit func(dataset.BenchmarkRecord) error) error {
	for i, key := range imported.Records {
		if err := ctx.Err(); err != nil {
			return err
		}
		record, ok, err := dataset.ReadBenchmarkRecord(ctx, reader, key)
		if err != nil || !ok || record.Profile != imported.Profile || record.Ordinal != uint64(i) {
			return errors.Join(err, fmt.Errorf("evaluation: invalid record %s/%d", imported.ID, i))
		}
		if err := visit(record); err != nil {
			return err
		}
	}
	return nil
}
