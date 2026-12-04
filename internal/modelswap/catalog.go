//overgo:runtime-inputs caller

package modelswap

import (
	"context"
	"errors"
	"path/filepath"
	"sync"

	"overgo/internal/discovery"
	"overgo/internal/overgodb"
	"overgo/internal/remoteprovider"
)

// CatalogResolver resolves model names against the store's servable
// capability catalog: the store is the configuration, never a config
// file. Names match the artifact's on-disk basename with or without
// its extension, or the model identity itself.
type CatalogResolver struct {
	// Store is borrowed from the proxy and refreshed before catalog access.
	Store *overgodb.Store
	// Limit bounds the catalog listing.
	Limit int

	mu   sync.Mutex
	memo *discovery.Memo
}

func (r *CatalogResolver) refresh(ctx context.Context) error {
	if r.Store == nil {
		return errors.New("model catalog: repository is required")
	}
	if err := r.Store.Refresh(ctx); err != nil {
		return err
	}
	if r.memo == nil {
		memo := discovery.LoadMemo(ctx, r.Store)
		// A canceled load must not replace persisted identities with a cold memo.
		if err := ctx.Err(); err != nil {
			return err
		}
		r.memo = memo
	}
	return nil
}

// SetKey places a hosted provider's key in this process for the model the
// reference names in the refreshed catalog.
func (r *CatalogResolver) SetKey(ctx context.Context, reference, key string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.refresh(ctx); err != nil {
		return err
	}
	_, err := remoteprovider.SetKey(ctx, r.Store, r.Limit, reference, key)
	return err
}

// Catalog lists every model present and every activation for the idle shell's picker. The
// retained view refreshes so declarations made by other processes appear.
func (r *CatalogResolver) Catalog(ctx context.Context) ([]discovery.CatalogEntry, bool, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.refresh(ctx); err != nil {
		return nil, false, err
	}
	return discovery.ModelCatalog(ctx, r.Store, r.memo)
}

// Resolve maps one requested name to a launchable servable. A name the
// refreshed catalog resolves committed activations and retirements.
func (r *CatalogResolver) Resolve(ctx context.Context, name string) (Servable, bool, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.refresh(ctx); err != nil {
		return Servable{}, false, err
	}
	entries, truncated, err := discovery.ModelCatalog(ctx, r.Store, r.memo)
	if err != nil {
		return Servable{}, false, err
	}
	return matchServable(entries, truncated, name)
}

func matchServable(entries []discovery.CatalogEntry, truncated bool, name string) (Servable, bool, error) {
	entry, found, err := discovery.MatchReference(entries, truncated, name)
	if err != nil || !found {
		return Servable{}, found, err
	}
	return Servable{Name: filepath.Base(entry.Location), Location: entry.Location, Model: entry.Model.String()}, true, nil
}
