package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/fsatomic/fsatomictest"
	"overgo/internal/mediacapability"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

// unreadWeights is how many bytes of a fixture's weights no write filled, a hole that dwarfs what a naming reads (the
// store and a GGUF's header, some 1.3 MB) and the readahead a read of the header pulls in after it (4 MiB at most on
// this machine's disks): a command that reads the weights pays for all of them but that readahead in its own reads.
const unreadWeights = 64 << 20

// TestNamingAModelReadsNoWeights holds every command that names a model whose identity the store's memo remembers,
// and loads nothing, to reading none of its weights: recipe status, policy, retire-orphan's naming of a model
// (taskModelInventory), and a measurement up to where a preflight stops (clioptions.Ready), of an inference model's
// GGUF (languageInventory) and of a capability model (discovery.Identified), the last as far as its load. A naming
// that made the weights resident had read them, whole, in each (SQA-789), as the hash it replaced had (SQA-756).
//
// The weights end in a hole the model was judged with, put out of memory before each command (fsatomictest.Evict), so
// a reading of them pays for the hole in this process's reads (/proc/self/io rchar), on a tmpfs, whose holes hold no
// page, as on a disk, all of it but what the kernel read ahead of the header (unreadLimit). The test runs alone, as
// the process's reads are all of its tests'.
func TestNamingAModelReadsNoWeights(t *testing.T) {
	ctx := t.Context()
	directory, path, _, _, _ := measuredFixtureHolding(t, unreadWeights)
	store := overgodbtest.Open(t, directory)
	_, _, err := discovery.RegisteredCatalog(ctx, store, discovery.CatalogBound, nil)
	testcheck.NoError(t, errors.Join(err, store.Close()))
	commands := []struct {
		name string
		run  func() error
	}{
		{"recipe status", func() error { return status(directory, path, recipe.TaskInference) }},
		{"recipe policy", func() error { return ensurePolicy(directory, path, recipe.TaskInference, "naming reads no weights") }},
		{"recipe retire-orphan's naming", func() error {
			store := testcheck.Must(overgodb.OpenReadOnly(directory))(t)
			_, err := taskModelInventory(ctx, store, path, recipe.TaskInference)
			return errors.Join(err, store.Close())
		}},
		{"recipe measure -task inference to its preflight", func() error {
			_, _, _, err := measuredRequest(ctx, directory, path)
			return err
		}},
	}
	limit := unreadLimit(t)
	for _, command := range commands {
		// What an earlier command left in memory, a later one would not pay for.
		testcheck.NoError(t, fsatomictest.Evict(path))
		if read := readBy(t, command.run); read >= limit {
			t.Errorf("%s read %d bytes naming a model its memo remembers, the %d unread bytes of its weights but what is read ahead of their header", command.name, read, limit)
		}
	}

	roots, created := overgodbtest.DataRoot(t)
	testcheck.NoError(t, created.Close())
	inventory := measuredModel(t, roots.Models)
	activateMeasured(t, roots.Store, recipe.TaskSeq2Seq, inventory, measuredContent(t, "overgo.seq2seq-input.v1", `{"text":"source","max_tokens":1}`))
	weights := filepath.Join(roots.Models, "model.safetensors")
	testcheck.NoError(t, os.WriteFile(weights, nil, 0o600))
	testcheck.NoError(t, os.Truncate(weights, unreadWeights))
	resolve := func(ctx context.Context, _ string, identify modelartifact.Identifier) (mediacapability.Source, error) {
		_, _, err := identify(ctx, weights, artifact.KindTensorSet)
		return mediacapability.Source{Inventory: inventory}, err
	}
	capabilityStore := testcheck.Must(overgodb.Open(roots.Store))(t)
	_, err = discovery.Identified(ctx, capabilityStore, "fixture-path", resolve)
	testcheck.NoError(t, errors.Join(err, capabilityStore.Close()))
	testcheck.NoError(t, fsatomictest.Evict(weights))
	loaded := errors.New("the model's load begins")
	execute := func(context.Context, artifact.Repository, string, modelrecipe.CapabilityEvidenceSelection, string) (any, error) {
		return nil, loaded
	}
	capability := mediacapability.Capability{Resolve: resolve, Execute: execute}
	if read := readBy(t, func() error {
		if err := measureCapability(ctx, roots.Store, "fixture-path", recipe.TaskSeq2Seq, capability, false); !errors.Is(err, loaded) {
			return fmt.Errorf("the measurement ended before its load: %w", err)
		}
		return nil
	}); read >= limit {
		t.Errorf("recipe measure of a capability model read %d bytes before its load, the %d unread bytes of its weights but what is read ahead", read, limit)
	}
}

// unreadLimit is how many bytes of the unread weights a reading of them pays for at least: all but the largest
// readahead a block device here takes (/sys/class/bdi/*/read_ahead_kb), which a read of the header just before them
// may have brought in. A tmpfs reads none ahead.
func unreadLimit(t *testing.T) int64 {
	t.Helper()
	settings := testcheck.Must(filepath.Glob("/sys/class/bdi/*/read_ahead_kb"))(t)
	var ahead int64
	for _, setting := range settings {
		kilobytes := testcheck.Must(os.ReadFile(setting))(t)
		ahead = max(ahead, testcheck.Must(strconv.ParseInt(strings.TrimSpace(string(kilobytes)), 10, 64))(t)<<10)
	}
	return unreadWeights - ahead
}

// readBy is how many bytes this process read through its files while run ran (processmeasure.ReadUse).
func readBy(t *testing.T, run func() error) int64 {
	t.Helper()
	before, _, err := processmeasure.ReadUse()
	testcheck.NoError(t, err)
	testcheck.NoError(t, run())
	after, _, err := processmeasure.ReadUse()
	testcheck.NoError(t, err)
	return int64(after.ReadBytes - before.ReadBytes)
}
