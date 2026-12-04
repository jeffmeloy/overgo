package mediacapability

import (
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/capabilityruntime"
	"overgo/internal/latentimage"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// answeredContext is cancelled from its limit-th question on, so a test stops
// source hashing part way through with no timer.
type answeredContext struct {
	context.Context
	asked, limit int
}

func (c *answeredContext) Err() error {
	if c.asked++; c.asked >= c.limit {
		return context.Canceled
	}
	return nil
}

// TestMOSSSourceInventoryCancels holds the shared image source to its request:
// a registration cancelled while the checkpoint's components are hashed stops
// there and publishes nothing, and the same source still resolves afterwards.
func TestMOSSSourceInventoryCancels(t *testing.T) {
	t.Parallel()
	root := testutil.ExtractTarGzip(t, filepath.Join("..", "..", "fixtures", "moss", "generator-compact.tar.gz"), "150c4263057d72476ef4399a442c2b7dbadcb955670232fc2ea869c71f07c5db")
	capability := Catalog[recipe.TaskImageGen]
	stopped := &answeredContext{Context: t.Context(), limit: 3}
	if _, err := capability.Resolve(stopped, root); !errors.Is(err, context.Canceled) {
		t.Fatal("cancellation lost", err)
	}
	if stopped.asked != stopped.limit {
		t.Fatal("hashing went on past its cancellation", stopped.asked)
	}
	if source, err := capability.Resolve(t.Context(), root); err != nil || len(source.Manifests) != 3 {
		t.Fatal("the source did not resolve after a cancelled attempt", err)
	}
}

// servedPictures is a store a picture by the installed Krea model is served
// from: the model's artifact and its profile.
type servedPictures struct {
	store     *overgodb.Store
	directory string
	execution modelrecipe.CapabilityEvidenceSelection
}

// request is one small picture's request: the prompt and the seed are what
// the test varies.
func (servedPictures) request(t *testing.T, prompt string, seed int64) string {
	t.Helper()
	raw := testcheck.Must(json.Marshal(latentimage.Request{Prompt: prompt, Width: 256, Height: 256, Steps: 8, Seed: seed, DynamicShiftMu: 1.15}))(t)
	return string(raw)
}

// serve serves one picture and gives what the request measured and the
// picture it made.
func (pictures servedPictures) serve(ctx context.Context, t *testing.T, service capabilityruntime.Executor, prompt string, seed int64) (capabilityruntime.Measured, latentimage.EncodedImage) {
	t.Helper()
	output := testcheck.Must(service(ctx, pictures.store, pictures.directory, pictures.execution, pictures.request(t, prompt, seed)))(t)
	measured, _ := output.(capabilityruntime.Measured)
	picture, ok := measured.Output.(latentimage.EncodedImage)
	if !ok {
		t.Fatalf("a served picture is %T", output)
	}
	return measured, picture
}

// pictureService makes a director of picture sessions of its own, closed
// when the test ends at the latest: the device memory of a session a test
// loads is the test's to give back, and two sessions of the model do not fit
// the device together.
func pictureService(t *testing.T) *pictureDirector {
	t.Helper()
	director := testcheck.Must(pictureSessions())(t)
	t.Cleanup(testutil.Closer(t, context.Background(), director))
	return director
}

// checkedContext is cancelled when its error has been asked for a number of
// times: a request's work asks at each tensor it places on the device, so the
// cancellation falls in the middle of that work, at the same place each run.
type checkedContext struct {
	context.Context
	cancel context.CancelFunc
	left   *int
}

func (ctx checkedContext) Err() error {
	if *ctx.left--; *ctx.left == 0 {
		ctx.cancel()
	}
	return ctx.Context.Err()
}

// catalogPictures is a store a picture by the model in root is served from,
// its recipe defined from the directory as the catalog defines it.
func catalogPictures(t *testing.T, root string) servedPictures {
	t.Helper()
	roots, store := overgodbtest.DataRoot(t)
	return catalogPicturesIn(t, store, roots.Models, root)
}

func catalogPicturesIn(t *testing.T, store *overgodb.Store, modelsDir, root string) servedPictures {
	t.Helper()
	staged := filepath.Join(modelsDir, filepath.Base(root))
	testcheck.NoError(t, filepath.WalkDir(root, func(path string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		dst := filepath.Join(staged, rel)
		if entry.IsDir() {
			return os.MkdirAll(dst, 0o700)
		}
		if err := os.Link(path, dst); err == nil {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		return os.WriteFile(dst, data, 0o600)
	}))
	source := testcheck.Must(Catalog[recipe.TaskImageGen].Resolve(t.Context(), staged))(t)
	definition, facts, err := source.Define(source.Inventory.Manifest.ID)
	testcheck.NoError(t, err)
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	batch := testcheck.Must(source.Inventory.Batch(t.Name()))(t)
	batch.Contents = append(batch.Contents, facts...)
	batch.Manifests = append(batch.Manifests, source.Manifests...)
	testcheck.NoError(t, modelrecipe.PublishFacts(t.Context(), store, batch))
	return servedPictures{store: store, directory: staged, execution: modelrecipetest.CandidateExecution(t, store, program)}
}
