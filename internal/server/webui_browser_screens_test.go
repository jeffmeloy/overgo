package server

import (
	"net/http/httptest"
	"os"
	"testing"

	"overgo/internal/inference"
	"overgo/internal/overgodbtest"
	"overgo/internal/remoteprovider"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
	"overgo/internal/webuilane/chromium"
)

// screensGenerator serves the recipe fixture from a model file that exists.
type screensGenerator struct {
	*recipeInspectorGenerator
	path string
}

func (g screensGenerator) ModelProperties() inference.ModelProperties {
	properties := g.recipeInspectorGenerator.ModelProperties()
	properties.Path = g.path
	return properties
}

// TestWebUIBrowserScreens captures every workbench tab and the model
// picker at desktop and phone sizes over the fixture page and audits each
// state's layout; with OVERGO_WEBUI_LANE_SCREENS set the captures are
// written there as PNGs for a reader. A finding fails the test: the
// layout audit holds at zero, and so does every tab's mount (no error
// banner in its panel, no page error).
func TestWebUIBrowserScreens(t *testing.T) {
	// Serial: it sets the process environment's OVERGO_SCREENS_TEST_KEY, the key of the hosted provider the picker lists.
	requireWebUILane(t, "browser screens run through cmd/webui-lane")
	browserPath := testcheck.Must(chromium.Find(os.Getenv("OVERGO_BROWSER")))(t)
	t.Setenv("OVERGO_SCREENS_TEST_KEY", "screens-key")
	handler := screensHandler(t)
	defer handler.Close()
	httpServer := httptest.NewServer(handler)
	defer httpServer.Close()
	ctx := t.Context()
	browser := testcheck.Must(webuilane.Open(ctx, browserPath, httpServer.URL+"/"))(t)
	defer browser.Close()
	_, findings, err := webuilane.CaptureStates(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"))
	testcheck.NoError(t, err)
	for _, finding := range findings {
		t.Error(finding)
	}
}

// screensHandler is the fixture page every tab mounts on: a store that holds a hosted provider, so the Library lists
// a model and its controls, served by a model whose file exists, so the Tensors tab measures it rather than failing
// to open it. The provider's key is a test's own to set: the fixture changes nothing the process shares, so a test
// that needs no key runs in parallel.
func screensHandler(t *testing.T) *Handler {
	t.Helper()
	repository := overgodbtest.Open(t, t.TempDir())
	if _, err := remoteprovider.Declare(t.Context(), repository, remoteprovider.Provider{
		Name: "screens", Endpoint: "https://screens.example/api/v1", KeyEnvironment: "OVERGO_SCREENS_TEST_KEY", Model: "vendor/screens-model",
	}, transcriptionHTTPCommit); err != nil {
		t.Fatal(err)
	}
	return newTestHandlerForRepository(t, repository, screensGenerator{recipeInspectorGenerator: responseRecipeGenerator(t, &fakeGenerator{}), path: writeTensorFixture(t)})
}
