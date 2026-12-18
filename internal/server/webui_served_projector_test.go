package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/modelswap"
	"overgo/internal/processcontrol"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"overgo/internal/verifycmd"
)

// TestModelJourneyServedProjector proves that a model whose store declares a
// projector serves image input through the swap proxy with no -mmproj on
// any command line (professional GUI campaign, gui-serve-projectors): the
// server resolves the active projection recipe's bytes itself, and the
// capability document the front page derives from reports the image
// modality. The smallest model that serves a projector is served from a store
// of the test's own in which it and its projector are activated; without a
// buildable server the check reports UNAVAILABLE. It serves a model, so it
// runs in the lane's journey mode with the serving owners, not with every
// server suite.
func TestModelJourneyServedProjector(t *testing.T) {
	t.Parallel()
	if os.Getenv(clioptions.ModelJourneyEnvironment) != "1" {
		testskip.NotApplicable(t, "a served model runs in the model-journey lane")
	}
	if !dataroot.RealDataTests {
		t.Fatalf("served projector unavailable: a model journey reads the live data root's models, which only a binary built with -tags %s opens, as the model-journey lane builds it", verifycmd.CycleTags)
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		t.Fatalf("served projector unavailable: %v", err)
	}
	ctx := t.Context()
	// The smallest model that serves a projector, Unlimited-OCR's conversion, and its projector, activated from their own
	// files in a store of the test's own: the live store's catalog had chosen it and its server had served the live
	// store (store-pins/activated-store).
	converted := filepath.Join(roots.Checkpoints, dataroot.ConversionDirectory)
	location, projectorPath := filepath.Join(converted, "Unlimited-OCR-bf16.gguf"), filepath.Join(converted, "Unlimited-OCR-mmproj-bf16.gguf")
	name := filepath.Base(location)
	served, repository := activated.Root(t)
	activated.Inference(t, repository, location, projectorPath, "")
	binary := filepath.Join(t.TempDir(), "overgo-server.exe")
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path: "go", Args: []string{"build", "-o", binary, "overgo/cmd/server"}, Stdout: os.Stderr, Stderr: os.Stderr,
	})
	if err != nil || receipt.ExitCode != 0 {
		t.Fatalf("served projector unavailable: the server binary did not build: %v (exit %d)", err, receipt.ExitCode)
	}
	t.Logf("served projector: model %s at %s, declared projector %s", name, location, projectorPath)
	supervisor := testcheck.Must(modelswap.New(modelswap.ServerLauncher{Binary: binary, Store: served.Store, Dir: filepath.Dir(served.Store)}, 0))(t)
	defer supervisor.Close()
	proxy := &modelswap.Proxy{
		Supervisor: supervisor, Resolver: &modelswap.CatalogResolver{Store: repository, Limit: 256},
		Default: modelswap.Servable{Name: name, Location: location},
	}
	front := httptest.NewServer(proxy)
	defer front.Close()

	var document struct {
		Model struct {
			Modalities map[string]bool `json:"modalities"`
			Media      struct {
				Accept   []string          `json:"accept"`
				Refusals map[string]string `json:"refusals"`
			} `json:"media"`
		} `json:"model"`
	}
	// The proxy admits the request once the served child has announced its
	// listener, so one request reads the capability document.
	request := testcheck.Must(http.NewRequestWithContext(ctx, http.MethodGet, front.URL+"/workspace/manifest", nil))(t)
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatalf("the capability document did not answer: %v", err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(response.Body)
		t.Fatalf("the capability document answered %d: %s", response.StatusCode, body)
	}
	testcheck.NoError(t, json.NewDecoder(response.Body).Decode(&document))
	if !document.Model.Modalities["image"] {
		t.Fatalf("the served model %s refuses images although the store declares its projector: refusals=%v accept=%v",
			name, document.Model.Media.Refusals, document.Model.Media.Accept)
	}
	t.Logf("served projector: %s accepts %v", name, document.Model.Media.Accept)
}
