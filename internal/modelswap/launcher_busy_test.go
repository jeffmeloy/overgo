package modelswap

import (
	"errors"
	"fmt"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestMain(m *testing.M) {
	if mode := os.Getenv("OVERGO_TEST_CHILD_STARTUP"); mode != "" {
		clioptions.Main(func() error {
			if mode == "busy" {
				return fmt.Errorf("load device: %w", processcontrol.ErrResourceBusy)
			}
			if mode == "memory" {
				// The served child types its allocation failure (cmd/server deviceStartupError); text is deliberately unrelated.
				return fmt.Errorf("controlled allocation diagnostic: %w", processcontrol.ErrDeviceMemory)
			}
			if mode == "misleading-text" {
				return errors.New("out of memory; physical resource is already reserved")
			}
			if mode == "arguments" {
				// Records the launch arguments for the forwarding test, then fails like an unloadable model.
				if err := os.WriteFile(os.Getenv("OVERGO_TEST_ARGUMENT_RECORD"), []byte(strings.Join(os.Args[1:], "\n")), clioptions.PrivateFileMode); err != nil {
					return err
				}
				return errors.New("arguments recorded")
			}
			if mode == "claim" {
				// Records the claim on the card the child was started with, then fails like an unloadable model.
				if err := os.WriteFile(os.Getenv("OVERGO_TEST_ARGUMENT_RECORD"), []byte(os.Getenv(processcontrol.CardClaimEnvironment)), clioptions.PrivateFileMode); err != nil {
					return err
				}
				return errors.New("claim recorded")
			}
			return errors.New("invalid model bytes")
		})
		return
	}
	os.Exit(m.Run())
}

func TestModelSwapStartupBusy(t *testing.T) {
	for mode, code := range map[string]string{"busy": "resource_busy", "memory": "insufficient_memory", "invalid": "model_load_failed", "misleading-text": "model_load_failed"} {
		t.Run(mode, func(t *testing.T) {
			t.Setenv("OVERGO_TEST_CHILD_STARTUP", mode)
			supervisor := testcheck.Must(New(ServerLauncher{Binary: os.Args[0], Store: t.TempDir()}, 0))(t)
			defer supervisor.Close()
			proxy := &Proxy{Supervisor: supervisor, Resolver: mapResolver{"fixture": {Name: "fixture", Location: "fixture.gguf"}}}
			for range 2 { // Refusal releases the startup owner so an explicit retry can run.
				response := httptest.NewRecorder()
				proxy.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "http://localhost/health?swap=fixture", nil))
				if response.Code != http.StatusServiceUnavailable {
					t.Fatalf("startup = %d %s", response.Code, response.Body)
				}
				if !strings.Contains(response.Body.String(), `"code":"`+code+`"`) || response.Header().Get("Content-Type") != "application/json" {
					t.Fatalf("startup %s misclassified: %s", mode, response.Body)
				}
			}
		})
	}
}

// TestChildFailureCarriesItsOwnError holds a child that ends before serving
// to saying why in the swap error itself: the refusal carries the child's own
// last output, not only its exit status, so a failed start is diagnosable
// from the record that reports it.
func TestChildFailureCarriesItsOwnError(t *testing.T) {
	// Serial: it sets the process environment the child reads.
	t.Setenv("OVERGO_TEST_CHILD_STARTUP", "invalid")
	previous := log.Writer()
	log.SetOutput(testutil.UnexpectedLog{Test: t})
	t.Cleanup(func() { log.SetOutput(previous) })
	supervisor := testcheck.Must(New(ServerLauncher{Binary: os.Args[0], Store: t.TempDir()}, 0))(t)
	defer supervisor.Close()
	proxy := &Proxy{Supervisor: supervisor, Resolver: mapResolver{"fixture": {Name: "fixture", Location: "fixture.gguf"}}}
	response := httptest.NewRecorder()
	proxy.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "http://localhost/health?swap=fixture", nil))
	if response.Code != http.StatusServiceUnavailable || !strings.Contains(response.Body.String(), "invalid model bytes") {
		t.Fatalf("failed start = %d %s; want the child's own error in the refusal", response.Code, response.Body)
	}
}
