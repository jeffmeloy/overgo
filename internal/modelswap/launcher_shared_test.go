package modelswap

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// TestAServedModelStatesTheLeastClaim holds the launcher of a server a person uses to starting its child with the
// least claim on the card (card-held/served): the child then shares the card where the machine marks it as shared,
// its share growing with what it loads (card-held/grow), and takes the whole card where the machine does not. A
// launcher that is not told to share starts its child with no claim, so a run that is timed keeps the card alone.
func TestAServedModelStatesTheLeastClaim(t *testing.T) {
	_, least, _ := strings.Cut(processcontrol.ShareSetting(), "=")
	if least == "" {
		t.Fatalf("the setting by which a process shares the card is %q, want a claim", processcontrol.ShareSetting())
	}
	for shared, want := range map[bool]string{true: least, false: ""} {
		record := filepath.Join(t.TempDir(), "claim")
		t.Setenv("OVERGO_TEST_CHILD_STARTUP", "claim")
		t.Setenv("OVERGO_TEST_ARGUMENT_RECORD", record)
		t.Setenv(processcontrol.CardClaimEnvironment, "")
		supervisor := testcheck.Must(New(ServerLauncher{Binary: os.Args[0], Store: t.TempDir(), Shared: shared}, 0))(t)
		proxy := &Proxy{Supervisor: supervisor, Resolver: mapResolver{"fixture": {Name: "fixture", Location: "fixture.gguf"}}}
		response := httptest.NewRecorder()
		proxy.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "http://localhost/health?swap=fixture", nil))
		testcheck.NoError(t, supervisor.Close())
		if response.Code != http.StatusServiceUnavailable {
			t.Fatalf("startup = %d %s", response.Code, response.Body)
		}
		if claim := string(testcheck.Must(os.ReadFile(record))(t)); claim != want {
			t.Errorf("a launcher with Shared %v started its child with the claim %q, want %q", shared, claim, want)
		}
	}
}
