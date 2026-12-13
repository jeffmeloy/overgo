package servingtest

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/modelrecipe"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// refusedLiveRootProbe marks the child TestAFixtureResolvesBesideTheRefusedLiveRoot starts.
const refusedLiveRootProbe = "OVERGO_TEST_REFUSED_LIVE_ROOT_PROBE"

// TestAFixtureResolvesBesideTheRefusedLiveRoot holds ResolveActiveGGUFWithPolicy, in a test binary started with the
// live data root in its environment as the card starts a cudatest binary, to resolving its fixture in a root of its
// own: the live root a binary built without the real-data tags is refused is no data root to it (dataroot.Held). At
// 7c5f71bad the refusal failed TestFlashNextMTPKeepsThePromptCache and TestFlashNextMTPHistoryDraftsAsOneRead on the
// card, where the trunk had read it as none. The child's live root lies outside its temporary directory, so it is the
// live one and no fixture's.
func TestAFixtureResolvesBesideTheRefusedLiveRoot(t *testing.T) {
	if os.Getenv(refusedLiveRootProbe) == "1" {
		if _, err := dataroot.Resolve(); err == nil && !dataroot.RealDataTests {
			t.Fatal("the probe's live data root was not refused to a binary built without the real-data tags")
		}
		_, err := ResolveActiveGGUFWithPolicy(t, testutil.HermeticLlamaGGUF(t, 16), recipe.PlacementHybrid,
			modelrecipe.DecodeSessionRequest, recipe.ResidencyDeviceNative)
		testcheck.NoError(t, err)
		return
	}
	t.Parallel()
	dir := t.TempDir()
	live, temporary := filepath.Join(dir, "live"), filepath.Join(dir, "tmp")
	for _, made := range []string{live, filepath.Join(live, string(dataroot.RoleStore)), temporary} {
		testcheck.NoError(t, os.Mkdir(made, 0o700))
	}
	env := slices.DeleteFunc(os.Environ(), func(entry string) bool {
		return strings.HasPrefix(entry, dataroot.Env+"=") || strings.HasPrefix(entry, "TMPDIR=")
	})
	var out bytes.Buffer
	receipt, err := processcontrol.Run(t.Context(), processcontrol.Command{
		Path:   testcheck.Must(os.Executable())(t),
		Args:   []string{"-test.run=^TestAFixtureResolvesBesideTheRefusedLiveRoot$", "-test.count=1"},
		Env:    append(env, dataroot.Env+"="+live, "TMPDIR="+temporary, refusedLiveRootProbe+"=1"),
		Stdout: &out,
		Stderr: &out,
	})
	if err != nil || receipt.ExitCode != 0 {
		t.Fatalf("a fixture beside a refused live data root did not resolve (%v, exit %d):\n%s", err, receipt.ExitCode, out.String())
	}
}
