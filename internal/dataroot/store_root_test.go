package dataroot

import (
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// TestEnvWith proves EnvWith appends OVERGO_DATA_ROOT when absent and replaces
// any existing OVERGO_DATA_ROOT entry without mutating the caller's slice.
func TestEnvWith(t *testing.T) {
	original := []string{"PATH=/usr/bin", "HOME=/home/test"}
	withRoot := EnvWith(original, "/data/overgo")
	if len(original) != 2 {
		t.Fatalf("caller slice mutated: %v", original)
	}
	want := []string{"PATH=/usr/bin", "HOME=/home/test", Env + "=/data/overgo"}
	if !slices.Equal(withRoot, want) {
		t.Fatalf("EnvWith = %v, want %v", withRoot, want)
	}

	replaced := EnvWith([]string{"A=1", Env + "=/old", "B=2", Env + "=/older"}, "/new")
	wantReplaced := []string{"A=1", "B=2", Env + "=/new"}
	if !slices.Equal(replaced, wantReplaced) {
		t.Fatalf("EnvWith replace = %v, want %v", replaced, wantReplaced)
	}
}

// TestResolveKeysGoTestCacheOnDataDigest proves Resolve reads
// DataDigestEnvironment so Go's test cache replays a pass under the same
// external data digest and reruns when the digest changes (SQA-640).
func TestResolveKeysGoTestCacheOnDataDigest(t *testing.T) {
	const childEnv = "OVERGO_DATAROOT_DIGEST_CACHE_CHILD"
	if os.Getenv(childEnv) != "" {
		if _, err := Resolve(); err != nil {
			t.Fatal(err)
		}
		return
	}
	t.Parallel()
	base := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(ForBase(base).Store, 0o700))
	run := func(digest string) string {
		t.Helper()
		env := EnvWith(os.Environ(), base)
		env = append(env, childEnv+"=1", DataDigestEnvironment+"="+digest, "GOFLAGS=")
		out, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: "go", Args: []string{"test", "-run", "^TestResolveKeysGoTestCacheOnDataDigest$", "."}, Env: env})
		if err != nil {
			t.Fatalf("go test under digest %q: %v\n%s", digest, err, out)
		}
		return string(out)
	}
	run("sha256:first")
	if out := run("sha256:first"); !strings.Contains(out, "(cached)") {
		t.Errorf("under the same %s the pass ran again:\n%s", DataDigestEnvironment, out)
	}
	if out := run("sha256:second"); strings.Contains(out, "(cached)") {
		t.Errorf("under a changed %s the pass replayed from cache:\n%s", DataDigestEnvironment, out)
	}
}
