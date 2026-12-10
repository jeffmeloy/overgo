package main

import (
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestPushPushesTheNamedCommitOnlyWhenAsked holds the owner's push to what it says: the commit
// named reaches the remote's main, not the checkout's HEAD or a later commit; nothing is pushed
// without the explicit confirmation or from a worker's environment; a name that is no commit is
// refused; and a remote main the named commit does not contain is refused, not overwritten.
func TestPushPushesTheNamedCommitOnlyWhenAsked(t *testing.T) {
	t.Parallel()
	repository, remote := t.TempDir(), t.TempDir()
	git := func(directory string, arguments ...string) string { return gitFixture(t, directory, arguments...) }
	git(remote, "init", "-q", "--bare")
	git(repository, "init", "-q", "-b", "master")
	git(repository, "commit", "-q", "--allow-empty", "-m", "first")
	first := git(repository, "rev-parse", "HEAD")
	git(repository, "remote", "add", "origin", remote)
	git(repository, "push", "-q", "origin", "master:main")
	git(repository, "commit", "-q", "--allow-empty", "-m", "named")
	named := git(repository, "rev-parse", "HEAD")
	git(repository, "commit", "-q", "--allow-empty", "-m", "later")
	later := git(repository, "rev-parse", "HEAD")
	remoteMain := func() string { return git(remote, "rev-parse", "main") }

	// Without the confirmation, from a worker, or with a name that is no commit, nothing is pushed.
	for name, push := range map[string]func() (string, error){
		"without confirmation": func() (string, error) { return pushNamed(t.Context(), repository, named, "origin", false, false) },
		"from a worker":        func() (string, error) { return pushNamed(t.Context(), repository, named, "origin", true, true) },
		"a name that is no commit": func() (string, error) {
			return pushNamed(t.Context(), repository, "no-such-commit", "origin", true, false)
		},
	} {
		if _, err := push(); err == nil || remoteMain() != first {
			t.Fatalf("%s: err = %v, remote main %s; want a refusal and the remote at %s", name, err, remoteMain(), first)
		}
	}

	// Asked, the named commit is pushed: not HEAD, which is the later commit.
	pushed, err := pushNamed(t.Context(), repository, named, "origin", true, false)
	if err != nil || pushed != named || remoteMain() != named {
		t.Fatalf("pushed %q (%v), remote main %s; want the named commit %s and not HEAD %s", pushed, err, remoteMain(), named, later)
	}
	if again, err := pushNamed(t.Context(), repository, named, "origin", true, false); err != nil || again != named {
		t.Fatalf("pushing the commit the remote already holds = (%q, %v), want it a no-op", again, err)
	}

	// A remote main the named commit does not contain is refused, not overwritten.
	other := t.TempDir()
	git(other, "init", "-q", "-b", "elsewhere")
	git(other, "commit", "-q", "--allow-empty", "-m", "unrelated")
	unrelated := git(other, "rev-parse", "HEAD")
	git(other, "remote", "add", "origin", remote)
	git(other, "push", "-q", "--force", "origin", "elsewhere:main")
	git(repository, "fetch", "-q", "origin")
	if _, err := pushNamed(t.Context(), repository, later, "origin", true, false); err == nil || !strings.Contains(err.Error(), "fast-forwards") || remoteMain() != unrelated {
		t.Fatalf("pushing over a main the named commit does not contain = %v, remote main %s; want a refusal and the remote left at %s", err, remoteMain(), unrelated)
	}
}

// TestPushUsesHostCredentialHelper verifies SQA-545: pushNamed uses a configured git credential
// helper without injecting an unavailable credential.helper=manager on hosts that lack Git
// Credential Manager.
func TestPushUsesHostCredentialHelper(t *testing.T) {
	t.Parallel()
	sawAuth := false
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("service") == "git-upload-pack" {
			w.Header().Set("Content-Type", "application/x-git-upload-pack-advertisement")
			_, _ = w.Write([]byte("001e# service=git-upload-pack\n00000000"))
			return
		}
		if r.Header.Get("Authorization") == "" {
			w.Header().Set("WWW-Authenticate", `Basic realm="overgo-test"`)
			http.Error(w, "auth required", http.StatusUnauthorized)
			return
		}
		sawAuth = true
		http.Error(w, "auth received", http.StatusForbidden)
	}))
	t.Cleanup(server.Close)

	repository := t.TempDir()
	git := func(arguments ...string) string { return gitFixture(t, repository, arguments...) }
	git("init", "-q", "-b", "master")
	git("config", "protocol.version", "0")
	// Keep git from opening /dev/tty if an older binary omits GIT_TERMINAL_PROMPT=0.
	git("config", "core.askPass", "echo")
	git("commit", "-q", "--allow-empty", "-m", "first")
	head := git("rev-parse", "HEAD")
	git("remote", "add", "origin", server.URL+"/repo.git")

	// With no helper configured, push must never fail claiming credential-manager is not a git command.
	if _, err := pushNamed(t.Context(), repository, head, "origin", true, false); err == nil {
		t.Fatal("push to unauthorized mock remote succeeded unexpectedly")
	} else if strings.Contains(err.Error(), "credential-manager") {
		t.Fatalf("push invoked missing credential-manager helper: %v", err)
	}

	// With a configured credential.helper, push authenticates through it cleanly without calling manager.
	parsed := testcheck.Must(url.Parse(server.URL))(t)
	credFile := filepath.Join(t.TempDir(), "git-credentials")
	testcheck.NoError(t, os.WriteFile(credFile, []byte("http://testuser:testpass@"+parsed.Host+"\n"), 0o600))
	git("config", "credential.helper", "store --file="+filepath.ToSlash(credFile))
	if _, err := pushNamed(t.Context(), repository, head, "origin", true, false); err == nil {
		t.Fatal("push to 403 mock remote succeeded unexpectedly")
	} else if strings.Contains(err.Error(), "credential-manager") {
		t.Fatalf("push with configured helper still invoked credential-manager: %v", err)
	} else if !sawAuth {
		t.Fatalf("push did not authenticate using the repository's configured credential.helper: %v", err)
	}
}
