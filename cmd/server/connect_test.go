package main

import (
	"encoding/json"
	"errors"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestServerConnect(t *testing.T) {
	t.Setenv("OVERGO_API_KEY", "fake-secret")
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("CLAUDE_CONFIG_DIR", filepath.Join(home, "claude"))
	t.Setenv("CODEX_HOME", filepath.Join(home, "codex"))
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(home, "config"))
	peer := agentPeer(t, nil)
	runConnect := func(agent string, flags ...string) (string, error) {
		t.Helper()
		args := []string{"connect", agent, "-server", peer.URL, "-budget", "10s"}
		out, err := agentCommand(t, append(args, flags...)...)
		if strings.Contains(out, "fake-secret") || strings.Contains(out, "prior-secret") || err != nil && (strings.Contains(err.Error(), "fake-secret") || strings.Contains(err.Error(), "prior-secret")) {
			t.Fatal("credential printed")
		}
		return out, err
	}
	read := func(path string) string { t.Helper(); return string(testcheck.Must(os.ReadFile(path))(t)) }
	missing := func(path string) {
		t.Helper()
		if _, err := os.Lstat(path); !errors.Is(err, fs.ErrNotExist) {
			t.Fatalf("%s should not exist, stat %v", path, err)
		}
	}
	const oldJSON = `{"other":9007199254740993,"env":{"KEEP":"prior-secret"},"provider":{"private":{"name":"stay"}}}` + "\n"
	const oldTOML = `# keep
model = "before" # comment
approval_policy = "never"
[model_providers.private]
name = "prior-secret"
`
	for _, tc := range []struct {
		agent, file, old, global string
		want                     []string
	}{
		{"claude-code", "settings.json", oldJSON, "claude/settings.json", []string{"ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL", "CLAUDE_CODE_MAX_CONTEXT_TOKENS", "CLAUDE_CODE_MAX_OUTPUT_TOKENS", "8192", "96"}},
		{"opencode", "opencode.json", oldJSON, "config/opencode/opencode.json", []string{"@ai-sdk/openai-compatible", "baseURL", "overgo/served-id", "{env:OVERGO_API_KEY}", "8192", "96"}},
		{"codex", "config.toml", oldTOML, "codex/overgo.config.toml", []string{`model_provider = "overgo"`, `model_context_window = 8192`, `[model_providers.overgo]`, `wire_api = "responses"`, `env_key = "OVERGO_API_KEY"`}},
	} {
		t.Run(tc.agent, func(t *testing.T) {
			dir := t.TempDir()
			file := filepath.Join(dir, tc.file)
			backup := file + ".overgo-backup"
			testcheck.NoError(t, os.WriteFile(file, []byte(tc.old), 0640))
			out, err := runConnect(tc.agent, "-file", file)
			testcheck.NoError(t, err)
			if !strings.Contains(out, "dry run") || !strings.Contains(out, peer.URL) || read(file) != tc.old || len(testcheck.Must(os.ReadDir(dir))(t)) != 1 {
				t.Fatalf("unsafe or incomplete preview %s", out)
			}
			missing(backup)
			_, err = runConnect(tc.agent, "-file", file, "-write")
			testcheck.NoError(t, err)
			installed := read(file)
			original := filepath.Join(backup, "original")
			if read(original) != tc.old || testcheck.Must(os.Stat(original))(t).Mode().Perm() != 0600 || testcheck.Must(os.Stat(file))(t).Mode().Perm() != 0640 {
				t.Fatal("backup bytes or permissions")
			}
			for _, want := range append(tc.want, "served-id", peer.URL, "prior-secret") {
				if !strings.Contains(installed, want) {
					t.Errorf("missing %s", want)
				}
			}
			if strings.Contains(installed, "fake-secret") {
				t.Fatal("persisted credential")
			}
			if tc.agent == "codex" {
				if !strings.Contains(installed, `base_url = "`+peer.URL+`/v1"`) || !strings.Contains(installed, "# comment") || !strings.Contains(installed, `approval_policy = "never"`) || strings.Contains(installed, `model = "before"`) || strings.Count(installed, "model = ") != 1 {
					t.Fatal("lost TOML fields or repeated model")
				}
			} else {
				var config struct {
					Model    string
					Env      map[string]string
					Provider map[string]struct {
						Options struct{ BaseURL, APIKey string }
						Models  map[string]struct{ Limit struct{ Context, Output int } }
					}
				}
				testcheck.NoError(t, json.Unmarshal([]byte(installed), &config))
				if !strings.Contains(installed, "9007199254740993") || !strings.Contains(installed, "stay") {
					t.Fatal("lost JSON fields")
				}
				if tc.agent == "opencode" {
					provider := config.Provider["overgo"]
					limit := provider.Models["served-id"].Limit
					if config.Model != "overgo/served-id" || provider.Options.BaseURL != peer.URL+"/v1" || provider.Options.APIKey != "{env:OVERGO_API_KEY}" || limit.Context != 8192 || limit.Output != 96 {
						t.Fatal("incorrect OpenCode provider binding")
					}
				} else if config.Model != "served-id" || config.Env["ANTHROPIC_BASE_URL"] != peer.URL || config.Env["ANTHROPIC_MODEL"] != config.Model || config.Env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] != "96" || config.Env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] != "8192" || config.Env["ANTHROPIC_AUTH_TOKEN"] != "" {
					t.Fatal("incorrect Claude gateway settings")
				}
			}
			if _, err = runConnect(tc.agent, "-file", file, "-write"); err == nil || read(original) != tc.old || read(file) != installed {
				t.Fatal("a second write replaced the existing backup")
			}
			undo := func() error {
				_, err := agentCommand(t, "connect", tc.agent, "-file", file, "-undo", "-server", "invalid", "-api-key-file", filepath.Join(dir, "missing-key"))
				return err
			}
			testcheck.NoError(t, os.Chmod(file, 0600))
			if undo() == nil || read(file) != installed {
				t.Fatal("undo ignored changed permissions")
			}
			testcheck.NoError(t, os.Chmod(file, 0640))
			testcheck.NoError(t, os.WriteFile(file, []byte("later edit"), 0600))
			if undo() == nil || read(file) != "later edit" || read(original) != tc.old {
				t.Fatal("undo clobbered intervening edit")
			}
			testcheck.NoError(t, os.WriteFile(file, []byte(installed), 0600))
			testcheck.NoError(t, os.WriteFile(original, []byte("corrupt"), 0600))
			if undo() == nil || read(file) != installed {
				t.Fatal("undo accepted damaged backup")
			}
			testcheck.NoError(t, os.WriteFile(original, []byte(tc.old), 0600))
			testcheck.NoError(t, undo())
			if read(file) != tc.old || testcheck.Must(os.Stat(file))(t).Mode().Perm() != 0640 {
				t.Fatal("undo did not restore exact contents and mode")
			}
			missing(backup)
			global := filepath.Join(home, tc.global)
			_, err = runConnect(tc.agent, "-global")
			testcheck.NoError(t, err)
			missing(global)
			_, err = runConnect(tc.agent, "-global", "-write")
			testcheck.NoError(t, err)
			if !strings.Contains(read(global), "served-id") || testcheck.Must(os.Stat(global))(t).Mode().Perm() != 0600 {
				t.Fatal("global model")
			}
			_, err = agentCommand(t, "connect", tc.agent, "-global", "-undo")
			testcheck.NoError(t, err)
			missing(global)
		})
	}
	bad := filepath.Join(home, "bad")
	for agent, entry := range map[string]string{"claude-code": `{"env":{"ANTHROPIC_AUTH_TOKEN":"prior-secret"}}`, "opencode": `{"provider":{"overgo":{"apiKey":"prior-secret"}}}`, "codex": "[model_providers.overgo]\nname = 'prior-secret'\n"} {
		testcheck.NoError(t, os.WriteFile(bad, []byte(entry), 0600))
		if _, err := runConnect(agent, "-file", bad, "-write"); err == nil || read(bad) != entry {
			t.Errorf("overwrote %s credentials", agent)
		}
	}
	for _, flags := range [][]string{{"-write"}, {"-file", bad, "-global", "-write"}, {"-undo"}} {
		if _, err := runConnect("opencode", flags...); err == nil {
			t.Errorf("accepted %v", flags)
		}
	}
	for _, badInput := range []string{`null`, `{"env":[]}`, `{"env":{},"env":{}}`, `{} junk`} {
		testcheck.NoError(t, os.WriteFile(bad, []byte(badInput), 0600))
		if _, err := runConnect("claude-code", "-file", bad, "-write"); err == nil || read(bad) != badInput {
			t.Fatal("accepted malformed settings")
		}
	}
	for _, input := range []string{"[model_providers]\novergo = {name = 'prior-secret'}", "model = 'a'\nmodel = 'b'", "text = '''\nmodel = 'a'\n'''", "model = \"unclosed"} {
		testcheck.NoError(t, os.WriteFile(bad, []byte(input), 0600))
		if _, err := runConnect("codex", "-file", bad, "-write"); err == nil || read(bad) != input {
			t.Fatal("accepted ambiguous TOML")
		}
	}
	link := filepath.Join(home, "link")
	testcheck.NoError(t, os.Symlink(bad, link))
	if _, err := runConnect("codex", "-file", link, "-write"); err == nil {
		t.Fatal("followed symlink")
	}
	broken := agentPeer(t, func(path, stage, body string) string {
		if stage == "selection" {
			return "{}"
		}
		return body
	})
	target := filepath.Join(home, "denied")
	if _, err := agentCommand(t, "connect", "codex", "-server", broken.URL, "-budget", "10s", "-file", target, "-write"); err == nil {
		t.Fatal("connected after failed probe")
	}
	missing(target)
	missing(target + ".overgo-backup")
	t.Setenv("OVERGO_API_KEY", "")
	public := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			t.Error("unexpected authorization")
		}
		r.Header.Set("Authorization", "Bearer fake-secret")
		peer.Config.Handler.ServeHTTP(w, r)
	}))
	defer public.Close()
	for _, agent := range []string{"claude-code", "opencode", "codex"} {
		path := filepath.Join(home, "public-"+agent)
		_, err := agentCommand(t, "connect", agent, "-server", public.URL, "-budget", "10s", "-file", path, "-write")
		testcheck.NoError(t, err)
		if strings.Contains(read(path), "OVERGO_API_KEY") {
			t.Fatal("public server should require no API key")
		}
	}
}
