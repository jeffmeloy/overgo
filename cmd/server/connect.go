package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"unicode/utf8"

	"overgo/internal/apimanifest"
	"overgo/internal/atomicfile"
	"overgo/internal/clioptions"
	"overgo/internal/envsetting"
	"overgo/internal/fsatomic"
	"overgo/internal/strictjson"
)

type agentConfig struct {
	agent, file              string
	global, write, undo, mcp bool
}

func (c *agentConfig) flags(flags *flag.FlagSet) {
	flags.BoolVar(&c.mcp, "mcp", false, "configure only the bearer-authenticated generation tools (Claude Code requires -file path/to/.mcp.json)")
	flags.StringVar(&c.file, "file", "", "explicit config file (preview without a path shows proposed settings only)")
	flags.BoolVar(&c.global, "global", false, "use the user settings file, or Codex's overgo profile")
	flags.BoolVar(&c.write, "write", false, "back up and atomically install the settings")
	flags.BoolVar(&c.undo, "undo", false, "restore the last backup offline if the installed settings are unchanged")
}

func (c *agentConfig) resolve() error {
	if c.mcp && c.agent == "claude-code" && (c.global || c.file != "" && filepath.Base(c.file) != ".mcp.json") {
		return errors.New("use -file path/to/.mcp.json for Claude Code project tools")
	}
	if c.global && c.file != "" || !c.global && c.file == "" && (c.undo || c.write) {
		return errors.New("choose exactly one of -file or -global for a config update")
	}
	if c.write && c.undo {
		return errors.New("use -undo alone to restore a backup")
	}
	if c.global {
		home, err := os.UserHomeDir()
		if err != nil {
			return err
		}
		directory := func(variable, defaultName string) string {
			if dir := envsetting.Neutral(variable, "selects the agent's user configuration directory"); dir != "" {
				return dir
			}
			return filepath.Join(home, defaultName)
		}
		switch c.agent {
		case "claude-code":
			c.file = filepath.Join(directory("CLAUDE_CONFIG_DIR", ".claude"), "settings.json")
		case "opencode":
			c.file = filepath.Join(directory("XDG_CONFIG_HOME", ".config"), "opencode", "opencode.json")
		case "codex":
			c.file = filepath.Join(directory("CODEX_HOME", ".codex"), "overgo.config.toml")
		}
		if !filepath.IsAbs(c.file) {
			return errors.New("agent configuration directory must be absolute")
		}
	}
	if c.file != "" {
		absolute, err := filepath.Abs(c.file)
		if err != nil {
			return err
		}
		c.file = absolute
	}
	return nil
}

type configFile struct {
	data   []byte
	mode   fs.FileMode
	exists bool
}

func readConfig(path string) (configFile, error) {
	info, err := os.Lstat(path)
	if errors.Is(err, fs.ErrNotExist) {
		return configFile{}, nil
	}
	if err != nil {
		return configFile{}, err
	}
	if !info.Mode().IsRegular() {
		return configFile{}, errors.New("settings and backups must be regular files, without symlinks")
	}
	data, err := os.ReadFile(path)
	return configFile{data, info.Mode().Perm(), true}, err
}

// The renderer receives the need for a credential without the credential.
type agentSettings struct {
	model         agentModel
	root          string
	authenticated bool
}

func (c agentConfig) connect(out io.Writer, p agentSettings) error {
	// IDs enter two config languages and OpenCode expands {file:...} and
	// {env:...} before parsing. Reject substitutions even inside JSON strings.
	if strings.ContainsAny(p.model.ID, "{}\r\n\x00") || strings.TrimSpace(p.model.ID) != p.model.ID {
		return errors.New("served ID is unsafe for agent settings")
	}
	var old configFile
	if c.file != "" {
		var err error
		old, err = readConfig(c.file)
		if err != nil {
			return err
		}
	}
	if !utf8.Valid(old.data) {
		return errors.New("settings must be UTF-8")
	}
	var updated []byte
	var err error
	if c.agent == "codex" {
		updated, err = c.codexSettings(old.data, p)
	} else {
		updated, err = c.jsonSettings(old, p)
	}
	if err != nil {
		return err
	}
	// Describe only what we set. The merged document may contain credentials.
	if !c.write {
		fmt.Fprint(out, "dry run, no files changed. ")
	}
	fmt.Fprintf(out, "%s settings", c.agent)
	if c.file != "" {
		fmt.Fprintf(out, " in %q", c.file)
	}
	fmt.Fprintln(out)
	switch {
	case c.mcp:
		fmt.Fprintf(out, "Set overgo MCP URL to %q. Set OVERGO_API_KEY in the agent environment.\n", p.root+apimanifest.CapabilityMCP)
		if bytes.Equal(old.data, updated) {
			fmt.Fprintln(out, "Already configured.")
			return nil
		}
	case c.agent == "claude-code":
		fmt.Fprintf(out, "Set model and ANTHROPIC_MODEL to %q, ANTHROPIC_BASE_URL to %q, CLAUDE_CODE_MAX_CONTEXT_TOKENS to %d and CLAUDE_CODE_MAX_OUTPUT_TOKENS to %d.\n", p.model.ID, p.root, p.model.Meta.Context, p.model.Meta.Output)
		fmt.Fprintln(out, "Check Claude Code's inherited credentials before launching. Use only the Overgo bearer token in ANTHROPIC_AUTH_TOKEN and clear unrelated API keys.")
	case c.agent == "opencode":
		fmt.Fprintf(out, "Set model to %q with @ai-sdk/openai-compatible provider overgo, baseURL %q, context %d and output %d.\n", "overgo/"+p.model.ID, p.root+"/v1", p.model.Meta.Context, p.model.Meta.Output)
	case c.agent == "codex":
		fmt.Fprintf(out, "Set model to %q with provider overgo, wire_api responses, base_url %q and model_context_window %d. Codex has no configured output cap here.\n", p.model.ID, p.root+"/v1", p.model.Meta.Context)
	}
	if c.agent == "codex" && c.global {
		fmt.Fprintln(out, "Select with codex --profile overgo.")
	}
	if !c.mcp && p.authenticated && c.agent != "claude-code" {
		fmt.Fprintln(out, "Set OVERGO_API_KEY in the agent environment.")
	}
	if !c.write {
		return nil
	}
	return c.install(out, old, updated)
}

// Keep unknown values as raw JSON, including integers larger than a float64
// can represent. Refuse collisions that could redirect an existing credential.
func (c agentConfig) jsonSettings(old configFile, p agentSettings) ([]byte, error) {
	type object = map[string]json.RawMessage
	root := object{}
	if old.exists && (strictjson.DecodeBytes(old.data, &root) != nil || root == nil) {
		return nil, errors.New("expected a JSON settings object without duplicate keys or comments")
	}
	section := "provider"
	if c.agent == "claude-code" {
		section = "env"
	}
	if c.mcp {
		section = "mcp"
		if c.agent == "claude-code" {
			section = "mcpServers"
		}
	}
	nested := object{}
	if value, ok := root[section]; ok && (json.Unmarshal(value, &nested) != nil || nested == nil) {
		return nil, fmt.Errorf("expected an object for %s", section)
	}
	set := func(dst object, key string, value any) error {
		raw, err := json.Marshal(value)
		if err != nil {
			return err
		}
		dst[key] = raw
		return nil
	}
	id := p.model.ID
	if c.mcp {
		// Each client expands its own environment reference at launch.
		kind, token := "remote", "{env:OVERGO_API_KEY}"
		if c.agent == "claude-code" {
			kind, token = "http", "${OVERGO_API_KEY}"
		}
		prior := nested["overgo"]
		if err := set(nested, "overgo", wireObject{"type": kind, "url": p.root + apimanifest.CapabilityMCP,
			"headers": wireObject{"Authorization": "Bearer " + token}}); err != nil {
			return nil, err
		}
		if prior != nil {
			var compact bytes.Buffer
			if err := json.Compact(&compact, prior); err != nil {
				return nil, err
			}
			if bytes.Equal(compact.Bytes(), nested["overgo"]) {
				return old.data, nil
			}
			return nil, fmt.Errorf("%s.overgo already exists with different settings", section)
		}
	} else if c.agent == "claude-code" {
		// https://code.claude.com/docs/en/llm-gateway-connect and /env-vars
		if root["apiKeyHelper"] != nil || nested["ANTHROPIC_AUTH_TOKEN"] != nil || nested["ANTHROPIC_API_KEY"] != nil || nested["ANTHROPIC_CUSTOM_HEADERS"] != nil {
			return nil, errors.New("refusing to route existing Claude credentials to a different endpoint")
		}
		env := map[string]string{"ANTHROPIC_BASE_URL": p.root, "ANTHROPIC_MODEL": id,
			"CLAUDE_CODE_MAX_CONTEXT_TOKENS": strconv.Itoa(p.model.Meta.Context),
			"CLAUDE_CODE_MAX_OUTPUT_TOKENS":  strconv.Itoa(p.model.Meta.Output)}
		// Settings env values are literal. A secured server needs a launch-time
		// ANTHROPIC_AUTH_TOKEN, never an unexpanded shell expression in JSON.
		if !p.authenticated {
			env["ANTHROPIC_AUTH_TOKEN"] = "overgo"
		}
		for k, v := range env {
			if err := set(nested, k, v); err != nil {
				return nil, err
			}
		}
	} else {
		// https://opencode.ai/config.json and https://opencode.ai/docs/config/
		if nested["overgo"] != nil {
			return nil, errors.New("provider.overgo already exists, retain it or undo the previous connection")
		}
		key := "overgo"
		if p.authenticated {
			key = "{env:OVERGO_API_KEY}"
		}
		if err := set(nested, "overgo", wireObject{
			"name": "Overgo", "npm": "@ai-sdk/openai-compatible",
			"options": wireObject{"baseURL": p.root + "/v1", "apiKey": key},
			"models":  wireObject{id: wireObject{"name": id, "tool_call": true, "limit": wireObject{"context": p.model.Meta.Context, "output": p.model.Meta.Output}}},
		}); err != nil {
			return nil, err
		}
		id = "overgo/" + id
	}
	if !c.mcp {
		if err := set(root, "model", id); err != nil {
			return nil, err
		}
	}
	if err := set(root, section, nested); err != nil {
		return nil, err
	}
	data, err := json.MarshalIndent(root, "", "  ")
	return append(data, '\n'), err
}

type configBackup struct {
	Agent         string
	Existed       bool
	Mode          fs.FileMode
	Before, After [sha256.Size]byte
}

func (b configBackup) installedMode() fs.FileMode {
	if b.Existed {
		return b.Mode
	}
	return clioptions.PrivateFileMode
}

func (c agentConfig) backupPath() string {
	if c.mcp {
		return c.file + ".overgo-mcp-backup"
	}
	return c.file + ".overgo-backup"
}

func (c agentConfig) install(out io.Writer, old configFile, updated []byte) error {
	record := configBackup{c.agent, old.exists, old.mode, sha256.Sum256(old.data), sha256.Sum256(updated)}
	state, err := json.Marshal(record)
	if err != nil {
		return err
	}
	backup, err := fsatomic.PublishDirectory(filepath.Dir(c.file), filepath.Base(c.backupPath()), 0700, func(dir string) error {
		if err := atomicfile.Write(filepath.Join(dir, "original"), old.data, clioptions.PrivateFileMode); err != nil {
			return err
		}
		return atomicfile.Write(filepath.Join(dir, "state.json"), state, clioptions.PrivateFileMode)
	})
	if err != nil {
		return fmt.Errorf("cannot create a fresh backup (use -undo for an existing connection): %w", err)
	}
	fmt.Fprintf(out, "Backup %q\n", backup)
	current, err := readConfig(c.file)
	if err != nil {
		return err
	}
	if current.exists != old.exists || current.mode != old.mode || !bytes.Equal(current.data, old.data) {
		return errors.New("settings changed while preparing the backup, no update written")
	}
	if err := atomicfile.Write(c.file, updated, record.installedMode()); err != nil {
		return err
	}
	fmt.Fprintln(out, "Settings written. Use -undo with the same target and flags in place of -write to restore.")
	return nil
}

func (c agentConfig) restore(out io.Writer) error {
	dir := c.backupPath()
	info, err := os.Lstat(dir)
	if err != nil {
		return fmt.Errorf("cannot inspect backup: %w", err)
	}
	if !info.IsDir() || info.Mode().Perm() != 0700 {
		return errors.New("missing or unsafe backup directory")
	}
	meta := filepath.Join(dir, "state.json")
	source := filepath.Join(dir, "original")
	state, err := readConfig(meta)
	if err != nil {
		return err
	}
	var record configBackup
	if strictjson.DecodeBytes(state.data, &record) != nil || record.Agent != c.agent || record.Mode != record.Mode.Perm() || state.mode != clioptions.PrivateFileMode {
		return errors.New("invalid backup record or wrong agent")
	}
	old, err := readConfig(source)
	if err != nil {
		return err
	}
	if !old.exists || old.mode != clioptions.PrivateFileMode || sha256.Sum256(old.data) != record.Before || !record.Existed && len(old.data) != 0 {
		return errors.New("original settings backup missing or modified")
	}
	current, err := readConfig(c.file)
	if err != nil {
		return err
	}
	if !current.exists || current.mode != record.installedMode() || sha256.Sum256(current.data) != record.After {
		return errors.New("settings changed after connect, refusing to overwrite")
	}
	if record.Existed {
		err = atomicfile.Write(c.file, old.data, record.Mode)
	} else if err = os.Remove(c.file); err == nil {
		err = fsatomic.SyncDirectory(filepath.Dir(c.file))
	}
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "Restored %q\n", c.file)
	for _, path := range []string{source, meta, dir} {
		if err := os.Remove(path); err != nil {
			return err
		}
	}
	return nil
}
