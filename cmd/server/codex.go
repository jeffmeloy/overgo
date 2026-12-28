package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"overgo/internal/apimanifest"
)

// Codex overlays $CODEX_HOME/overgo.config.toml with --profile overgo.
// https://developers.openai.com/codex/config-advanced/ and config-schema.json
// declare model_context_window at the root, outside the provider table.
// Edit only single-line settings with simple root keys. Refuse ambiguous
// constructs instead of trying to rewrite a general TOML document.
func (c agentConfig) codexSettings(previous []byte, p agentSettings) ([]byte, error) {
	section := "model_providers"
	var mcp []byte
	if c.mcp {
		section = "mcp_servers"
		endpoint, err := json.Marshal(p.root + apimanifest.CapabilityMCP)
		if err != nil {
			return nil, err
		}
		mcp = fmt.Appendf(nil, "\n[mcp_servers.overgo]\nurl = %s\nbearer_token_env_var = \"OVERGO_API_KEY\"\n", endpoint)
		// Check the rest of the file for conflicting definitions even when
		// our exact table is already present.
		previous = bytes.TrimSuffix(previous, mcp)
	}
	var keep bytes.Buffer
	table := false
	seen := map[string]bool{}
	unsupported := errors.New("cannot safely edit this TOML, use a separate Codex profile")
	for raw := range bytes.Lines(previous) {
		line := strings.TrimSpace(string(raw))
		if line == "" || strings.HasPrefix(line, "#") {
			keep.Write(raw)
			continue
		}
		content, comment, ok := tomlLine(line)
		if !ok {
			return nil, unsupported
		}
		if strings.HasPrefix(content, "[") {
			if !strings.HasSuffix(content, "]") {
				return nil, unsupported
			}
			name := strings.TrimSpace(strings.Trim(content, "[]"))
			root, rest, _ := strings.Cut(name, ".")
			if !bareKey(strings.TrimSpace(root)) {
				return nil, unsupported
			}
			if strings.TrimSpace(root) == section {
				provider, _, _ := strings.Cut(rest, ".")
				provider = strings.TrimSpace(provider)
				if provider == "overgo" || !bareKey(provider) {
					return nil, fmt.Errorf("cannot safely add overgo alongside these Codex %s settings", section)
				}
			}
			table = true
			keep.Write(raw)
			continue
		}
		k, v, ok := strings.Cut(content, "=")
		key := strings.TrimSpace(k)
		if !ok || strings.TrimSpace(v) == "" {
			return nil, unsupported
		}
		if !table {
			if !bareKey(key) || seen[key] || key == section {
				return nil, unsupported
			}
			seen[key] = true
			if c.mcp {
				continue
			}
			switch key {
			case "model", "model_provider", "model_context_window":
				if comment != "" {
					fmt.Fprintln(&keep, comment)
				}
				continue
			}
		}
		keep.Write(raw)
	}
	if c.mcp {
		return append(bytes.Clone(previous), mcp...), nil
	}
	// JSON string escaping is valid for these TOML basic strings. Keep every
	// server-provided value quoted, including model IDs containing quotes.
	model, _ := json.Marshal(p.model.ID)
	base, _ := json.Marshal(p.root + "/v1")
	var config bytes.Buffer
	fmt.Fprintf(&config, "model = %s\nmodel_provider = \"overgo\"\nmodel_context_window = %d\n", model, p.model.Meta.Context)
	config.Write(keep.Bytes())
	fmt.Fprintf(&config, "\n[model_providers.overgo]\nname = \"Overgo\"\nbase_url = %s\nwire_api = \"responses\"\n", base)
	if p.authenticated {
		config.WriteString("env_key = \"OVERGO_API_KEY\"\n")
	}
	return config.Bytes(), nil
}

func bareKey(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '_' || r == '-') {
			return false
		}
	}
	return true
}

// A line break inside a value could make a later apparent key or table
// header part of the value. Decline multiline strings, tables and arrays.
func tomlLine(s string) (content, comment string, ok bool) {
	var quote byte
	var brackets int
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if quote != 0 {
			if ch == '\\' && quote == '"' {
				i++
			} else if ch == quote {
				quote = 0
			}
			continue
		}
		switch ch {
		case '"', '\'':
			if i+2 < len(s) && s[i+1] == ch && s[i+2] == ch {
				return "", "", false
			}
			quote = ch
		case '#':
			return strings.TrimSpace(s[:i]), s[i:], brackets == 0
		case '[', '{':
			brackets++
		case ']', '}':
			brackets--
		}
		if brackets < 0 {
			return "", "", false
		}
	}
	return s, "", brackets == 0 && quote == 0
}
