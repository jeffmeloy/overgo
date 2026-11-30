package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// comfyInstallEnv names the environment variable pointing to the local ComfyUI install folder.
const comfyInstallEnv = "OVERGO_COMFYUI_DIR"

// requiredOvergoModelKeys are the ComfyUI extra_model_paths.yaml model categories overgo's Wan workflows need mapped.
var requiredOvergoModelKeys = []string{"diffusion_models", "text_encoders", "vae", "clip_vision"}

// comfyEntryScript names ComfyUI's root entry script used to identify an install directory.
const comfyEntryScript = "main.py"

// resolveInstallDir resolves the local ComfyUI install directory from an explicit flag, OVERGO_COMFYUI_DIR, or the
// standard ~/ComfyUI location when it holds ComfyUI's main.py entry script.
func resolveInstallDir(explicit string) (string, error) {
	if trimmed := strings.TrimSpace(explicit); trimmed != "" {
		return filepath.Clean(trimmed), nil
	}
	if fromEnv := strings.TrimSpace(os.Getenv(comfyInstallEnv)); fromEnv != "" {
		return filepath.Clean(fromEnv), nil
	}
	home, err := os.UserHomeDir()
	if err == nil {
		candidate := filepath.Join(home, "ComfyUI")
		if info, statErr := os.Stat(filepath.Join(candidate, comfyEntryScript)); statErr == nil && !info.IsDir() {
			return candidate, nil
		}
	}
	return "", fmt.Errorf("comfy-reference: ComfyUI install folder not set; pass -install or set %s", comfyInstallEnv)
}

// parseExtraModelPaths parses ComfyUI's two-level extra_model_paths.yaml into section -> key -> lines, supporting both
// single-line values and indented YAML block scalars (| / >).
func parseExtraModelPaths(content string) map[string]map[string][]string {
	sections := map[string]map[string][]string{}
	var section, blockKey string
	blockIndent := 0
	for raw := range strings.Lines(content) {
		line := strings.TrimRight(raw, "\r\n")
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		indent := len(line) - len(strings.TrimLeft(line, " \t"))
		if blockKey != "" {
			if indent > blockIndent {
				sections[section][blockKey] = append(sections[section][blockKey], trimmed)
				continue
			}
			blockKey = ""
		}
		if indent == 0 {
			name, _, ok := strings.Cut(trimmed, ":")
			if ok && strings.TrimSpace(name) != "" {
				section = strings.TrimSpace(name)
				if sections[section] == nil {
					sections[section] = map[string][]string{}
				}
			}
			continue
		}
		if section == "" {
			continue
		}
		key, rest, ok := strings.Cut(trimmed, ":")
		if !ok {
			continue
		}
		key, rest = strings.TrimSpace(key), strings.TrimSpace(rest)
		if rest == "|" || rest == "|-" || rest == ">" || rest == ">-" {
			blockKey, blockIndent = key, indent
			continue
		}
		if rest != "" {
			sections[section][key] = append(sections[section][key], strings.Trim(rest, `"'`))
		}
	}
	return sections
}

// canonicalPath resolves symlinks where possible so symlinked data roots (e.g. ~/overgo_data/models -> Windows mount)
// compare equal to their targets.
func canonicalPath(path string) string {
	cleaned := filepath.Clean(path)
	if resolved, err := filepath.EvalSymlinks(cleaned); err == nil {
		return filepath.Clean(resolved)
	}
	return cleaned
}

// validateExtraModelPaths confirms that installDir/extra_model_paths.yaml has a section whose base_path points to
// modelsRoot (or resolves to the same directory) and maps all required model categories.
func validateExtraModelPaths(installDir, modelsRoot string) error {
	yamlPath := filepath.Join(installDir, "extra_model_paths.yaml")
	data, err := os.ReadFile(yamlPath)
	if err != nil {
		return fmt.Errorf("comfy-reference: read %s: %w", yamlPath, err)
	}
	want := canonicalPath(modelsRoot)
	sections := parseExtraModelPaths(string(data))
	for _, entries := range sections {
		bases := entries["base_path"]
		if len(bases) == 0 || canonicalPath(bases[0]) != want {
			continue
		}
		var missing []string
		for _, key := range requiredOvergoModelKeys {
			if len(entries[key]) == 0 {
				missing = append(missing, key)
			}
		}
		if len(missing) > 0 {
			return fmt.Errorf("comfy-reference: %s maps %s but omits %s", yamlPath, modelsRoot, strings.Join(missing, ", "))
		}
		return nil
	}
	return errors.New("comfy-reference: " + yamlPath + " maps no section to overgo's models root " + modelsRoot)
}
