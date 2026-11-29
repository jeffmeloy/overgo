package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"path"
	"slices"
	"strings"

	"overgo/internal/modelartifact"
)

// frontendOnlyNodes are ComfyUI canvas-only widgets that do not execute on the server or appear in /object_info.
var frontendOnlyNodes = map[string]bool{
	"MarkdownNote": true,
	"Note":         true,
	"Reroute":      true,
}

// smokeReport summarizes a live ComfyUI server verification against a set of workflows and pinned model files.
type smokeReport struct {
	Version       string
	DeviceVRAM    uint64
	Commits       map[string]string
	ObjectClasses int
	CheckedNodes  int
	CheckedModels int
}

// smokeCheck verifies a live ComfyUI server at server backed by installDir: /system_stats reports a GPU, git commits
// read cleanly from installDir, /object_info defines every execution node class referenced by workflowPaths, and
// /models/<folder> exposes every model file declared in recipe.
func smokeCheck(ctx context.Context, server, installDir string, workflowPaths []string, recipe modelartifact.LocalImport) (smokeReport, error) {
	r := recorder{server: strings.TrimRight(server, "/"), install: installDir}
	stats, err := r.stats(ctx)
	if err != nil {
		return smokeReport{}, err
	}
	if stats.System.Version == "" || stats.Devices[0].Total == 0 {
		return smokeReport{}, fmt.Errorf("comfy-reference: /system_stats reported version=%q vram=%d", stats.System.Version, stats.Devices[0].Total)
	}
	repoCommits, err := commits(ctx, installDir)
	if err != nil {
		return smokeReport{}, err
	}
	if repoCommits["."] == "" {
		return smokeReport{}, fmt.Errorf("comfy-reference: %s reported no root git commit", installDir)
	}
	var objectInfo map[string]json.RawMessage
	if err := r.call(ctx, http.MethodGet, "/object_info", nil, &objectInfo); err != nil {
		return smokeReport{}, err
	}
	checkedNodes := 0
	for _, workflowPath := range workflowPaths {
		raw, err := os.ReadFile(workflowPath)
		if err != nil {
			return smokeReport{}, err
		}
		var doc struct {
			Nodes []struct {
				Type string `json:"type"`
			} `json:"nodes"`
		}
		if err := json.Unmarshal(raw, &doc); err != nil {
			return smokeReport{}, fmt.Errorf("comfy-reference: parse %s: %w", workflowPath, err)
		}
		for _, node := range doc.Nodes {
			if node.Type == "" || frontendOnlyNodes[node.Type] {
				continue
			}
			checkedNodes++
			if _, ok := objectInfo[node.Type]; !ok {
				return smokeReport{}, fmt.Errorf("comfy-reference: %s needs node %q, which ComfyUI /object_info does not provide", workflowPath, node.Type)
			}
		}
	}
	listed := map[string][]string{}
	for _, file := range recipe.Files {
		folder, name := path.Split(strings.TrimPrefix(file.Source, "ComfyUI/models/"))
		folder = strings.TrimSuffix(folder, "/")
		if folder == "" || !strings.HasPrefix(file.Source, "ComfyUI/models/") {
			return smokeReport{}, fmt.Errorf("comfy-reference: recipe file %s has source %q outside ComfyUI/models/", file.Path, file.Source)
		}
		if _, ok := listed[folder]; !ok {
			var names []string
			if err := r.call(ctx, http.MethodGet, "/models/"+url.PathEscape(folder), nil, &names); err != nil {
				return smokeReport{}, err
			}
			listed[folder] = names
		}
		if !slices.Contains(listed[folder], name) {
			return smokeReport{}, fmt.Errorf("comfy-reference: ComfyUI /models/%s does not list %s", folder, name)
		}
	}
	return smokeReport{
		Version:       stats.System.Version,
		DeviceVRAM:    stats.Devices[0].Total,
		Commits:       repoCommits,
		ObjectClasses: len(objectInfo),
		CheckedNodes:  checkedNodes,
		CheckedModels: len(recipe.Files),
	}, nil
}
