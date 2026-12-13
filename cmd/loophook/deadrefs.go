package main

import (
	"os"
	"path/filepath"
	"strings"
)

// memoryFolder is the name of the folder Claude keeps a checkout's memory under: the checkout's path with every
// character that is no letter or digit turned to a dash. A path's separators alone were turned, so a checkout whose
// name holds an underscore (overgo_page, kept under C--Users-jeffm-overgo-page) was looked for under a name no folder
// has, and its memory beyond the pointer was never named: four notes of rules stood there unsaid on 2026-11-28.
func memoryFolder(root string) string {
	return strings.Map(func(letter rune) rune {
		if letter >= 'a' && letter <= 'z' || letter >= 'A' && letter <= 'Z' || letter >= '0' && letter <= '9' {
			return letter
		}
		return '-'
	}, root)
}

// memoryTexts are the project's memory files, found where Claude keeps them
// for this checkout (memoryFolder), and why they cannot be read.
func memoryTexts(root string) (map[string]string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return nil, err
	}
	matches, err := filepath.Glob(filepath.Join(home, ".claude", "projects", memoryFolder(root), "memory", "*.md"))
	if err != nil {
		return nil, err
	}
	texts := map[string]string{}
	for _, match := range matches {
		data, err := os.ReadFile(match)
		if err != nil {
			return nil, err
		}
		texts["memory/"+filepath.Base(match)] = string(data)
	}
	return texts, nil
}
