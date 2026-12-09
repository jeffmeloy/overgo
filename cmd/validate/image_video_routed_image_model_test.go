//go:build modeltest

package main

import (
	"overgo/internal/artifact"
)

const imageVideoRoutedImagesSHA256 = "3703f6ab9ad58b847dab9d0adf0e348e5aeb37f9aea1940b29e5e71ca3d498f9"

type mediaRoutedBundle struct {
	Version         uint16                 `json:"version"`
	Source          string                 `json:"source_base"`
	Protocol        artifact.ID            `json:"protocol"`
	Cases           []mediaRoutedCase      `json:"cases"`
	Numerical       []mediaSharedCheck     `json:"numerical"`
	Instrumentation map[string]artifact.ID `json:"instrumentation"`
	Failed          []artifact.ID          `json:"failed_attempts"`
	Previous        string                 `json:"previous_source"`
	StablePaths     []string               `json:"stable_paths"`
	StableSHA       string                 `json:"stable_sha256"`
	ConverterBefore string                 `json:"converter_before_sha256"`
	ConverterAfter  string                 `json:"converter_after_sha256"`
	ReuseScope      string                 `json:"reuse_scope"`
	Scope           string                 `json:"scope"`
}
