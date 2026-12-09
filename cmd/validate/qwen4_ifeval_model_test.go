//go:build modeltest

package main

import (
	"overgo/internal/artifact"
	"overgo/internal/evaluation"
)

const qwenIFEvalProfile = "evidence:sha256:cb3c98ead452ad292b511e8d58dfb40f16f70b0c42e0cb096a0e8af960654257"
const qwenIFEvalCollector = "evidence:sha256:eb6b3d8786a2fe8e81f8b0d6bec0ccfb5946d24b0d61c0664d6461ce6a5b879b"
const qwenIFEvalContinuation = "evidence:sha256:b31245a6a126be95a7aa70bf6e2c9ec6f7f647e52edfa4569896644ce8b131ca"

type qwenIFEvalResponse struct {
	Collector, Profile artifact.ID
	Name, Prompt       string
	ShapedPrompt       string `json:"shaped_prompt"`
	Input, Output      []int32
	Result             evaluation.ExactResult
}
