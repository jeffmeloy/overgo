package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	"overgo/internal/dataroot"
)

const (
	maxPromptSuiteBytes   = 1 << 20
	maxPromptSuitePrompts = 1024
)

func benchmarkPrompts(options options) ([]string, error) {
	if options.PromptSuite == "" {
		if options.Prompt == "" {
			return nil, errors.New("benchmark: prompt must not be empty")
		}
		return []string{options.Prompt}, nil
	}
	// A suite under the data root is a read of it (SQA-928).
	file, err := os.Open(dataroot.ReadPath(options.PromptSuite))
	if err != nil {
		return nil, err
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, maxPromptSuiteBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > maxPromptSuiteBytes {
		return nil, errors.New("benchmark: prompt suite exceeds byte limit")
	}
	var prompts []string
	if err := json.Unmarshal(data, &prompts); err != nil {
		return nil, fmt.Errorf("benchmark: parse prompt suite: %w", err)
	}
	return prompts, validPrompts(prompts)
}

// validPrompts bounds a suite's count and refuses a blank prompt.
func validPrompts(prompts []string) error {
	if len(prompts) == 0 || len(prompts) > maxPromptSuitePrompts {
		return errors.New("benchmark: prompt suite count is out of bounds")
	}
	for index, prompt := range prompts {
		if strings.TrimSpace(prompt) == "" {
			return fmt.Errorf("benchmark: prompt %d is empty", index)
		}
	}
	return nil
}

func benchmarkPromptIndex(run, count int) int {
	if run < 0 {
		return 0
	}
	return run % count
}

// Batch runs consume consecutive suite entries, wrapping at the end. Each
// warmup repeats the first group without advancing the measured rotation.
func batchPrompts[T any](suite []T, run, width int) []T {
	rows := make([]T, width)
	start := benchmarkPromptIndex(run*width, len(suite))
	for i := range rows {
		rows[i] = suite[(start+i)%len(suite)]
	}
	return rows
}

func runPromptDigest(suite []string, run, width int) string {
	if width <= 1 || len(suite) == 1 {
		return benchmarkPromptDigest(suite[benchmarkPromptIndex(run, len(suite))])
	}
	return benchmarkWorkloadDigest(batchPrompts(suite, run, width))
}
