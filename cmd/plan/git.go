package main

import (
	"bytes"
	"context"
	"fmt"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/processcontrol"
)

// commandInput runs name with args in root, input the bytes it reads, and returns what it wrote.
func commandInput(root string, input []byte, name string, args ...string) ([]byte, error) {
	commandArgs := args
	if name == "git" {
		commandArgs = append([]string{"--no-replace-objects"}, args...)
	}
	cmd := processcontrol.Command{
		Path:  name,
		Args:  commandArgs,
		Dir:   root,
		Stdin: bytes.NewReader(input),
	}
	if name == "git" {
		cmd.Env = gitauthority.RepositoryEnvironment()
	}
	output, err := processcontrol.CombinedOutput(context.Background(), cmd)
	if err != nil {
		return output, fmt.Errorf("%s %s: %w: %s", name, strings.Join(args, " "), err, strings.TrimSpace(string(output)))
	}
	return output, nil
}
