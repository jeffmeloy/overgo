// Command guard checks a PreToolUse request before the harness runs it.
package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"

	"overgo/internal/guard"
)

func main() {
	if err := checkCall(os.Stdin); err != nil {
		fmt.Fprintln(os.Stderr, "BLOCKED by guard:", err)
		os.Exit(2)
	}
}

// checkCall requires a readable tool call and checkout before applying the guard.
func checkCall(input io.Reader) error {
	raw, err := io.ReadAll(input)
	if err != nil {
		return err
	}
	var call guard.ToolCall
	if err := json.Unmarshal(raw, &call); err != nil {
		return fmt.Errorf("cannot read tool call: %w", err)
	}
	if call.ToolName == "" {
		return errors.New("missing tool name")
	}
	root, err := os.Getwd()
	if err != nil {
		return fmt.Errorf("cannot identify checkout: %w", err)
	}
	message, wrapped := guard.Verdict(call, root)
	if message == "" {
		return nil
	}
	if wrapped {
		message += " (inside a shell -c command)"
	}
	return errors.New(message)
}
