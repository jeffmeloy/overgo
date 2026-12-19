package testutil

import (
	"errors"
	"fmt"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/operatoraction"
)

const (
	maxRecoveryTextBytes = 4 << 10
	maxRecoveryActions   = 16
	maxRecoveryArguments = 64
)

// Recoverable returns a blocked operation's failure only when the cause and recovery envelope are complete.
//   - a nil cause or an invalid block is refused as an ordinary error, so invalid recovery is never advertised to an operator
//   - the failure holds its own copy of block.
func Recoverable(cause error, block operatoraction.Block) error {
	if cause == nil {
		return errors.New("operator action: recoverable failure lacks a cause")
	}
	if err := validateRecoveryBlock(block); err != nil {
		return fmt.Errorf("operator action: recoverable failure: %w", err)
	}
	return &operatoraction.RecoverableError{Cause: cause, Block: block.Clone()}
}

func validateRecoveryAction(action operatoraction.Action) error {
	if !boundedRecoveryText(action.Code) || strings.ContainsAny(action.Code, " \t") || !boundedRecoveryText(action.Summary) ||
		len(action.Argv) == 0 || len(action.Argv) > maxRecoveryArguments {
		return errors.New("operator action: invalid action identity or command")
	}
	for _, argument := range action.Argv {
		if argument == "" || len(argument) > maxRecoveryTextBytes || strings.ContainsAny(argument, "\x00\r\n") {
			return errors.New("operator action: invalid argv token")
		}
	}
	return nil
}

func validateRecoveryBlock(block operatoraction.Block) error {
	if !block.Subject.Valid() || !boundedRecoveryText(block.Reason) || block.Evidence == nil ||
		len(block.Actions) == 0 || len(block.Actions) > maxRecoveryActions {
		return errors.New("operator action: incomplete block")
	}
	seenEvidence := map[artifact.ID]bool{}
	for _, evidence := range block.Evidence {
		if !evidence.Valid() || seenEvidence[evidence] {
			return errors.New("operator action: invalid block evidence")
		}
		seenEvidence[evidence] = true
	}
	seenActions := map[string]bool{}
	for _, action := range block.Actions {
		if err := validateRecoveryAction(action); err != nil || seenActions[action.Code] {
			return errors.Join(err, errors.New("operator action: invalid or duplicate recovery action"))
		}
		seenActions[action.Code] = true
	}
	return nil
}

func boundedRecoveryText(value string) bool {
	return value != "" && len(value) <= maxRecoveryTextBytes && strings.TrimSpace(value) == value && !strings.ContainsAny(value, "\x00\r\n")
}
