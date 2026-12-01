//go:build !windows && !linux

package processcontrol

import (
	"errors"
	"io"
)

func holdCardParts(string, int, io.Writer) (*cardParts, error) {
	return nil, errors.New("processcontrol: turns require Windows or Linux")
}

func openRefusals(string) (func() (bool, error), func() error, error) {
	return nil, nil, errors.New("processcontrol: turns require Windows or Linux")
}

func sayRefused(string, uint32) {}
