//go:build !windows && !linux

package processcontrol

import (
	"errors"
	"io"
)

func holdCardParts(string, int, io.Writer) (*cardParts, error) {
	return nil, errors.New("processcontrol: turns require Windows or Linux")
}

// CardShared says no card is shared: where turns are not kept, none is taken.
func CardShared(string) (bool, error) { return false, nil }

// ShareCard marks no card: turns require Windows or Linux.
func ShareCard(string, bool) error {
	return errors.New("processcontrol: turns require Windows or Linux")
}

func openRefusals(string) (func() (bool, error), func() error, error) {
	return nil, nil, errors.New("processcontrol: turns require Windows or Linux")
}

func sayRefused(string, uint32) {}
