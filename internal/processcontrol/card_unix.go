//go:build !windows

package processcontrol

import (
	"errors"
	"io"
)

func holdCardParts(string, int, io.Writer) (*cardParts, error) {
	return nil, errors.New("processcontrol: turns require Windows")
}
