//go:build !windows

package processcontrol

import (
	"errors"
	"io"
)

func holdCardParts(string, int, io.Writer) (func() error, error) {
	return nil, errors.New("processcontrol: turns require Windows")
}
