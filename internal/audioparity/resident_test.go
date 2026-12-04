//go:build modeltest

package audioparity

import (
	"testing"
)

func TestASRResidentReference(t *testing.T) {
	t.Run("connectionist", func(t *testing.T) { testASRReference(t, true) })
}
