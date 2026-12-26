package runrecord

import (
	"fmt"

	"overgo/internal/artifact"
)

func indexedAlias(root string, identity artifact.ID, ordinal uint32) string {
	return root + identity.String() + "/" + fmt.Sprint(ordinal)
}
