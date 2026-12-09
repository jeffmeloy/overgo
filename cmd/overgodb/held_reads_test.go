package main

import (
	"os"
	"testing"

	"overgo/internal/suitetest"
)

// TestMain holds the suite to reading its own package (suitetest.OwnReads) and the folders of the commands the
// subcommands replaced, which TestOvergoDBSubcommandsReplaceTheirCommands holds empty of Go source.
func TestMain(m *testing.M) {
	var replaced []string
	for _, former := range formerCommands {
		if former != "" {
			replaced = append(replaced, "cmd/"+former+"/")
		}
	}
	os.Exit(suitetest.OwnReads(m.Run(), replaced...))
}
