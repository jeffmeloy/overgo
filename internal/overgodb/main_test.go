package overgodb

import (
	"fmt"
	"os"
	"sync"
	"testing"

	"overgo/internal/suitetest"
)

// suiteFolderPath is the folder suiteFolder made, when a test of the process asked for it.
var suiteFolderPath string

// suiteFolder is the folder of the process's tests for what is built once for them all and shared by tests that run at
// once: the scale corpus (scaleFixture) and the crash harness's binary (crashHarness). No one test's t.Cleanup outlives
// the others that use them, so TestMain removes it after the tests. It is made only when a test asks for it: a test
// that runs the package's binary again as a child of its own (TestTransactionWriterProcess) ends that child with
// os.Exit, before TestMain could remove anything.
var suiteFolder = sync.OnceValues(func() (string, error) {
	var err error
	suiteFolderPath, err = os.MkdirTemp("", "overgo-overgodb-tests-")
	return suiteFolderPath, err
})

// TestMain removes the suite's folder (suiteFolder) and holds the suite to reading its own package
// (suitetest.OwnReads), which it could not while suitetest read test logs through testevidence, whose run records
// import this package (SQA-765). Its dependencies are the measured records its record tests hold the store to.
func TestMain(m *testing.M) {
	code := m.Run()
	if suiteFolderPath != "" {
		if err := os.RemoveAll(suiteFolderPath); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	fmt.Printf("scale corpus: builds=%d copies=%d\n", scaleCorpusBuilds.Load(), scaleCorpusCopies.Load())
	os.Exit(suitetest.OwnReads(code, "docs/verification/checkpoint-families.txt", "docs/verification/installed-store.txt",
		"docs/verification/rebuilt-store.txt"))
}
