package landing

import (
	"os"
	"strings"
)

// trimmedBuilds is the go flag every go command a landing, a run of the cycle's lanes and a measurement run starts
// builds with: go keys a build without it on the package's directory, so each tree a landing made fresh (the undo
// run's, the added-check run's) and each run in a new checkout built what it checks anew, and the build cache grew
// past 235 GB (gate-trimpath/do).
const trimmedBuilds = "-trimpath"

// untrimmedBuilds is the flag of the go commands a landing runs that read the checkout's files by the paths a build
// recorded, which a trimmed build keys without its directory and so replays from another checkout of the same bytes:
// go fix, which writes the files it fixed by those paths, and go vet, whose cgo check parses the raw cgo files cgo's
// output names, a removed temporary checkout's among them (SQA-819: every landing was refused while the cache held a
// test checkout's cgo output for internal/cuda/dynlib). Both run in the one reused candidate checkout, so their cache
// serves the next landing still.
const untrimmedBuilds = trimmedBuilds + "=false"

// TrimBuilds gives this process's go commands, and every process it starts, trimmed builds and no other flag: one the
// caller's shell held, an overlay or a build tag, would check something other than the commit (SQA-1030). A go command
// that names untrimmedBuilds itself (go fix and go vet) keeps its own.
func TrimBuilds() error {
	return os.Setenv("GOFLAGS", trimmedBuilds)
}

// customBuildFlags returns only settings that can make a test differ
// from the normal gate build. The gate itself always sets -trimpath.
func customBuildFlags(env []string) string {
	flags := strings.TrimSpace(envLookup(env, "GOFLAGS"))
	if flags == trimmedBuilds {
		return ""
	}
	return flags
}
