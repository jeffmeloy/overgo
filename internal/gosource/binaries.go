package gosource

import (
	"context"
	"errors"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
)

// Binaries are the module's commands one run starts, each built once for the run with go build into a folder of the
// run's own, which Remove takes with them: the run starts a command's binary as many times as it needs, where a go run
// or a build of its own for each start had loaded the module, hashed its sources and linked the command again, a validate
// -run's tools once a cell and the loop's validate once a phase (SQA-756). The folder is made at the first build in the
// temporary folder the build is given, its TMPDIR (landing.GateTemp.Environment), where go keeps the build's own files, and this
// process's where the build names none: a session's that ends would take a binary its run still starts (SQA-647). The
// zero value is ready to use, and builds as go run does. A build is the words it is asked for, so a run's covered build
// of a command (go build -cover -coverpkg) is a build of its own beside the command's timed one, made once a run as
// that is: covered builds kept in Binaries of their own, made and removed for each cell, had built each covered command
// once a cell (SQA-793).
type Binaries struct {
	mu sync.Mutex
	// folder holds the run's binaries, empty until the first build.
	folder string
	built  map[string]built
}

// built is what one build of a run answered: its binary, or why there is none.
type built struct {
	binary string
	err    error
}

// Binary is the binary go build makes in the checkout at root, under env (this process's where nil), of build: its
// flags and, last, its package. The first ask for a build of a run makes it, and every later ask answers what it
// answered, the binary or the build's failure with what go said: the run's checkout is the one it built from, so a build
// that failed fails again. A run gives its builds one environment, as its go runs had, so a build is the checkout and
// the words it is asked for.
func (binaries *Binaries) Binary(ctx context.Context, root string, env []string, build ...string) (string, error) {
	if len(build) == 0 {
		return "", errors.New("gosource: a build names no package")
	}
	binaries.mu.Lock()
	defer binaries.mu.Unlock()
	key := strings.Join(append([]string{root}, build...), "\x00")
	if made, asked := binaries.built[key]; asked {
		return made.binary, made.err
	}
	if binaries.folder == "" {
		folder, err := os.MkdirTemp(temporaryFolder(env), "overgo-binaries-")
		if err != nil {
			return "", err
		}
		binaries.folder, binaries.built = folder, map[string]built{}
	}
	binary, err := binaries.make(ctx, root, env, build)
	binaries.built[key] = built{binary: binary, err: err}
	return binary, err
}

// make builds build at root under env into a folder of its own in the run's, so two builds of one package under
// different flags keep both binaries, each named as its package's go run names it.
func (binaries *Binaries) make(ctx context.Context, root string, env []string, build []string) (string, error) {
	pkg := build[len(build)-1]
	folder, err := os.MkdirTemp(binaries.folder, path.Base(pkg)+"-")
	if err != nil {
		return "", err
	}
	binary := filepath.Join(folder, artifact.ExecutableName(path.Base(pkg)))
	if _, err := goOutputEnv(ctx, root, env, slices.Concat([]string{"build", "-o", binary}, build)...); err != nil {
		return "", err
	}
	return binary, nil
}

// Remove removes the run's binaries with their folder; a run that built none has none to remove. A later ask builds
// again, into a folder of its own.
func (binaries *Binaries) Remove() error {
	binaries.mu.Lock()
	defer binaries.mu.Unlock()
	if binaries.folder == "" {
		return nil
	}
	err := os.RemoveAll(binaries.folder)
	binaries.folder, binaries.built = "", nil
	return err
}

// temporaryFolder is the folder a process started under env keeps its temporary files in: env's TMPDIR, as os.TempDir
// reads it, and this process's where env is nil or names none.
func temporaryFolder(env []string) string {
	for _, setting := range slices.Backward(env) {
		if folder, named := strings.CutPrefix(setting, "TMPDIR="); named && folder != "" {
			return folder
		}
	}
	return os.TempDir()
}
