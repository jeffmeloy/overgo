package landing

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"overgo/internal/processcontrol"
)

// laneBinary is one package's test binary for one build of it, its tags and coverage, built once a process
// (binaryRun).
type laneBinary struct {
	once sync.Once
	path string
	err  error
}

// laneBinaries holds each package's test binary by its scratch, checkout, package, tags and coverage.
var laneBinaries sync.Map

// binaryRun is the command that runs a lane test's go test arguments (the verb, its flags, the package last) through the
// package's test binary: built once for the lane's build, its tags and coverage, and run with go test's own test flags,
// its events read through test2json, in the package's folder as go test runs it. Each test had been one go test,
// which checked and linked the package's binary again, 2.1 to 2.6 s of a browser test that runs in 0.6 s (SQA-717). The
// binary is kept in the run's scratch, which goes with the run, and the runs of one scratch share it. It answers false
// where no scratch is given, an argument is none it knows, or the run is not read as events, and go test runs the test
// itself.
func binaryRun(ctx context.Context, root, module, scratch, testLog string, arguments, environment []string) (processcontrol.Command, bool, error) {
	if module == "" || scratch == "" || len(arguments) < 2 || arguments[0] != "test" {
		return processcontrol.Command{}, false, nil
	}
	pkg := arguments[len(arguments)-1]
	var build, run []string
	events := false
	for index := 1; index < len(arguments)-1; index++ {
		argument := arguments[index]
		name, value, joined := strings.Cut(strings.TrimPrefix(argument, "-"), "=")
		if !joined && (name == "tags" || name == "run") && index+1 < len(arguments)-1 {
			index++
			value = arguments[index]
		}
		switch name {
		case "json":
			events = true
		case "tags", "coverpkg":
			build = append(build, "-"+name+"="+value)
		case "p":
		case "count", "timeout", "parallel", "run", "coverprofile":
			run = append(run, "-test."+name+"="+value)
		case "failfast":
			run = append(run, "-test.failfast")
		default:
			return processcontrol.Command{}, false, nil
		}
	}
	if !events {
		return processcontrol.Command{}, false, nil
	}
	key := strings.Join(append([]string{scratch, root, pkg}, build...), "\x00")
	held, _ := laneBinaries.LoadOrStore(key, &laneBinary{})
	binary := held.(*laneBinary)
	binary.once.Do(func() { binary.path, binary.err = buildLaneBinary(ctx, root, scratch, key, pkg, build, environment) })
	if binary.err != nil {
		return processcontrol.Command{}, false, binary.err
	}
	importPath := module + "/" + strings.TrimPrefix(pkg, "./")
	args := append([]string{"tool", "test2json", "-t", "-p", importPath, binary.path, "-test.v=test2json", "-test.paniconexit0"}, run...)
	if testLog != "" {
		args = append(args, "-test.testlogfile="+testLog)
	}
	// A covered binary a test starts again (os.Args[0]) writes its coverage where GOCOVERDIR says, and without one says
	// on its standard error that it wrote none, which a test reading its child's output took for the child's own last
	// line (TestTrainingCommandRunsAWorkbenchRewardRun failed the Linux baseline's lanes, 2026-12-09). Each run has a
	// folder of its own in the scratch, which goes with the run.
	coverage, err := os.MkdirTemp(scratch, "covdata-")
	if err != nil {
		return processcontrol.Command{}, false, err
	}
	if environment == nil {
		environment = os.Environ()
	}
	environment = append(slices.Clone(environment), "GOCOVERDIR="+coverage)
	return processcontrol.Command{Path: "go", Args: args, Dir: filepath.Join(root, filepath.FromSlash(strings.TrimPrefix(pkg, "./"))), Env: environment}, true, nil
}

// buildLaneBinary builds the package's test binary for the build flags given in the scratch's folder of binaries.
func buildLaneBinary(ctx context.Context, root, scratch, key, pkg string, build, environment []string) (string, error) {
	dir := filepath.Join(scratch, "lane-binaries")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", err
	}
	sum := sha256.Sum256([]byte(key))
	path := filepath.Join(dir, hex.EncodeToString(sum[:8])+".test")
	args := append(append([]string{"test", "-c", "-o", path}, build...), pkg)
	output, err := processcontrol.CombinedOutput(ctx, processcontrol.Command{Path: "go", Args: args, Dir: root, Env: environment})
	if err != nil {
		return "", fmt.Errorf("building %s's test binary: %w: %s", pkg, err, strings.TrimSpace(string(output)))
	}
	return path, nil
}
