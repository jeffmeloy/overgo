package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/loop"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
)

// The driver's defaults, which -init writes: a step takes at most three worker runs before it is set aside, and a run
// of the driver at most forty, and the files are the process state's.
const (
	defaultAttempts                = 3
	defaultInvocations             = 40
	defaultPromptFile              = "loop_prompt.md"
	defaultWorkerName              = "claude-master-lead"
	defaultConfigMode  fs.FileMode = 0o600
)

// defaultLocalModel is the model the default worker serves: Qwen3.8-27B, the one the local worker was measured on, named
// by its identity, which the swap proxy's catalog resolves exactly where its file name is ambiguous (two present
// entries hold Qwen3.8-27B-UD-Q6_K.gguf), and which the proxy passes to the child as the child's own name.
const defaultLocalModel = "model:sha256:73dc8d6fd4500f7b9bb76b801e4de3c0e8df971c86163e3cd348e64e2bc74ea6"

// defaultWorker is the local worker: this command reading the prompt on its standard input and working it through the
// chat route of overgo's own server with the nine tools the driver serves (workerTools). The claude CLI is no worker
// here: the owner does not use it (2026-11-09).
var defaultWorker = []string{"go", "run", "./cmd/loop", "-local-worker", localServerAddress, "-local-model", defaultLocalModel}

// defaultPrompt opens every worker's prompt: what the worker is for, where the written guidance is, and that it never
// stops to ask. It takes no hold by its words (guard.TakeoverDeclaration): a working session's hold sends the worker
// away. The plan's prompt for the dispatched step follows it.
const defaultPrompt = "You are the overgo driver's worker, in the repository's main checkout. Work the one step below until its " +
	"check passes, and end there: the driver lands it through the gate. skill.md is the written " +
	"guidance. When a command refuses or something breaks, find its cause in the code or by reproducing it before " +
	"changing anything, and cure it by removing what failed, else fixing what exists, adding last; never stop to ask.\n"

// writeDefaultConfig sets the checkout up: a clone of the repository is made ready to commit (setUpClone), and the
// driver's default configuration is written at path with its worker's prompt beside it, the worker named as the
// lane's worker. It writes over nothing: where both files stand it leaves them and says so, so the command is run
// again whenever a commit says the checkout lacks something, and where one stands without the other it refuses.
func writeDefaultConfig(path string, said io.Writer) error {
	if path == "" {
		return errors.New("the checkout's process state holds no place for the driver's configuration")
	}
	prompt := filepath.Join(filepath.Dir(path), defaultPromptFile)
	var standing []string
	for _, existing := range []string{path, prompt} {
		if _, err := os.Stat(existing); err == nil || !errors.Is(err, fs.ErrNotExist) {
			standing = append(standing, existing)
		}
	}
	// A configuration that stands names the data folder its commits run with, whatever the session's environment holds.
	var configured config
	if len(standing) > 0 && standing[0] == path {
		if err := jsonfile.DecodeStrict(path, &configured); err != nil {
			return fmt.Errorf("loop: the configuration %s: %w", path, err)
		}
	}
	dataRoot, err := setUpClone(context.Background(), loopWorktree, configured.Environment[dataroot.Env], said)
	if err != nil {
		return err
	}
	switch len(standing) {
	case 1:
		return fmt.Errorf("%s already stands without the other of %s and %s: -init writes over nothing", standing[0], path, prompt)
	case 2:
		_, err := fmt.Fprintf(said, "loop: %s and %s stand and are left as they are: -init writes over nothing\n", path, prompt)
		return err
	}
	defaults := config{Worker: defaultWorker, Name: defaultWorkerName, Prompt: defaultPromptFile,
		Config: loop.Config{MaxAttemptsPerStep: defaultAttempts, MaxInvocations: defaultInvocations}}
	// The data root and the role the command runs under are the driver's, which a scheduled task starts with neither,
	// and so is whether the checkout puts the card off, which its commits and its rows' closes read. A clone's data
	// root is the one its setup found a store under, whether or not the session's environment named it: a commit's
	// tools run in other folders too, where the checkout's own data file is not read.
	defaults.Environment = map[string]string{}
	for _, name := range []string{dataroot.Env, plan.AutomationRoleEnvironment, landing.DeferCardEnvironment} {
		if value := os.Getenv(name); value != "" {
			defaults.Environment[name] = value
		}
	}
	if dataRoot != "" {
		defaults.Environment[dataroot.Env] = dataRoot
	}
	if err := jsonfile.Write(path, defaults, defaultConfigMode); err != nil {
		return err
	}
	if err := os.WriteFile(prompt, []byte(defaultPrompt), defaultConfigMode); err != nil {
		return err
	}
	_, err = fmt.Fprintf(said, "loop: wrote %s and %s; start the driver with go run ./cmd/loop\n", path, prompt)
	return err
}

// setUpClone makes a clone of the repository ready to commit, and answers the data folder its commits run with. A
// checkout that carries the trunk's hook or the store's package is such a clone; any other directory is left alone and
// answers none, and the store is asked for only where the store's package is, whose tests read it (readsStore). The
// hook is switched on, which the commit tool refuses without and no session may type (landing.HookTrunk). Then what a
// commit needs and a clone does not bring is asked for, all of it in one refusal: a name and an email for git
// (landing.Authored), and a data folder whose store opens, the session's (dataroot.Env), else the one configured names,
// else the checkout's own. The clone this was written for met each lack in a separate commit attempt, the last after
// every check had passed (2026-11-25).
func setUpClone(ctx context.Context, root, configured string, said io.Writer) (string, error) {
	carried, switched, err := landing.HookTrunk(ctx, root)
	if err != nil || !carried && !readsStore(root) {
		return "", err
	}
	if switched {
		if _, err := fmt.Fprintln(said, "loop: switched the commit hook on"); err != nil {
			return "", err
		}
	}
	var lacks []string
	if err := landing.Authored(ctx, root); err != nil {
		lacks = append(lacks, strings.TrimPrefix(err.Error(), "land: "))
	}
	dataRoot := ""
	if readsStore(root) {
		if dataRoot, err = openingDataRoot(root, configured); err != nil {
			lacks = append(lacks, err.Error())
		}
	}
	if len(lacks) > 0 {
		return "", fmt.Errorf("loop: this checkout cannot commit yet, and -init wrote no configuration; give what it lacks and run it again:\n- %s",
			strings.Join(lacks, "\n- "))
	}
	return dataRoot, nil
}

// openingDataRoot is the data folder a commit from the checkout at root runs with, made absolute, once its store has
// opened for reading: the folder the session's environment names, else configured, else the checkout itself. A folder's
// own data file may send its store elsewhere (dataroot.Resolve), and it is that store which is opened.
func openingDataRoot(root, configured string) (string, error) {
	base := root
	for _, named := range []string{os.Getenv(dataroot.Env), configured} {
		if strings.TrimSpace(named) != "" {
			base = strings.TrimSpace(named)
			break
		}
	}
	lack := func(why string) error {
		return fmt.Errorf("no data folder holds a store that opens (%s): set %s to the folder that holds the store, or name the store in %s in this checkout",
			why, dataroot.Env, dataroot.ConfigFile)
	}
	base, err := filepath.Abs(base)
	if err != nil {
		return "", lack(err.Error())
	}
	roots, err := dataroot.Resolve(base)
	if err != nil {
		return "", lack(err.Error())
	}
	store, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return "", lack(fmt.Sprintf("%s: %v", roots.Store, err))
	}
	return base, store.Close()
}

// readsStore says the repository at root holds the store's package, so its tests read a store: a fixture repository
// holds none and is asked for no data folder.
func readsStore(root string) bool {
	held, err := os.Stat(filepath.Join(root, "internal", "overgodb"))
	return err == nil && held.IsDir()
}
