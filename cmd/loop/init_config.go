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
	"overgo/internal/overgodb"
	"overgo/internal/plan"
)

// defaultWorkerName is the lane's worker identity -init writes, which a session of the Claude app's scheduled task
// works as (-session-prompt).
const defaultWorkerName = "claude-master-lead"

// defaultConfigMode keeps the configuration private to the account that runs the checkout.
const defaultConfigMode fs.FileMode = 0o600

// writeDefaultConfig sets the checkout up: a clone of the repository is made ready to commit (setUpClone), and the
// checkout's configuration is written at path: the lane's worker name and the environment its commands run with. It
// writes over nothing: where the configuration stands it leaves it and says so, so the command is run again whenever a
// commit says the checkout lacks something.
func writeDefaultConfig(path string, said io.Writer) error {
	if path == "" {
		return errors.New("the checkout's process state holds no place for its configuration")
	}
	// A configuration that stands names the data folder its commits run with, whatever the session's environment holds.
	var configured config
	_, statErr := os.Stat(path)
	standing := statErr == nil || !errors.Is(statErr, fs.ErrNotExist)
	if standing {
		if err := jsonfile.DecodeStrict(path, &configured); err != nil {
			return fmt.Errorf("loop: the configuration %s: %w", path, err)
		}
	}
	dataRoot, err := setUpClone(context.Background(), loopWorktree, configured.Environment[dataroot.Env], said)
	if err != nil {
		return err
	}
	if standing {
		_, err := fmt.Fprintf(said, "loop: %s stands and is left as it is: -init writes over nothing\n", path)
		return err
	}
	defaults := config{Name: defaultWorkerName, Environment: map[string]string{}}
	// The data root and the role the commands run under, which a scheduled task starts with neither, and whether the
	// checkout puts the card off, which its commits and its rows' closes read. A clone's data root is the one its
	// setup found a store under, whether or not the session's environment named it: a commit's tools run in other
	// folders too, where the checkout's own data file is not read.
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
	_, err = fmt.Fprintf(said, "loop: wrote %s\n", path)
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

// openingDataRoot is the data folder a commit from the checkout runs with, made absolute, once its store has
// opened for reading: the folder OVERGO_DATA_ROOT names, else configured.
func openingDataRoot(root, configured string) (string, error) {
	base := ""
	for _, named := range []string{os.Getenv(dataroot.Env), configured} {
		if strings.TrimSpace(named) != "" {
			base = strings.TrimSpace(named)
			break
		}
	}
	lack := func(why string) error {
		return fmt.Errorf("no data folder holds a store that opens (%s): set %s to the overgo_data folder that holds overgodb-store",
			why, dataroot.Env)
	}
	if base == "" {
		return "", lack(dataroot.Env + " is unset")
	}
	roots, err := dataroot.OpenBase(base)
	if err != nil {
		return "", lack(err.Error())
	}
	store, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return "", lack(fmt.Sprintf("%s: %v", roots.Store, err))
	}
	return filepath.Dir(roots.Store), store.Close()
}

// readsStore says the repository at root holds the store's package, so its tests read a store: a fixture repository
// holds none and is asked for no data folder.
func readsStore(root string) bool {
	held, err := os.Stat(filepath.Join(root, "internal", "overgodb"))
	return err == nil && held.IsDir()
}
