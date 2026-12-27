package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"overgo/internal/authoritylock"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
	"overgo/internal/pathidentity"
	"overgo/internal/processcontrol"
	"overgo/internal/runrecord"
	"overgo/internal/storepolicy"
)

type check = overgodb.ConsumerCheck

// producer is precheck's capability to commit a store operation proof: the
// store admits that kind from nothing else, so the gate never reads a proof
// someone typed. Its name is the identity the store's frames record and its
// write admission names, so it keeps the command name it was minted under.
var producer = sync.OnceValue(func() overgodb.Producer {
	return overgodb.NewProducer("store-precheck")
})

// receipt is the proof the candidate carries plus what became of the
// candidate, emitted by the command that did it.
type receipt struct {
	Restore *restoreStatus `json:"restore,omitzero"`
	overgodb.OperationProof
	Candidate  string `json:"candidate"`
	Swapped    bool   `json:"swapped"`
	Superseded string `json:"superseded,omitzero"`
}

// precheckStore proves derived-cache release before replacing the live store.
//   - a sealed current-head backup supplies the candidate's immutable blobs.
//   - blob, recipe-chain and accepted census checks must all pass.
//   - a passing candidate carries its proof and failed checks leave no proof.
//   - replacement retains the superseded store and refuses a changed live head.
func precheckStore(flags *flag.FlagSet, args []string) error {
	restore := flags.Bool("restore", false, "restore a sealed backup into a fresh candidate and report newer live commits (default: newest seal under -backups). Add -swap and name -backup to replace the live store")
	backup := flags.String("backup", "", "published backup, current head required unless -restore")
	backups := flags.String("backups", "", "directory this command seals its own backup under (default: overgo-backups beside the checkout)")
	checkout := flags.String("checkout", ".", "checkout whose plan, committed documents and commit messages the candidate must satisfy")
	candidate := flags.String("candidate", "", "fresh candidate store directory (default: <store>.candidate)")
	swap := flags.Bool("swap", false, "rename the candidate into service when every check passed, keeping the superseded store beside it")
	leftovers := flags.Bool("leftovers", false, "list the superseded stores and sealed backups earlier operations left and which the newest of each are; removes nothing")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 || *restore && (*leftovers || *swap && strings.TrimSpace(*backup) == "") {
		return fmt.Errorf("usage: %s [-restore] [-backup <published-backup> | -backups <dir>] [-checkout <dir>] [-candidate <dir>] [-swap] | -leftovers", flags.Name())
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	repository := roots.Store
	absolute, err := filepath.Abs(*checkout)
	if err != nil {
		return err
	}
	*backups = cmp.Or(*backups, filepath.Join(filepath.Dir(absolute), "overgo-backups"))
	if *leftovers {
		found, err := listLeftovers(repository, *backups)
		if err != nil {
			return err
		}
		return clioptions.WritePrettyJSON(os.Stdout, found)
	}
	*candidate = cmp.Or(*candidate, filepath.Clean(repository)+".candidate")
	if *restore && strings.TrimSpace(*backup) == "" {
		*backup = ""
		found, err := listLeftovers(repository, *backups)
		if err != nil {
			return err
		}
		for _, entry := range found {
			if entry.Kind == leftoverBackup && entry.Keep {
				*backup = entry.Path
				break
			}
		}
		if *backup == "" {
			return fmt.Errorf("overgodb: no sealed backup in %s", *backups)
		}
	}
	// A drill reads live at the reported head and writes only to a fresh
	// destination. Hold the authority for precheck and any cutover.
	if !*restore || *swap {
		authority, err := authoritylock.Acquire(*checkout)
		if err != nil {
			return err
		}
		defer authority.Close()
	}
	ctx, stop := processcontrol.SignalContext(context.Background())
	defer stop()
	if strings.TrimSpace(*backup) == "" {
		if *backup, err = sealBackup(ctx, repository, *backups); err != nil {
			return err
		}
	}
	// The receipt prints whatever happened: a precheck that could not run,
	// a refused verdict and a swap each leave their record.
	var result receipt
	if *restore {
		result, err = restoreDrill(ctx, repository, *backup, *candidate)
		if err == nil && *swap {
			err = proveRebuilt(ctx, &result, *checkout)
		}
	} else {
		result, err = precheck(ctx, repository, *backup, *checkout, *candidate)
	}
	if err != nil {
		return errors.Join(err, json.NewEncoder(os.Stdout).Encode(result))
	}
	err = conclude(&result, *swap, func() (string, error) {
		return overgodb.ReplaceStore(ctx, repository, *candidate, result.HeadBefore)
	})
	return errors.Join(err, json.NewEncoder(os.Stdout).Encode(result))
}

type restoreStatus struct {
	*sealStatus
	NewerCommits  uint64 `json:"newer_live_commits"`
	VerifiedBlobs int    `json:"verified_blobs"`
}

// restoreDrill never performs release or appends a proof. The scratch
// store should open at exactly the sealed commit. A requested swap also
// has to pass the normal consumer checks and live head comparison.
func restoreDrill(ctx context.Context, repository, backup, candidate string) (receipt, error) {
	result := receipt{OperationProof: overgodb.OperationProof{Backup: backup}, Candidate: candidate}
	seal, err := overgodb.ReadBackupSeal(backup)
	if err != nil {
		return result, err
	}
	if inside, err := pathidentity.Contains(repository, candidate); err != nil {
		return result, err
	} else if inside {
		return result, errors.New("overgodb: restore destination overlaps the live store")
	}
	live, err := overgodb.OpenReadOnly(repository)
	if err != nil {
		return result, err
	}
	head, sequence := live.Head()
	_, err = live.ReadAt(ctx, seal.Head, seal.Sequence)
	if err := errors.Join(err, live.Close()); err != nil {
		return result, err
	}
	status, err := describeSeal(repository, backup, seal)
	if err != nil {
		return result, err
	}
	result.HeadBefore, result.SequenceBefore = head.String(), sequence
	result.Restore = &restoreStatus{sealStatus: status, NewerCommits: sequence - seal.Sequence}
	result.Restore.VerifiedBlobs, err = seal.Restore(ctx, backup, candidate)
	if err != nil {
		return result, err
	}
	result.HeadAfter, result.SequenceAfter = seal.Head.String(), seal.Sequence
	result.Checks = []check{{Name: "sealed-journal", Passed: true}, {Name: "blob-identity", Passed: true}}
	return result, nil
}

// sealBackup seals a backup of the store in service under directory, named
// for the head and sequence it seals, so a repeat at the same head finds the
// one already there instead of copying the store again.
func sealBackup(ctx context.Context, repository, directory string) (string, error) {
	store, err := overgodb.Open(repository)
	if err != nil {
		return "", err
	}
	defer store.Close()
	head, sequence := store.Head()
	destination := filepath.Join(directory, fmt.Sprintf("overgodb-%.12s-%d", head, sequence))
	switch seal, err := overgodb.ReadBackupSeal(destination); {
	case errors.Is(err, fs.ErrNotExist):
	case err != nil:
		return "", fmt.Errorf("overgodb: the backup at %s holds a seal that cannot be read: %w", destination, err)
	case seal.Head == head && seal.Sequence == sequence:
		return destination, nil
	}
	_, err = store.Backup(ctx, destination)
	return destination, err
}

// precheck builds the candidate and collects every consumer's verdict.
func precheck(ctx context.Context, repository, backup, checkout, candidate string) (receipt, error) {
	result := receipt{OperationProof: overgodb.OperationProof{Backup: backup}, Candidate: candidate}
	seal, err := overgodb.ReadBackupSeal(backup)
	if err != nil {
		return result, err
	}
	live, err := overgodb.OpenReadOnly(repository)
	if err != nil {
		return result, err
	}
	head, sequence := live.Head()
	if err := live.Close(); err != nil {
		return result, err
	}
	if seal.Head != head || seal.Sequence != sequence {
		return result, fmt.Errorf("overgodb precheck:backup %s seals head %s at sequence %d; the store in service is at %s sequence %d",
			backup, seal.Head, seal.Sequence, head, sequence)
	}
	result.HeadBefore, result.SequenceBefore = head.String(), sequence
	cloned, err := overgodb.CloneStore(backup, candidate)
	if err != nil {
		return result, err
	}
	result.LinkedBlobs = cloned.LinkedBlobs
	roots, _, _, err := storepolicy.CheckoutRoots(ctx, checkout)
	if err != nil {
		return result, err
	}
	store, err := overgodb.Open(candidate)
	if err != nil {
		return result, err
	}
	defer store.Close()
	released, err := overgodb.Release(ctx, store, runrecord.RetiredGateAliasesAtRest,
		overgodb.RetentionPolicy{Roots: roots, FollowChildren: storepolicy.FollowChildren}, storepolicy.DerivedCache)
	if err != nil {
		return result, err
	}
	result.HeadAfter, result.SequenceAfter = released.HeadAfter.String(), released.SequenceAfter
	result.Roots, result.RootsMissing, result.Retained = released.PinnedRoots, released.PinnedMissing, released.Retained
	result.Unreachable, result.Released, result.ReleasedBytes = released.Unreachable, released.Released, released.ReleasedBytes
	result.BlobsRemoved = released.BlobsRemoved
	// The release decides what is live; the pack then takes the small blobs
	// that are, and the candidate is judged with its blobs where they will
	// be served from.
	if result.Pack, err = overgodb.PackSmallBlobs(ctx, store); err != nil {
		return result, err
	}
	err = prove(ctx, &result, store, checkout)
	return result, err
}

// prove runs every consumer check against the candidate store open as store.
// A candidate that passed carries its proof into service; one that did not is
// discarded, so nothing is written to it.
func prove(ctx context.Context, result *receipt, store *overgodb.Store, checkout string) error {
	result.Checks = runChecks([]namedCheck{
		{"blob-identity", func() error { _, err := store.VerifyBlobs(ctx); return err }},
		{"published-chains", func() error { return checkStoreCommand(ctx, checkout, result.Candidate, "./cmd/overgodb", "check") }},
		{"accepted-censuses", func() error {
			return checkStoreCommand(ctx, checkout, result.Candidate, "./cmd/validate",
				"-check-census-binding", "cmd/validate/testdata/accepted_census.json",
				"-check-census-binding", "cmd/validate/testdata/media_census.json")
		}},
	})
	if !result.Verdict() {
		return nil
	}
	batch, err := result.Batch(ctx, store)
	if err != nil {
		return err
	}
	_, err = store.CommitAs(ctx, producer(), batch)
	return err
}

type namedCheck struct {
	name string
	run  func() error
}

// runChecks runs every check: a failed one does not hide the next.
func runChecks(checks []namedCheck) []check {
	verdicts := make([]check, 0, len(checks))
	for _, each := range checks {
		verdict := check{Name: each.name, Passed: true}
		if err := each.run(); err != nil {
			verdict.Passed, verdict.Detail = false, err.Error()
		}
		verdicts = append(verdicts, verdict)
	}
	return verdicts
}

// conclude settles the verdict and swaps only on a clean one.
func conclude(result *receipt, swap bool, swapStores func() (string, error)) error {
	if !result.Verdict() {
		return errors.New("overgodb precheck:the candidate failed a consumer check; nothing was swapped")
	}
	if !swap {
		return nil
	}
	superseded, err := swapStores()
	result.Swapped, result.Superseded = err == nil, superseded
	return err
}

// checkStoreCommand runs a checkout's read-only consumer against the candidate.
func checkStoreCommand(ctx context.Context, checkout, candidate string, args ...string) error {
	absolute, err := filepath.Abs(candidate)
	if err != nil {
		return err
	}
	dataRoot := filepath.Dir(absolute)
	if filepath.Base(absolute) != string(dataroot.RoleStore) {
		staging, err := os.MkdirTemp(dataRoot, "overgodb-check-*")
		if err != nil {
			return err
		}
		defer os.RemoveAll(staging)
		stagedStore := filepath.Join(staging, string(dataroot.RoleStore))
		if err := os.Symlink(absolute, stagedStore); err != nil {
			if _, cloneErr := overgodb.CloneStore(absolute, stagedStore); cloneErr != nil {
				return fmt.Errorf("stage candidate store: symlink: %v; clone: %w", err, cloneErr)
			}
		}
		for _, role := range dataroot.ManagedRoles() {
			if role == dataroot.RoleStore {
				continue
			}
			target := filepath.Join(dataRoot, string(role))
			info, present, err := pathidentity.Present(target)
			if err != nil {
				return err
			}
			if present && info.IsDir() {
				if err := os.Symlink(target, filepath.Join(staging, string(role))); err != nil {
					return err
				}
			}
		}
		dataRoot = staging
	}
	var output bytes.Buffer
	outcome, err := processcontrol.Run(ctx, processcontrol.Command{
		Path: "go", Args: append([]string{"run"}, args...), Dir: checkout,
		Env: dataroot.EnvWith(os.Environ(), dataRoot), Stdout: &output, Stderr: &output,
	})
	if err == nil && outcome.ExitCode != 0 {
		err = fmt.Errorf("store consumer %s: %s", args[0], strings.TrimSpace(output.String()))
	}
	return err
}
