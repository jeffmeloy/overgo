package main

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/atomicfile"
	"overgo/internal/clioptions"
	"overgo/internal/gitauthority"
	"overgo/internal/gosource"
	"overgo/internal/processlock"
)

// prepareHooks publishes the committed shell adapters' tools together. A
// landing refreshes an existing installation. Only -prepare-hooks creates
// one. The checker lock orders concurrent starts, and its machine hold
// includes go list, which can compile dependencies even on a cache hit.
func prepareHooks(ctx context.Context, trunk processlock.Trunk, install bool) error {
	root := trunk.Checkout()
	bin := filepath.Join(root, "bin")
	ready := filepath.Join(bin, "hooks.ready")
	if !install {
		if _, err := os.Stat(ready); errors.Is(err, fs.ErrNotExist) {
			return nil
		} else if err != nil {
			return err
		}
	}
	return withChecker(ctx, trunk, root, "hook tools", func(tree, commit string) error {
		packages := []string{"./cmd/guard", "./cmd/loophook", "./cmd/loop"}
		key, err := gosource.BuildIdentity(ctx, tree, packages...)
		if err != nil {
			return err
		}
		// The adapter checks the selected executable against its Git blob
		// identity without invoking Go. Keep the previous slot live until
		// every new binary exists, including the tool used for repair.
		identity := func(slot string) (string, error) {
			args := []string{"hash-object", "--no-filters"}
			for _, pkg := range packages {
				file := filepath.Join(bin, slot, artifact.ExecutableName(filepath.Base(pkg)))
				info, err := os.Lstat(file)
				if err != nil {
					return "", err
				}
				if !info.Mode().IsRegular() || info.Size() == 0 || info.Mode().Perm()&0o111 == 0 {
					return "", fmt.Errorf("hook tool %s is not executable", file)
				}
				args = append(args, file)
			}
			raw, err := gitauthority.Query(ctx, root, args...)
			return strings.Join(strings.Fields(string(raw)), " "), err
		}
		raw, err := os.ReadFile(ready)
		if err != nil && !errors.Is(err, fs.ErrNotExist) {
			return err
		}
		publish := func(slot, hashes string) error {
			return atomicfile.Write(ready, fmt.Appendf(nil, "%s %s %s %s\n", commit, key, slot, hashes), clioptions.PrivateFileMode)
		}
		old := strings.Fields(string(raw))
		slot := "hooks-a"
		if len(old) == 6 && (old[2] == slot || old[2] == "hooks-b") {
			if old[1] == key {
				hashes, err := identity(old[2])
				if err != nil {
					fmt.Fprintln(os.Stderr, "loop: rebuilding hook tools after failed inspection:", err)
				} else if hashes == strings.Join(old[3:], " ") {
					return publish(old[2], hashes)
				}
			}
			if old[2] == slot {
				slot = "hooks-b"
			}
		}
		dir := filepath.Join(bin, slot)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
		info, err := os.Lstat(dir)
		if err != nil {
			return err
		}
		if !info.IsDir() {
			return fmt.Errorf("hook output %s must be a directory", dir)
		}
		args := []string{"go", "-C", tree, "build", "-buildvcs=false", "-o", dir}
		if output, err := runTool(ctx, append(args, packages...)...); err != nil {
			return fmt.Errorf("build hook tools: %w: %s", err, output)
		}
		hashes, err := identity(slot)
		if err != nil {
			return err
		}
		return publish(slot, hashes)
	})
}
