package main

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/processcontrol"
	"overgo/internal/verifycmd"
)

const treeBoundary = "b5b1d60943dd78579caa2a9a12c79e54fb095a4f"

//go:embed repair_tree.go
var treePolicy string

// The receipt stays with the judge. Replay emits only the worker's inputs,
// including all production Go in the package so the fix's paths give no hint.
type treeSet struct {
	Policy, Reading, Audit artifact.ID
	OutputTokens, Verified int
	Wall                   time.Duration
	Controls               []treeControl
}

type treeManifest struct {
	ID  artifact.ID
	Set treeSet
}

type treeControl struct {
	Base, Commit, Family, Split string
	Check, Neighbor, Assertion  string
	Input                       artifact.ID
}

type treeInput struct {
	Files        map[string]string
	Failure      string
	OutputTokens int
	Wall         time.Duration
}

// The smallest total output allowance covering every audited solve in the
// spent search. Include unsuccessful turns within a solve. Never use the
// eventual reference patch or a measurement from the set being built.
func treeAllowance(attempts []presenceAttempt, audit solveAudit) (tokens, verified int) {
	for _, a := range attempts {
		if a.Outcome != "verified" || audit.withdrawn(a.Base) {
			continue
		}
		total := 0
		for _, turn := range a.Turns {
			total += turn.OutputTokens
		}
		tokens = max(tokens, total)
		verified++
	}
	return tokens, verified
}

func treeCalibration(wall time.Duration) (treeSet, error) {
	var set treeSet
	table, err := heldSearch()
	if err != nil || table.Run == nil || table.Run.Protocol.Search.DigestHex() != freshWorker || wall <= 0 {
		return set, errors.Join(err, errors.New("need the spent search and a positive safety wall"))
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return set, err
	}
	var export presenceExport
	if err := jsonfile.DecodeStrict(presencePath(roots, "-search-"+freshWorker[:12]+"-wave1"), &export); err != nil {
		return set, err
	}
	run, p := table.Run, export.Reading
	set.Reading, err = artifact.JSONID(artifact.KindEvidence, p)
	if err != nil || set.Reading != run.Receipt || export.Audit == nil || export.Audit.Reading != run.Receipt || len(export.Audit.Solves) != p.Solved {
		return set, errors.Join(err, errors.New("missing or changed repair calibration"))
	}
	set.Audit, err = artifact.JSONID(artifact.KindEvidence, export.Audit)
	if err != nil || set.Audit != run.Audit {
		return set, errors.Join(err, errors.New("changed repair audit"))
	}
	if err := errors.Join(p.verify(run.Protocol), export.Audit.checkPrefix(p)); err != nil {
		return set, err
	}
	set.OutputTokens, set.Verified = treeAllowance(p.Attempts, *export.Audit)
	if set.OutputTokens <= 0 {
		return set, errors.New("no audited repair token evidence")
	}
	set.Wall = wall
	set.Policy, err = artifact.JSONID(artifact.KindProfile, []string{treePolicy, judgePolicy, turnPolicy})
	return set, err
}

// Only a single named, uncached host test. Never forward arbitrary options
// or environment assignments from history to the isolated Go command.
func treeCheck(check string) (pkg, name string, err error) {
	parsed, err := verifycmd.ParseVerify(check)
	if err == nil && !parsed.Composite && len(parsed.Segments) == 1 && len(parsed.GoTests()) == 1 {
		s := parsed.Segments[0]
		if len(s.Env) == 0 && len(s.Packages) == 1 && s.Target != nil && len(s.Target.Names) == 1 {
			pkg, name = s.Packages[0], s.Target.Names[0]
			if (strings.HasPrefix(pkg, "./internal/") || strings.HasPrefix(pkg, "./cmd/")) &&
				pkg != "./internal/repoanalysis" && pkg != "./cmd/evaluate" &&
				pkg == "./"+path.Clean(pkg) && !strings.Contains(pkg, "..") &&
				slices.Equal(s.Fields, []string{"go", "test", "-count=1", pkg, "-run", "^" + name + "$"}) {
				return strings.TrimPrefix(pkg, "./"), name, nil
			}
		}
	}
	return "", "", fmt.Errorf("unsupported tree repair check %q", check)
}

// Only first-parent landings strictly after the original panel. Require
// ordinary files in one package, never symlinks or a checkout supplied by
// the caller. One representative per package, row family, test and patch.
func treeCases(ctx context.Context, root, after string, commits []string) ([]presenceCase, error) {
	history, err := gitauthority.Query(ctx, root, "rev-list", "--first-parent", after+"^..HEAD")
	if err != nil {
		return nil, err
	}
	order := strings.Fields(string(history))
	if len(order) == 0 || order[len(order)-1] != after || len(commits) == 0 {
		return nil, errors.New("need local first-parent history after " + after)
	}
	seen := map[string]bool{}
	var cases []presenceCase
	for _, id := range commits {
		if !gitauthority.ValidObjectID(id) || id == after || !slices.Contains(order, id) {
			return nil, fmt.Errorf("expected a full local commit after %s: %s", after, id)
		}
		log, err := gitauthority.Query(ctx, root, "show", "-s", "--format=%P%x00%(trailers:key=Landed-Row,valueonly,separator=%x2c)%x00%B", id)
		if err != nil {
			return nil, err
		}
		parent, tail, _ := strings.Cut(string(log), "\x00")
		row, body, _ := strings.Cut(tail, "\x00")
		family, _, ok := strings.Cut(row, "/")
		c := presenceCase{Base: parent, solution: id, Checks: landing.AssertionChecks(body, parent)}
		if !ok || family == "" || strings.Contains(row, ",") || !gitauthority.ValidObjectID(parent) || len(c.Checks) != 1 {
			return nil, fmt.Errorf("%s lacks one landed assertion", id)
		}
		pkg, name, err := treeCheck(c.Checks[0])
		if err != nil {
			return nil, err
		}
		modes, err := gitauthority.Query(ctx, root, "ls-tree", "-r", "--format=%(objectmode)", parent)
		if err != nil {
			return nil, err
		}
		for mode := range strings.FieldsSeq(string(modes)) {
			if mode != "100644" && mode != "100755" {
				return nil, fmt.Errorf("non-regular file in snapshot %s", parent)
			}
		}
		c, err = repairFiles(ctx, root, c)
		if err != nil {
			return nil, err
		}
		for _, file := range slices.Concat(c.Paths, c.tests) {
			if path.Dir(file) != pkg || !strings.HasSuffix(file, ".go") {
				return nil, fmt.Errorf("outside production Go repair: %s", file)
			}
		}
		diff, err := gitauthority.Query(ctx, root, append([]string{"diff", "--no-color", "--no-ext-diff", "--no-textconv", "--unified=0", parent, id, "--"}, c.Paths...)...)
		if err != nil {
			return nil, err
		}
		var edits []string
		for line := range strings.Lines(string(diff)) {
			if (line[0] == '+' || line[0] == '-') && !strings.HasPrefix(line, "+++ ") && !strings.HasPrefix(line, "--- ") {
				edits = append(edits, line[:1]+strings.TrimSpace(line[1:]))
			}
		}
		for _, key := range []string{pkg, family, name, artifact.SHA256Hex([]byte(strings.Join(edits, "\n")))} {
			if seen[key] {
				return nil, fmt.Errorf("duplicate repair or family at %s: %s", id, key)
			}
			seen[key] = true
		}
		cases = append(cases, c)
	}
	return cases, nil
}

func (j repairJudge) treeTrial(ctx context.Context, root string, set treeSet) (treeControl, treeInput, error) {
	var proof treeControl
	input := treeInput{OutputTokens: set.OutputTokens, Wall: set.Wall}
	c := j.task
	defer os.RemoveAll(j.tree)
	j.task.tests = nil // Select a neighbor before overlaying the hidden tests.
	files, err := j.checkout(ctx, root)
	if err != nil {
		return proof, input, err
	}
	pkg, name, err := treeCheck(c.Checks[0])
	if err != nil {
		return proof, input, err
	}
	entries, err := os.ReadDir(filepath.Join(j.tree, pkg))
	if err != nil {
		return proof, input, err
	}
	input.Files = map[string]string{}
	for _, entry := range entries {
		file := path.Join(pkg, entry.Name())
		if entry.IsDir() || !strings.HasSuffix(file, ".go") || strings.HasSuffix(file, "_test.go") {
			continue
		}
		data, err := os.ReadFile(filepath.Join(j.tree, file))
		if err != nil {
			return proof, input, err
		}
		input.Files[file] = string(data)
	}
	repair := map[string]string{}
	for _, file := range c.Paths {
		data, ok, err := gitauthority.Blob(ctx, root, c.solution+":"+file)
		if err != nil || !ok || files[file] == "" || files[file] == string(data) {
			return proof, input, errors.Join(err, fmt.Errorf("need an edited existing production file %s", file))
		}
		repair[file] = string(data)
	}
	// Choose the first neighboring test from an unchanged file. Do not
	// shop among neighbors for one the answer happens to pass.
	for _, file := range c.tests {
		if err := os.Remove(filepath.Join(j.tree, file)); err != nil && !errors.Is(err, os.ErrNotExist) {
			return proof, input, err
		}
	}
	names, _, err := freshNeighbors(j.tree, c)
	if err != nil || len(names) == 0 {
		return proof, input, errors.Join(err, errors.New("no independent neighboring test"))
	}
	if err := j.overlay(ctx, root, c.tests, nil); err != nil {
		return proof, input, err
	}
	j.task.Neighbor = "go test -count=1 ./" + pkg + " -run ^" + names[0] + "$"
	proof = treeControl{Base: c.Base, Commit: c.solution, Family: pkg, Check: c.Checks[0], Neighbor: j.task.Neighbor, Split: "development"}
	// A stable half split by package even if later sets reorder or add tasks.
	if artifact.SHA256Hex([]byte(pkg))[0] >= '8' {
		proof.Split = "scoring"
	}
	var assertion string
	var streams []string
	input.Failure, _, err = j.run(ctx, proof.Check, &assertion, &streams)
	if err != nil || input.Failure != name || assertion == "" {
		return proof, input, errors.Join(err, errors.New("missing reproduced assertion"))
	}
	proof.Assertion = artifact.SHA256Hex([]byte(assertion))
	if failed, _, err := j.run(ctx, proof.Neighbor, nil, &streams); err != nil || failed != "" {
		return proof, input, errors.Join(err, errors.New("neighbor failed before repair"))
	}
	result, _, err := j.grade(ctx, files, repair, &streams)
	if err != nil || result != "verified" {
		return proof, input, errors.Join(err, fmt.Errorf("independent repair: %s", result))
	}
	proof.Input, err = artifact.JSONID(artifact.KindEvidence, input)
	return proof, input, err
}

// Rebuild both arms from immutable objects twice. Only the build cache
// survives a trial. Raw go test streams contain clocks, so compare the
// located assertion and exact worker input, never elapsed time.
func (set treeSet) build(root string, bench repairJudge, cases []presenceCase, split string, attempt func() (context.Context, context.CancelFunc)) (treeManifest, []treeInput, error) {
	var inputs []treeInput
	for _, c := range cases {
		j := bench
		j.tree, j.task = filepath.Join(bench.tree, c.Base), c
		run := func() (treeControl, treeInput, error) {
			bounded, cancel := attempt()
			defer cancel()
			return j.treeTrial(bounded, root, set)
		}
		first, input, err := run()
		if err != nil {
			return treeManifest{}, nil, fmt.Errorf("tree repair %s: %w", c.solution, err)
		}
		replay, _, err := run()
		if err != nil {
			return treeManifest{}, nil, fmt.Errorf("replay tree repair %s: %w", c.solution, err)
		}
		if replay != first {
			return treeManifest{}, nil, fmt.Errorf("unstable tree repair %s", c.solution)
		}
		set.Controls = append(set.Controls, first)
		if first.Split == split {
			inputs = append(inputs, input)
		}
	}
	id, err := artifact.JSONID(artifact.KindEvidence, set)
	return treeManifest{ID: id, Set: set}, inputs, err
}

func (m treeManifest) commits() ([]string, error) {
	id, err := artifact.JSONID(artifact.KindEvidence, m.Set)
	if err != nil || m.ID != id {
		return nil, errors.Join(err, errors.New("tree repair manifest changed"))
	}
	var commits []string
	for _, control := range m.Set.Controls {
		commits = append(commits, control.Commit)
	}
	return commits, nil
}

// A -trimpath executable has no embedded GOROOT. The frozen judge binds
// runtime.GOROOT() into its sandbox, which reads the startup environment.
// Supply the selected toolchain to that same executable before any trial.
func runWithTreeToolchain(ctx context.Context, args []string) error {
	out, err := processcontrol.Output(ctx, processcontrol.Command{Path: "go", Args: []string{"env", "GOROOT"}})
	if err != nil {
		return err
	}
	root := strings.TrimSpace(string(out))
	if !filepath.IsAbs(root) {
		return fmt.Errorf("invalid Go root %q for tree repair", root)
	}
	executable, err := os.Executable()
	if err != nil {
		return err
	}
	return processReadings(executable)(ctx, args, append(os.Environ(), "GOROOT="+root), os.Stdout, os.Stderr)
}

func treeRepairs(ctx context.Context, args []string, wall time.Duration, attempt func() (context.Context, context.CancelFunc)) error {
	if runtime.GOROOT() == "" {
		return runWithTreeToolchain(ctx, os.Args[1:])
	}
	var frozen treeManifest
	var split string
	commits := args[1:]
	if args[0] == "tree-replay" {
		if len(args) != 3 || args[2] != "development" && args[2] != "scoring" {
			return errors.New("tree-replay needs a manifest and development or scoring")
		}
		split = args[2]
		if err := jsonfile.DecodeStrict(args[1], &frozen); err != nil {
			return err
		}
		var err error
		commits, err = frozen.commits()
		if err != nil {
			return err
		}
	}
	root, err := gitauthority.RepositoryRoot(ctx, ".")
	if err != nil {
		return err
	}
	cases, err := treeCases(ctx, root, treeBoundary, commits)
	if err != nil {
		return err
	}
	set, err := treeCalibration(wall)
	if err != nil {
		return err
	}
	scratch, cache, modules, err := repairBench(ctx, root, "tree-")
	if scratch != "" {
		defer os.RemoveAll(scratch)
	}
	if err != nil {
		return err
	}
	manifest, inputs, err := set.build(root, repairJudge{tree: scratch, cache: cache, modules: modules}, cases, split, attempt)
	if err != nil {
		return err
	}
	if split != "" {
		if manifest.ID != frozen.ID || len(inputs) == 0 {
			return errors.New("tree repair replay changed or empty split")
		}
		return json.NewEncoder(os.Stdout).Encode(inputs)
	}
	return json.NewEncoder(os.Stdout).Encode(manifest)
}
