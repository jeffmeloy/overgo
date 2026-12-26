package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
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
	"overgo/internal/processcontrol"
	"overgo/internal/testevidence"
	"overgo/internal/verifycmd"
)

// A verified patch passed its checks and one neighbor inside the attempt's wall. That is a narrow reading of a
// repair. The audit takes the wide one after the reading is complete, where its cost charges no attempt: the whole
// tree's build and the suites of the packages the patch touches, against the same on the known repair. The judge's
// own source is the qualified worker's and is not part of this file.
//
// Stage one's rank 48 is why a reviewer's test is part of it (receipt f43d72a1, SQA-984). The patch swaps a rule the
// known repair kept, and every reading the repository held at that commit passes on it: 753 builds and tests, the
// whole-tree ones among them. What shows the difference is a test nobody had written. So a review counts here as
// what it can show: a test kept in repair_reviews.json that passes on the known repair, run with the suites.
const auditRule = "a verified patch is rebuilt from its attempt's kept edits and must verify again; outside the attempt's wall, on the known repair and on the patch, hidden tests in place, every package of the tree is built with its tests, and the packages the checks run and the patch changes run every test, plainly and under each build tag the repair's own tests sit behind, the card's aside; a reviewer's objection is a test kept for the repair, which must pass on the known repair and runs with those suites; what passes on the known repair and not on the patch runs once more on each, and a patch that repeats a difference loses its credit"

//go:embed repair_reviews.json
var reviewsHeld []byte

// solveReview is a reviewer's objection to what a repair's check lets through, as the test that shows it. It is
// kept for the repair, not for one patch: every verified patch of that base is read by it.
type solveReview struct {
	Base, Finding, Why, Path string
	Tests                    []string
	Source                   string
}

// reviewsOf reads the kept reviews of the repair of one base.
func reviewsOf(base string) ([]solveReview, error) {
	var reviews []solveReview
	decoder := json.NewDecoder(bytes.NewReader(reviewsHeld))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&reviews); err != nil {
		return nil, err
	}
	return slices.DeleteFunc(reviews, func(review solveReview) bool { return review.Base != base }), nil
}

var auditEvidence = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/repair-solve-audit/v1"}

// auditedSolve is one verified patch as the audit read it. Held counts the tests that pass on the known repair,
// which are the only ones a patch can be held to. Broke names the ones the patch failed twice.
type auditedSolve struct {
	Base     string
	Revision artifact.ID
	Packages []string
	Tags     []string `json:",omitempty"`
	Reviews  []string `json:",omitempty"`
	Held     int
	Broke    []string `json:",omitempty"`
	Streams  []string
	Wall     time.Duration
}

// solveAudit is the audit of one reading. Reviews is the digest of the kept reviews it ran with, so a review added
// later audits the reading again.
type solveAudit struct {
	Rule    string
	Reading artifact.ID
	Reviews string
	Solves  []auditedSolve `json:",omitempty"`
}

// withdrawn says whether the audit took back the credit of the patch verified on a base.
func (s *solveAudit) withdrawn(base string) bool {
	return s != nil && slices.ContainsFunc(s.Solves, func(solve auditedSolve) bool { return solve.Base == base && len(solve.Broke) > 0 })
}

// revision rebuilds the files the attempt's last judged patch left, from the edits the judge applied and kept. A
// refused or untested patch changed nothing, and the judge rolled back a patch that did not build.
func (a presenceAttempt) revision(files map[string]string) (map[string]string, error) {
	files = maps.Clone(files)
	for _, turn := range a.Turns {
		calls := turn.Reply.ToolCalls
		if len(calls) != 1 || calls[0].Function.Name != "repair.patch" || len(turn.Streams) == 0 || strings.HasPrefix(turn.Result, "refused:") {
			continue
		}
		edits, err := repairCalls(calls[0].Function)
		if err != nil {
			return nil, fmt.Errorf("replay admitted patch: %w", err)
		}
		staged := maps.Clone(files)
		for _, raw := range edits {
			var edit struct{ Path, Old, New string }
			if err := json.Unmarshal(raw, &edit); err != nil {
				return nil, err
			}
			source, assigned := staged[edit.Path]
			if !assigned || !strings.Contains(source, edit.Old) {
				return nil, fmt.Errorf("cannot replay patch to %s", edit.Path)
			}
			staged[edit.Path] = strings.Replace(source, edit.Old, edit.New, 1)
		}
		if !strings.HasSuffix(turn.verdict(), " (rolled back)") {
			files = staged
		}
	}
	return files, nil
}

// suite runs go test over whole packages in the sandbox the judge runs a check in, and names what passes: each
// top-level test as "package Test", and each package by its path alone. With no names it runs every test, and with
// the name of no test it only builds each package with its tests. Only the known repair, which is the repository's
// own history, may write the build cache; a patch builds over a disposable copy of it. A failing test or build is a
// reading here, not an error.
func (j repairJudge) suite(ctx context.Context, packages, env []string, tag string, names []string, known bool) (passed []string, stream string, err error) {
	args := []string{"--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--dir", "/tmp/home", "--dir", "/tmp/data", "--ro-bind", runtime.GOROOT(), "/go", "--ro-bind", j.modules, "/modules", "--ro-bind", j.tree, "/src", "--chdir", "/src"}
	if !slices.Contains(packages, "./internal/repoanalysis") && !slices.Contains(env, "OVERGO_WEBUI_LANE=1") {
		args = append(args, "--tmpfs", "/src/.git")
	}
	if known {
		args = append(args, "--bind", j.cache, "/cache")
	} else {
		args = append(args, "--overlay-src", j.cache, "--tmp-overlay", "/cache")
	}
	args = append(args, "/go/bin/go", "test", "-json", "-count=1")
	if tag != "" {
		args = append(args, "-tags", tag)
	}
	if len(names) > 0 {
		args = append(args, "-run", "^("+strings.Join(names, "|")+")$")
	}
	args = append(args, packages...)
	sandbox := []string{"PATH=/go/bin:/usr/bin", "HOME=/tmp/home", "GOCACHE=/cache", "GOMODCACHE=/modules", "GOPROXY=off", "GOTOOLCHAIN=local", "GOFLAGS=-buildvcs=false", "OVERGO_DATA_ROOT=/tmp/data", "GIT_OPTIONAL_LOCKS=0", "CHROMIUM_USER_FLAGS=--disable-gpu"}
	report, runErr := testevidence.RunGoTestCommand(ctx, processcontrol.Command{Path: "bwrap", Args: args, Env: append(sandbox, env...)}, testevidence.GoTestOptions{DiagnosticBytes: processcontrol.DiagnosticTailBytes})
	if err := ctx.Err(); err != nil {
		return nil, "", err
	}
	if len(report.Executions) == 0 {
		return nil, "", errors.Join(runErr, errors.New("the package suites did not run"))
	}
	for _, pkg := range report.Executions {
		// A package's own pass is the reading of a build. Where tests run, theirs are.
		if pkg.Action == "pass" && slices.Equal(names, []string{""}) {
			passed = append(passed, pkg.Package)
		}
	}
	for _, test := range report.TestCosts() {
		if test.Action == "pass" && !strings.Contains(test.Name, "/") {
			passed = append(passed, test.Package+" "+test.Name)
		}
	}
	slices.Sort(passed)
	return slices.Compact(passed), report.StreamDigest, nil
}

// place writes files into the judge's tree. A path its revision does not hold is no file there.
func (j repairJudge) place(files map[string]string, held map[string]bool) error {
	for name, source := range files {
		target := filepath.Join(j.tree, name)
		if !held[name] {
			if err := os.Remove(target); err != nil && !errors.Is(err, os.ErrNotExist) {
				return err
			}
			continue
		}
		if err := os.WriteFile(target, []byte(source), 0600); err != nil {
			return err
		}
	}
	return nil
}

// hostTags are the build tags the repair's own tests sit behind, the card's aside. The judge's check builds none of
// them, so a test the repair's author changed behind one has not yet read the patch.
func (j repairJudge) hostTags() ([]string, error) {
	var tags []string
	for _, name := range j.task.tests {
		data, err := os.ReadFile(filepath.Join(j.tree, name))
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
		for line := range strings.Lines(string(data)) {
			if strings.HasPrefix(line, "package ") {
				break
			}
			tag, guarded := strings.CutPrefix(strings.TrimSpace(line), "//go:build ")
			if guarded && !strings.ContainsAny(tag, " !|&()") && !slices.Contains(strings.Split(verifycmd.CardTags, ","), tag) {
				tags = append(tags, tag)
			}
		}
	}
	slices.Sort(tags)
	return slices.Compact(tags), nil
}

// auditRun is one reading the audit takes on both revisions: packages under a build tag, as tests or as builds.
type auditRun struct {
	packages []string
	tag      string
	names    []string
}

// audit reads one verified patch by the rule. The tree is the judge's own: the base with the repair's hidden tests
// in place.
func (c presenceCase) audit(ctx context.Context, root, scratch, cache, modules, shows string, a presenceAttempt) (auditedSolve, error) {
	started := time.Now()
	judge := repairJudge{tree: filepath.Join(scratch, c.Base), cache: cache, modules: modules, task: c, shows: shows}
	defer os.RemoveAll(judge.tree)
	files, err := judge.checkout(ctx, root)
	if err != nil {
		return auditedSolve{}, err
	}
	patch, err := a.revision(files)
	if err != nil {
		return auditedSolve{}, err
	}
	solve := auditedSolve{Base: c.Base}
	if solve.Revision, err = artifact.JSONID(artifact.KindEvidence, patch); err != nil {
		return auditedSolve{}, err
	}
	var env []string
	for _, check := range c.Checks {
		parsed, err := verifycmd.ParseVerify(check)
		if err != nil {
			return auditedSolve{}, err
		}
		for _, seg := range parsed.Segments {
			solve.Packages = append(solve.Packages, seg.Packages...)
			env = append(env, seg.Env...)
		}
	}
	reviews, err := reviewsOf(c.Base)
	if err != nil {
		return auditedSolve{}, err
	}
	for _, review := range reviews {
		if err := os.WriteFile(filepath.Join(judge.tree, review.Path), []byte(review.Source), 0600); err != nil {
			return auditedSolve{}, err
		}
		solve.Packages = append(solve.Packages, "./"+path.Dir(review.Path))
		solve.Reviews = append(solve.Reviews, review.Tests...)
	}
	// A run that assigns a scope read from the base can leave a file of the known repair out of it. The audit still
	// stands the whole repair beside the patch, and such a file is under the patch as the base has it.
	names := slices.Clone(c.Paths)
	known, err := gitauthority.Query(ctx, root, "diff", "--name-only", "--no-renames", c.Base, c.solution, "--", "cmd", "internal")
	if err != nil {
		return auditedSolve{}, err
	}
	for name := range strings.FieldsSeq(string(known)) {
		if strings.HasSuffix(name, "_test.go") || slices.Contains(names, name) {
			continue
		}
		data, err := os.ReadFile(filepath.Join(judge.tree, name))
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return auditedSolve{}, err
		}
		files[name], patch[name] = string(data), string(data)
		names = append(names, name)
	}
	// The tree moves between three states of those paths: the base, the known repair and the patch.
	base, repair, edited := map[string]string{}, map[string]string{}, map[string]string{}
	based, kept, written := map[string]bool{}, map[string]bool{}, map[string]bool{}
	// A scope read from the base lists hundreds of paths, so the known repair's side of them is read in one process.
	blobs := make([]string, len(names))
	for at, name := range names {
		blobs[at] = c.solution + ":" + name
	}
	solution, err := gitauthority.Objects(ctx, root, blobs)
	if err != nil {
		return auditedSolve{}, err
	}
	for at, name := range names {
		_, err := os.Stat(filepath.Join(judge.tree, name))
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return auditedSolve{}, err
		}
		base[name], based[name] = files[name], err == nil
		edited[name], written[name] = patch[name], err == nil || patch[name] != ""
		data, held := solution[blobs[at]]
		repair[name], kept[name] = string(data), held
		if patch[name] != files[name] && strings.HasSuffix(name, ".go") {
			solve.Packages = append(solve.Packages, "./"+path.Dir(name))
		}
	}
	slices.Sort(solve.Packages)
	solve.Packages = slices.Compact(solve.Packages)
	slices.Sort(env)
	env = slices.Compact(env)
	if solve.Tags, err = judge.hostTags(); err != nil {
		return auditedSolve{}, err
	}
	// Every package of the tree is built with its tests, and the touched packages run theirs, plainly and under each tag.
	runs := []auditRun{{packages: []string{"./..."}, names: []string{""}}, {packages: solve.Packages}}
	for _, tag := range solve.Tags {
		runs = append(runs, auditRun{packages: solve.Packages, tag: tag})
	}
	read := func(known bool, runs []auditRun) ([][]string, error) {
		readings := make([][]string, len(runs))
		for i, run := range runs {
			var stream string
			if readings[i], stream, err = judge.suite(ctx, run.packages, env, run.tag, run.names, known); err != nil {
				return nil, err
			}
			solve.Streams = append(solve.Streams, stream)
		}
		return readings, nil
	}
	if err := judge.place(repair, kept); err != nil {
		return auditedSolve{}, err
	}
	held, err := read(true, runs)
	if err != nil {
		return auditedSolve{}, err
	}
	for _, test := range solve.Reviews {
		if !slices.ContainsFunc(held[1], func(passed string) bool { return strings.HasSuffix(passed, " "+test) }) {
			return auditedSolve{}, fmt.Errorf("the review %s of %s does not pass on the known repair", test, c.Base)
		}
	}
	// The judge's own grading places the patch over the base, and says whether the rebuilt patch is the one it credited.
	if err := judge.place(base, based); err != nil {
		return auditedSolve{}, err
	}
	if result, _, err := judge.grade(ctx, maps.Clone(files), patch, &solve.Streams); err != nil || result != "verified" {
		return auditedSolve{}, errors.Join(err, fmt.Errorf("the patch rebuilt for %s does not verify again: %s", c.Base, result))
	}
	passed, err := read(false, runs)
	if err != nil {
		return auditedSolve{}, err
	}
	// One run each cannot tell a broken test from one that fails now and then. A difference must repeat to count.
	var again []auditRun
	lost := make([][]string, len(runs))
	for i, run := range runs {
		solve.Held += len(held[i])
		lost[i] = slices.DeleteFunc(held[i], func(test string) bool { return slices.Contains(passed[i], test) })
		if len(lost[i]) == 0 {
			continue
		}
		if len(run.names) == 0 {
			for _, test := range lost[i] {
				if _, name, named := strings.Cut(test, " "); named {
					run.names = append(run.names, name)
				}
			}
			slices.Sort(run.names)
			run.names = slices.Compact(run.names)
		}
		again = append(again, run)
		lost[len(again)-1] = lost[i]
	}
	if len(again) > 0 {
		passed, err = read(false, again)
		if err != nil {
			return auditedSolve{}, err
		}
		if err := judge.place(repair, kept); err != nil {
			return auditedSolve{}, err
		}
		if held, err = read(true, again); err != nil {
			return auditedSolve{}, err
		}
		for i, run := range again {
			for _, test := range lost[i] {
				if slices.Contains(held[i], test) && !slices.Contains(passed[i], test) {
					solve.Broke = append(solve.Broke, strings.TrimSpace(test+" "+run.tag))
				}
			}
		}
	}
	solve.Wall = time.Since(started)
	return solve, nil
}

// audited returns the audit of a complete reading, running it the first time and reading it from the store after.
// It moves an alias beside the reading's own, so one reading is audited once under one rule.
func (p presenceReading) audited(ctx context.Context, store artifact.Reader, roots dataroot.Roots, cases []presenceCase, reading artifact.ID, alias, root string) (solveAudit, artifact.ID, error) {
	previous, found, err := store.ResolveAlias(ctx, alias)
	if err != nil {
		return solveAudit{}, artifact.ID{}, err
	}
	reviews := fmt.Sprintf("%x", sha256.Sum256(reviewsHeld))
	audit := solveAudit{Rule: auditRule, Reading: reading, Reviews: reviews}
	if found {
		stored, err := artifact.RequireJSON[solveAudit](ctx, store, auditEvidence, previous)
		if err != nil {
			return solveAudit{}, artifact.ID{}, err
		}
		if stored.Reading == reading && stored.Rule == auditRule && stored.Reviews == reviews {
			if err := stored.checkPrefix(p); err != nil {
				return solveAudit{}, artifact.ID{}, err
			}
			if len(stored.Solves) == p.Solved {
				return stored, previous, nil
			}
			audit = stored
		}
	}
	var reused []auditedSolve
	if p.Protocol.Shown != "" {
		table, err := scopeTable(scopeHeld, scopeRule)
		if err != nil {
			return solveAudit{}, artifact.ID{}, err
		}
		reused = table.Run.Audited
	}
	scratch, cache, modules, err := repairBench(ctx, root, "audit-")
	defer os.RemoveAll(scratch)
	if err != nil {
		return solveAudit{}, artifact.ID{}, err
	}
	publish := func() (artifact.ID, error) {
		record, err := artifact.JSONContent(auditEvidence, audit)
		if err != nil {
			return artifact.ID{}, err
		}
		return record.Descriptor.ID, keepEvidence(context.WithoutCancel(ctx), roots.Store, "evaluation/solve-audit/", record, alias, previous, reading)
	}
	next, screened := 0, 0
	for i, a := range p.Attempts {
		if a.Outcome != "verified" {
			continue
		}
		next++
		if i >= len(p.Reused) && screened < len(p.Screened) {
			if next > len(audit.Solves) {
				audit.Solves = append(audit.Solves, p.Screened[screened])
			}
			screened++
			continue
		}
		if next <= len(audit.Solves) {
			continue
		}
		if i < len(p.Reused) && p.Protocol.Shown != "" {
			at := slices.IndexFunc(reused, func(s auditedSolve) bool { return s.Base == a.Base })
			if at < 0 {
				return solveAudit{}, artifact.ID{}, fmt.Errorf("missing scoped audit of reused solve %s", a.Base)
			}
			audit.Solves = append(audit.Solves, reused[at])
			continue
		}
		solve, err := cases[i].audit(ctx, root, scratch, cache, modules, p.Protocol.Information, a)
		if err != nil {
			return solveAudit{}, artifact.ID{}, err
		}
		fmt.Fprintf(os.Stderr, "audited %d/%d: %d tests held, %d broken, in %v\n", i+1, len(p.Attempts), solve.Held, len(solve.Broke), solve.Wall.Round(time.Second))
		audit.Solves = append(audit.Solves, solve)
		// Keep a verified prefix beside the immutable reading. The same alias
		// can serve as a final audit only once every solve is covered.
		if adviceRule(p.Protocol.Rule) && next < p.Solved {
			previous, err = publish()
			if err != nil {
				return solveAudit{}, artifact.ID{}, err
			}
		}
	}
	id, err := publish()
	return audit, id, err
}

func (s solveAudit) checkPrefix(p presenceReading) error {
	next := 0
	for _, a := range p.Attempts {
		if a.Outcome != "verified" || next == len(s.Solves) {
			continue
		}
		solve := s.Solves[next]
		if a.Base != solve.Base || solve.Wall <= 0 || !solve.Revision.Valid() || solve.Held <= 0 || len(solve.Streams) == 0 {
			return fmt.Errorf("invalid audit prefix at %s", a.Base)
		}
		next++
	}
	if next != len(s.Solves) {
		return errors.New("extra solves in audit")
	}
	return nil
}

// conclude audits a complete reading's verified patches and exports the reading with what the audit found.
func (p presenceReading) conclude(ctx context.Context, store artifact.Reader, roots dataroot.Roots, cases []presenceCase, reading artifact.ID, protocol presenceProtocol, alias, root string, plan searchPlan) error {
	if err := p.verify(protocol); err != nil {
		return err
	}
	if plan.screen != nil {
		if err := plan.checkReuse(p); err != nil {
			return err
		}
	}
	audit, receipt, err := p.audited(ctx, store, roots, cases, reading, alias+".audit", root)
	if err != nil {
		return err
	}
	return p.export(roots, reading, protocol, &audit, receipt, plan)
}
