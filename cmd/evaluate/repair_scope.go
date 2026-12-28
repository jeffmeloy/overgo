package main

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/verifycmd"
)

// Every attempt of the first wave was assigned the production files its known repair changed (SQA-987), so the wave
// measures fixing inside a given file set and says nothing of finding it. A scope a worker could be given before
// anyone has repaired the base has to be read from the base: the packages its failing check tests, and the module's
// packages those import. scopeReaches are the scopes measured, the known repair's first and each wider than the last.
const (
	reachRepair  = "the known repair's files"
	reachChecks  = "the check's packages"
	reachOne     = "one import away"
	reachTwo     = "two imports away"
	reachImports = "every import"
)

var scopeReaches = []string{reachRepair, reachChecks, reachOne, reachTwo, reachImports}

const scopeRule = panelRule + "; the scorable repairs alone, each read at its base under five scopes: the production files the known repair changes, then the production and embedded files of the packages its checks test, of those and the module's packages they import, of those and what these import, and of every package of the module the checks reach; a scope holds a repair when every file the repair changes is in it, and shows it when the qualified worker's first request, built as its source builds it, excerpts a file or a line the repair changes"

//go:embed repair_scope.json
var scopeHeld []byte

// scopeReading is one repair under one scope: how much the worker is assigned, whether the fix can be made inside
// it, and whether the worker's first request shows where.
type scopeReading struct {
	Reach string
	// Listing is the bytes the scope's paths take in every request.
	Files, Listing int
	// Holds says every file the known repair changes is assigned, and Change that a first excerpt covers a line it
	// changes.
	Holds, Change bool
}

type scopedRepair struct {
	Rank     int
	Exposure string
	// Credited says the search's attempt at the repair, under the known repair's scope, stands as a solve.
	Credited bool
	Scopes   []scopeReading
}

type scopeDocument struct {
	Panel, Rule string
	// Search is the receipt of the search whose credits the repairs carry.
	Search  artifact.ID    `json:",omitzero"`
	Repairs []scopedRepair `json:",omitempty"`
	// Run is the qualified worker's run under the check's packages, as its receipt and its audit hold it.
	Run *searchBaseline `json:",omitempty"`
}

// scopedRule is the run that prices the narrowest scope read from the base. The search has read every scorable
// repair of the wave, so none is left to keep unread: the run takes each repair the scope can hold, and each the
// search credited, and leaves out those whose fix lies outside the scope and whose attempt already failed inside the
// known repair's own files.
const scopedRule = scopeRule + "; then the qualified worker once, in rank order, on each repair the check's packages hold and each the search credited, assigned the files of the check's packages as the base lists them"

// namedRule is the run that prices the named scope, taken the same way: each repair that scope holds, and each the
// search credited, so every repair the scoped run scored is scored again under the wider listing.
const namedRule = reachRule + "; then the qualified worker once, in rank order, on each repair the named scope holds and each the search credited, assigned the files of that scope as the base lists them"

// scopedRun is a run of the qualified worker under a scope read from the base: the name its command and its export
// carry, the kept table whose repairs it scores, that table's rule and its own, and the scope it assigns.
type scopedRun struct {
	name               string
	held               []byte
	table, rule, reach string
}

var scopedRuns = []scopedRun{
	{"scoped", scopeHeld, scopeRule, scopedRule, reachChecks},
	{"named", reachHeld, reachRule, namedRule, reachNamed},
	{"cited", scopeHeld, scopeRule, citedRule, reachChecks},
	{"fixed", scopeHeld, scopeRule, fixedRule, reachChecks},
	{"strategy", scopeHeld, scopeRule, strategyRule, reachChecks},
	{"recovery", scopeHeld, scopeRule, recoveryRule, reachChecks},
	{"advice", scopeHeld, scopeRule, interventionRule, reachChecks},
	{"placebo", scopeHeld, scopeRule, placeboRule, reachChecks},
}

// scopedRunOf finds a run under a scope by its name or by its rule.
func scopedRunOf(key string) (scopedRun, bool) {
	at := slices.IndexFunc(scopedRuns, func(r scopedRun) bool { return r.name == key || r.rule == key })
	if at < 0 {
		return scopedRun{}, false
	}
	return scopedRuns[at], true
}

// panelRun says whether a rule is a run over the frozen panel's repairs, whose size is its plan's.
func panelRun(rule string) bool {
	_, scoped := scopedRunOf(rule)
	return scoped || rule == searchRule
}

func (run scopedRun) usesLessons() bool {
	return run.rule == citedRule || run.rule == placeboRule || adviceRule(run.rule)
}

// planScoped reads the repairs a run under a scope scores off its kept table and assigns each the files of that
// scope, listed again at its base and held to the table's count.
func planScoped(ctx context.Context, store artifact.Reader, roots dataroot.Roots, root string, protocol presenceProtocol, run scopedRun) (plan searchPlan, err error) {
	table, err := scopeTable(run.held, run.table)
	if err != nil {
		return searchPlan{}, err
	}
	panel, err := frozenPanel()
	if err != nil {
		return searchPlan{}, err
	}
	if len(table.Repairs) == 0 || protocol.Wall != panel.Budget || protocol.Information != panel.Shows || protocol.Search.DigestHex() != freshWorker {
		return searchPlan{}, fmt.Errorf("the %s run scores its kept table at the %s level and %v a task on worker %s", run.name, panel.Shows, panel.Budget, freshWorker[:12])
	}
	if run.usesLessons() {
		plan, err = planLessons(ctx, store, root, protocol, table, panel, run.rule == placeboRule)
		if err != nil || !adviceRule(run.rule) {
			return plan, err
		}
		return plan.advice(ctx, root, protocol, run.rule, func(name string, p presenceProtocol) (presenceExport, error) {
			return liveLesson(ctx, store, roots, p, name)
		})
	}
	tasks, admitted, err := repairWave(ctx, store)
	if err != nil {
		return searchPlan{}, err
	}
	scratch, _, modules, err := repairBench(ctx, root, "scoped-")
	defer os.RemoveAll(scratch)
	if err != nil {
		return searchPlan{}, err
	}
	index := curation.NewLexicalIndex(repairWords)
	for _, row := range table.Repairs {
		at := slices.IndexFunc(row.Scopes, func(r scopeReading) bool { return r.Reach == run.reach })
		if at < 0 || row.Rank >= len(panel.Repairs) || panel.Repairs[row.Rank].Case == nil {
			return searchPlan{}, fmt.Errorf("the scope table reads rank %d as the panel does not", row.Rank)
		}
		if !row.Scopes[at].Holds && !row.Credited {
			continue
		}
		r := panel.Repairs[row.Rank]
		c, err := freshCase(ctx, root, tasks[r.Rank], admitted[r.Rank], 1)
		if err != nil {
			return searchPlan{}, err
		}
		c.Neighbor = r.Case.Neighbor
		judge := repairJudge{tree: filepath.Join(scratch, c.Base), task: c}
		if _, err := judge.checkout(ctx, root); err != nil {
			return searchPlan{}, err
		}
		reaches, err := importReaches(ctx, judge.tree, modules, c.Checks)
		if err == nil && run.reach == reachNamed {
			reaches[reachNamed], err = namedReach(index, judge.tree, reaches[reachChecks], r.Undo)
		}
		if err := errors.Join(err, os.RemoveAll(judge.tree)); err != nil {
			return searchPlan{}, err
		}
		if c.Paths = reaches[run.reach]; len(c.Paths) != row.Scopes[at].Files {
			return searchPlan{}, fmt.Errorf("rank %d lists %d files under %s, and the table %d", r.Rank, len(c.Paths), run.reach, row.Scopes[at].Files)
		}
		plan.cases, plan.ranks = append(plan.cases, c), append(plan.ranks, r.Rank)
		plan.exposures, plan.streams = append(plan.exposures, r.Exposure), append(plan.streams, r.Streams)
	}
	return plan, nil
}

// scopeTable reads a kept table of scopes and holds it to its rule.
func scopeTable(held []byte, rule string) (scopeDocument, error) {
	var d scopeDocument
	decoder := json.NewDecoder(bytes.NewReader(held))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&d); err != nil {
		return d, err
	}
	if d.Panel != presencePanel || d.Rule != rule {
		return d, errors.New("the scopes were read under another panel or rule")
	}
	return d, nil
}

// The import scopes hold 51 of the wave's 73 fixes only by listing a median 39 KB of paths, more than fits beside
// source in the worker's input window, and the check's packages hold 33. The worker's tools each take a path, so it
// reaches no file it is not listed. reachNamed is a scope read from the base that stays small: the check's packages,
// and the module's files the failing tests' own source names most, for as many listing bytes again.
const reachNamed = "the check's packages and the files its failing tests name"

const reachRule = panelRule + "; the scorable repairs alone, each read at its base under two scopes: the production and embedded files of the packages its checks test, then those and the production files of cmd and internal that the source of its failing tests names most, ranked by the BM25 of that source's words over each file's and taken in rank order until one more would give them more listing bytes than the packages' own; a scope holds a repair when every file the repair changes is in it"

//go:embed repair_reach.json
var reachHeld []byte

// namedReach widens a listing read from a base's tree, whose tests are the repair's own, by the files the failing
// tests name: every production file of cmd and internal is a document of its words, as the worker's source splits
// them, the query is the words of the failing test functions, and the files are taken in rank order, ties by path,
// while they fit in as many listing bytes as the listing already takes.
func namedReach(index *curation.LexicalIndex, tree string, listed, failing []string) ([]string, error) {
	documents := map[string]string{}
	var query []string
	for _, top := range []string{"cmd", "internal"} {
		err := filepath.WalkDir(filepath.Join(tree, top), func(path string, entry fs.DirEntry, err error) error {
			if err != nil || entry.IsDir() {
				return err
			}
			name, err := filepath.Rel(tree, path)
			if err != nil {
				return err
			}
			name = filepath.ToSlash(name)
			test := strings.HasSuffix(name, "_test.go")
			if !test && !strings.HasSuffix(name, ".go") && !strings.HasSuffix(name, ".js") && !strings.HasSuffix(name, ".json") {
				return nil
			}
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			if !test {
				documents[name] = string(data)
				return nil
			}
			for _, test := range failing {
				if _, body, found := strings.Cut(string(data), "\nfunc "+test+"("); found {
					body, _, _ = strings.Cut(body, "\nfunc ")
					query = append(query, repairWords(test+" "+body)...)
				}
			}
			return nil
		})
		if err != nil {
			return nil, err
		}
	}
	if len(query) == 0 {
		return nil, errors.New("the tree declares none of the failing tests")
	}
	room := 0
	for _, path := range listed {
		room += len(path) + 1
	}
	reach := slices.Clone(listed)
	index.Fit(documents)
	for _, hit := range index.Rank(query) {
		if slices.Contains(listed, hit.Name) {
			continue
		}
		if room -= len(hit.Name) + 1; room < 0 {
			break
		}
		reach = append(reach, hit.Name)
	}
	slices.Sort(reach)
	return reach, nil
}

// readReach reads every scorable repair of the frozen panel under the check's packages and under the named scope,
// host only and without a sandbox run, so no reading says what a first excerpt shows, and prints the table the
// repository keeps. It refuses once the table is kept.
func readReach(ctx context.Context) (err error) {
	d, err := scopeTable(reachHeld, reachRule)
	if err != nil {
		return err
	}
	if len(d.Repairs) > 0 {
		return errors.New("the named scope is read once, of the panel as the search scored it")
	}
	panel, err := frozenPanel()
	if err != nil {
		return err
	}
	search, err := heldSearch()
	if err != nil {
		return err
	}
	if search.Run == nil {
		return errors.New("no search of the panel is kept")
	}
	d.Search = search.Run.Receipt
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	db, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, db.Close()) }()
	tasks, admitted, err := repairWave(ctx, db)
	if err != nil {
		return err
	}
	root, err := os.Getwd()
	if err != nil {
		return err
	}
	scratch, _, modules, err := repairBench(ctx, root, "reach-")
	defer os.RemoveAll(scratch)
	if err != nil {
		return err
	}
	index := curation.NewLexicalIndex(repairWords)
	for _, r := range panel.Repairs {
		if r.Case == nil {
			continue
		}
		c, err := freshCase(ctx, root, tasks[r.Rank], admitted[r.Rank], panel.Wave)
		if err != nil {
			return err
		}
		judge := repairJudge{tree: filepath.Join(scratch, c.Base), task: c}
		if _, err := judge.checkout(ctx, root); err != nil {
			return err
		}
		reaches, err := importReaches(ctx, judge.tree, modules, c.Checks)
		if err == nil {
			reaches[reachNamed], err = namedReach(index, judge.tree, reaches[reachChecks], r.Undo)
		}
		if err := errors.Join(err, os.RemoveAll(judge.tree)); err != nil {
			return fmt.Errorf("rank %d: %w", r.Rank, err)
		}
		row := scopedRepair{Rank: r.Rank, Exposure: r.Exposure, Credited: slices.ContainsFunc(search.Run.Audited, func(s auditedSolve) bool { return s.Base == c.Base && len(s.Broke) == 0 })}
		for _, reach := range []string{reachChecks, reachNamed} {
			reading := scopeReading{Reach: reach, Files: len(reaches[reach]), Holds: true}
			for _, path := range reaches[reach] {
				reading.Listing += len(path) + 1
			}
			for _, path := range c.Paths {
				reading.Holds = reading.Holds && slices.Contains(reaches[reach], path)
			}
			row.Scopes = append(row.Scopes, reading)
		}
		fmt.Fprintf(os.Stderr, "rank %d: %d files named beyond %d (holds %t)\n", r.Rank, row.Scopes[1].Files-row.Scopes[0].Files, row.Scopes[0].Files, row.Scopes[1].Holds)
		d.Repairs = append(d.Repairs, row)
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	return encoder.Encode(d)
}

// importReaches lists, at a base's tree, the files a patch may change under each scope read from the base: the
// check's packages, then one, two and every import further into the module. The roots take their tests' imports too,
// since a failing test reaches production code through them.
func importReaches(ctx context.Context, tree, modules string, checks []string) (map[string][]string, error) {
	listed, err := processcontrol.Output(ctx, processcontrol.Command{Path: "go", Dir: tree, Args: []string{"list", "-e", "-json=ImportPath,Dir,GoFiles,CgoFiles,IgnoredGoFiles,EmbedFiles,Imports,TestImports,XTestImports", "./..."},
		Env: append(os.Environ(), "GOFLAGS=-mod=mod", "GOPROXY=off", "GOTOOLCHAIN=local", "GOMODCACHE="+modules)})
	if err != nil {
		return nil, err
	}
	type listing struct {
		ImportPath, Dir                               string
		GoFiles, CgoFiles, IgnoredGoFiles, EmbedFiles []string
		Imports, TestImports, XTestImports            []string
	}
	packages, at := map[string]listing{}, map[string]string{}
	for decoder := json.NewDecoder(bytes.NewReader(listed)); decoder.More(); {
		var p listing
		if err := decoder.Decode(&p); err != nil {
			return nil, err
		}
		dir, err := filepath.Rel(tree, p.Dir)
		if err != nil {
			return nil, err
		}
		p.Dir = filepath.ToSlash(dir)
		packages[p.ImportPath], at[p.Dir] = p, p.ImportPath
	}
	var frontier []string
	seen := map[string]bool{}
	reach := func(path string) {
		if _, module := packages[path]; module && !seen[path] {
			seen[path] = true
			frontier = append(frontier, path)
		}
	}
	for _, check := range checks {
		parsed, err := verifycmd.ParseVerify(check)
		if err != nil {
			return nil, err
		}
		for _, seg := range parsed.Segments {
			for _, pattern := range seg.Packages {
				dir, under := strings.CutSuffix(strings.TrimPrefix(filepath.ToSlash(filepath.Clean(pattern)), "./"), "/...")
				for held, path := range at {
					if held == dir || under && strings.HasPrefix(held, dir+"/") {
						reach(path)
					}
				}
			}
		}
	}
	if len(frontier) == 0 {
		return nil, errors.New("the checks name no package of the base")
	}
	slices.Sort(frontier)
	var files []string
	reaches := map[string][]string{}
	for depth := 0; len(frontier) > 0; depth++ {
		level := frontier
		frontier = nil
		for _, path := range level {
			p := packages[path]
			for _, name := range slices.Concat(p.GoFiles, p.CgoFiles, p.IgnoredGoFiles, p.EmbedFiles) {
				name = p.Dir + "/" + name
				inside := strings.HasPrefix(name, "cmd/") || strings.HasPrefix(name, "internal/")
				source := strings.HasSuffix(name, ".go") || strings.HasSuffix(name, ".js") || strings.HasSuffix(name, ".json")
				// The judge classes a repair's files the same way: tests are read, and these may be changed.
				if inside && source && !strings.HasSuffix(name, "_test.go") && !slices.Contains(files, name) {
					files = append(files, name)
				}
			}
			imports := p.Imports
			if depth == 0 {
				imports = slices.Concat(p.Imports, p.TestImports, p.XTestImports)
			}
			for _, next := range imports {
				reach(next)
			}
		}
		slices.Sort(frontier)
		if named := depth + 1; named < len(scopeReaches)-1 {
			reaches[scopeReaches[named]] = slices.Sorted(slices.Values(files))
		}
	}
	// A module that ends before three imports has every import at its last level.
	for i := 2; i < len(scopeReaches)-1; i++ {
		if _, held := reaches[scopeReaches[i]]; !held {
			reaches[scopeReaches[i]] = reaches[scopeReaches[i-1]]
		}
	}
	reaches[reachImports] = slices.Sorted(slices.Values(files))
	return reaches, nil
}

// scopes reads one repair at its base under every scope. The base's failure is the judge's own undo run, and each
// scope's first request is built as the worker's source builds it: the failing names, the terms of the assertion the
// assigned source also holds, and the excerpts it ranks first.
func (c presenceCase) scopes(ctx context.Context, root, scratch, cache, modules string, protocol presenceProtocol) ([]scopeReading, error) {
	judge := repairJudge{tree: filepath.Join(scratch, c.Base), cache: cache, modules: modules, task: c, shows: protocol.Information}
	defer os.RemoveAll(judge.tree)
	view, err := judge.checkout(ctx, root)
	if err != nil {
		return nil, err
	}
	var names, assertions, streams []string
	said := ""
	for _, check := range c.Checks {
		var assertion string
		name, output, err := judge.run(ctx, c.undoCheck(check), &assertion, &streams)
		if err != nil || name == "" {
			return nil, errors.Join(err, fmt.Errorf("missing undo assertion for %s", check))
		}
		names, assertions, said = append(names, name), append(assertions, assertion), said+output
	}
	// The lines of the base the known repair changes, by file, as the attempt scores read them.
	changed := map[string][]bool{}
	for _, path := range c.Paths {
		if changed[path], err = repairLines(ctx, c, path, strings.Count(view[path], "\n")+1); err != nil {
			return nil, err
		}
	}
	reaches, err := importReaches(ctx, judge.tree, modules, c.Checks)
	if err != nil {
		return nil, err
	}
	reaches[reachRepair] = c.Paths
	var readings []scopeReading
	for _, reach := range scopeReaches {
		r := scopeReading{Reach: reach, Holds: true}
		q := repairRequest{prompt: protocol.Prompt, failure: "failed " + strings.Join(names, ", "), output: said, paths: reaches[reach], turn: 1, turns: protocol.Turns, inputBytes: protocol.inputLimit()}
		files := map[string]string{}
		for _, path := range c.tests {
			if source, readable := view[path]; readable {
				files[path], q.tests = source, append(q.tests, path)
			}
		}
		for _, path := range q.paths {
			data, err := os.ReadFile(filepath.Join(judge.tree, path))
			if err != nil && !errors.Is(err, os.ErrNotExist) {
				return nil, err
			}
			files[path] = string(data)
			r.Files, r.Listing = r.Files+1, r.Listing+len(path)+1
		}
		for path := range changed {
			r.Holds = r.Holds && slices.Contains(q.paths, path)
		}
		if hints := repairHints(strings.Join(assertions, " "), q.paths, files); len(hints) > 0 {
			q.failure += "\nTerms from the base failure also found in assigned source: " + strings.Join(hints, ", ")
		}
		for _, excerpt := range q.excerpts(files) {
			// An excerpt opens with its file and first line, and its text follows.
			header, text, _ := strings.Cut(excerpt, "\n")
			path, line, _ := strings.Cut(strings.TrimSuffix(header, ")"), " (line ")
			first, err := strconv.Atoi(line)
			if err != nil {
				return nil, fmt.Errorf("unread excerpt %q: %w", header, err)
			}
			lines, fixed := changed[path]
			past := min(first+max(1, strings.Count(text, "\n")), len(lines)+1)
			r.Change = r.Change || fixed && first < past && slices.Contains(lines[first-1:past-1], true)
		}
		readings = append(readings, r)
	}
	return readings, nil
}

// readScopes reads every scorable repair of the frozen panel under each scope, host only, and prints the table the
// repository keeps. It refuses once the table is kept.
func readScopes(ctx context.Context) (err error) {
	d, err := scopeTable(scopeHeld, scopeRule)
	if err != nil {
		return err
	}
	if len(d.Repairs) > 0 {
		return errors.New("the scopes are read once, of the panel as the search scored it")
	}
	panel, err := frozenPanel()
	if err != nil {
		return err
	}
	search, err := heldSearch()
	if err != nil {
		return err
	}
	if search.Run == nil {
		return errors.New("no search of the panel is kept")
	}
	d.Search = search.Run.Receipt
	credited := map[string]bool{}
	for _, solve := range search.Run.Audited {
		credited[solve.Base] = len(solve.Broke) == 0
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	db, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, db.Close()) }()
	tasks, admitted, err := repairWave(ctx, db)
	if err != nil {
		return err
	}
	root, err := os.Getwd()
	if err != nil {
		return err
	}
	scratch, cache, modules, err := repairBench(ctx, root, "scope-")
	defer os.RemoveAll(scratch)
	if err != nil {
		return err
	}
	for _, r := range panel.Repairs {
		if r.Case == nil {
			continue
		}
		c, err := freshCase(ctx, root, tasks[r.Rank], admitted[r.Rank], 1)
		if err != nil {
			return err
		}
		c.Neighbor = r.Case.Neighbor
		readings, err := c.scopes(ctx, root, scratch, cache, modules, search.Run.Protocol)
		if err != nil {
			return fmt.Errorf("rank %d: %w", r.Rank, err)
		}
		last := readings[len(readings)-1]
		fmt.Fprintf(os.Stderr, "rank %d: %d files in the known repair, %d in every import (holds %t, shows %t)\n", r.Rank, readings[0].Files, last.Files, last.Holds, last.Change)
		d.Repairs = append(d.Repairs, scopedRepair{Rank: r.Rank, Exposure: r.Exposure, Credited: credited[c.Base], Scopes: readings})
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	return encoder.Encode(d)
}
