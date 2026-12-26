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
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/verifycmd"
)

// The fresh repairs are the worker's qualification: 24 repairs of the first wave it has never been run on, frozen
// before it reads one. The rule places them, the harness alone checks each (the base fails by assertion, the known
// repair passes its checks and a neighbor), and no model runs. The worker's own source is not part of this file, so
// freezing changes nothing of the worker the spent ladder measured.
const (
	freshRule = "wave 1, the 68 ranks in neither spent set in rank order, positions floor((2*i+1)*68/48), i=0..23, even i in stage one; a rank whose known repair does not reproduce and verify in the sandbox gives way to the next unseen rank above that the rule places nowhere; the neighbor is the first test by name beside the repair's own tests, then of its package, that passes on the known repair"
	// freshWorker is the search policy of the worker the ladder measured where the tests are read.
	freshWorker = "4e839e4ef4558ca2109e8451e6ca120b01433324045940f8964411a003d9b6a1"
	freshCount  = 24
	// A known repair is offered this many neighbors.
	freshNeighborTries = 4
)

//go:embed repair_fresh.json
var freshFrozen []byte

// freshControl is one frozen repair: where the rule placed it, the case the worker is given, the assertions its base
// fails by, and the streams of its known repair passing every check and the neighbor.
type freshControl struct {
	Rank, Stage int
	Case        presenceCase
	Undo        []string
	Streams     []string
	Judge       time.Duration
}

type freshRefusal struct {
	Rank int
	Why  string
}

type freshDocument struct {
	Panel, Rule string
	Budget      time.Duration  `json:",omitzero"`
	Cases       []freshControl `json:",omitempty"`
	Refused     []freshRefusal `json:",omitempty"`
}

// freshUnseen lists the first wave's ranks neither spent set holds.
func freshUnseen() []int {
	spent := map[int]bool{}
	for i, pin := range presencePins {
		spent[pin.Rank], spent[(2*i+1)*92/24] = true, true
	}
	var unseen []int
	for rank := range 92 {
		if !spent[rank] {
			unseen = append(unseen, rank)
		}
	}
	return unseen
}

// placed replays the rule over the ranks a document refused: the rank each position ends at.
func (d freshDocument) placed() ([]int, error) {
	unseen := freshUnseen()
	natural, refused, used := map[int]bool{}, map[int]bool{}, map[int]bool{}
	for i := range freshCount {
		natural[(2*i+1)*len(unseen)/(2*freshCount)] = true
	}
	for _, refusal := range d.Refused {
		if refused[refusal.Rank] || strings.TrimSpace(refusal.Why) == "" {
			return nil, fmt.Errorf("rank %d is refused twice or for nothing", refusal.Rank)
		}
		refused[refusal.Rank] = true
	}
	ranks, looked := make([]int, freshCount), map[int]bool{}
	for i := range ranks {
		at := (2*i + 1) * len(unseen) / (2 * freshCount)
		// A rank refused gives way to the next above it that is no other position's own.
		for moved := 0; used[at] || refused[unseen[at]] || moved > 0 && natural[at]; moved++ {
			if moved == len(unseen) {
				return nil, errors.New("the rule places fewer fresh repairs than it owes")
			}
			looked[unseen[at]] = true
			at = (at + 1) % len(unseen)
		}
		used[at] = true
		ranks[i] = unseen[at]
	}
	for _, refusal := range d.Refused {
		if !looked[refusal.Rank] {
			return nil, fmt.Errorf("rank %d was refused where the rule never looked", refusal.Rank)
		}
	}
	return ranks, nil
}

// frozenRepairs reads the frozen document and holds it to the rule.
func frozenRepairs() (freshDocument, error) {
	var d freshDocument
	decoder := json.NewDecoder(bytes.NewReader(freshFrozen))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&d); err != nil {
		return d, err
	}
	if d.Panel != presencePanel || d.Rule != freshRule {
		return d, errors.New("the fresh repairs were frozen under another panel or rule")
	}
	if len(d.Cases) == 0 {
		return d, nil
	}
	ranks, err := d.placed()
	if err != nil || len(d.Cases) != freshCount || d.Budget <= 0 {
		return d, errors.Join(err, errors.New("the fresh repairs are not the 24 the rule places"))
	}
	for i, control := range d.Cases {
		c := control.Case
		if control.Rank != ranks[i] || control.Stage != 1+i%2 || c.Base == "" || c.Neighbor == "" || len(c.Checks) == 0 || len(c.Paths) == 0 ||
			len(control.Undo) != len(c.Checks) || len(control.Streams) == 0 || control.Judge <= 0 || control.Judge >= d.Budget {
			return d, fmt.Errorf("fresh repair %d is not the rule's rank %d with its control", i, ranks[i])
		}
	}
	return d, nil
}

// stage is the frozen repairs of one stage, in the rule's order.
func (d freshDocument) stage(stage int) []freshControl {
	var held []freshControl
	for _, control := range d.Cases {
		if control.Stage == stage {
			held = append(held, control)
		}
	}
	return held
}

// freshBinding is what a stage's run is bound to: the selection its cases digest to and the controls its known
// repairs left.
func freshBinding(frozen []freshControl) (selection, controls artifact.ID, err error) {
	cases := make([]presenceCase, len(frozen))
	held := presenceReading{Attempts: make([]presenceAttempt, len(frozen))}
	for i, control := range frozen {
		cases[i] = control.Case
		held.Attempts[i].Base, held.Attempts[i].PositiveStreams = control.Case.Base, control.Streams
	}
	selection, err = artifact.JSONID(artifact.KindEvidence, cases)
	if err != nil {
		return selection, controls, err
	}
	controls, err = held.controlID()
	return selection, controls, err
}

// freshStageOf names the stage a protocol's selection is, and the panel ranks of its cases: stage 0 where the
// selection is no frozen stage's.
func freshStageOf(protocol presenceProtocol) (int, []int, error) {
	d, err := frozenRepairs()
	if err != nil {
		return 0, nil, err
	}
	read := map[int]bool{}
	for _, held := range d.Cases {
		stage := held.Stage
		if read[stage] {
			continue
		}
		read[stage] = true
		frozen := d.stage(stage)
		selection, _, err := freshBinding(frozen)
		if err != nil {
			return 0, nil, err
		}
		if selection.String() != protocol.Selection {
			continue
		}
		ranks := make([]int, len(frozen))
		for i, control := range frozen {
			ranks[i] = control.Rank
		}
		return stage, ranks, nil
	}
	return 0, nil, nil
}

// repairWave reads the panel and the ledger entry of each of its tasks.
func repairWave(ctx context.Context, store artifact.Reader) ([]repairTask, []repairLedger, error) {
	id, err := artifact.ParseID(presencePanel)
	if err != nil {
		return nil, nil, err
	}
	panel, err := artifact.RequireJSON[repairArchive](ctx, store, repairEvidence, id)
	if err != nil {
		return nil, nil, err
	}
	digest, err := artifact.JSONID(artifact.KindEvidence, panel)
	if err != nil || digest != id || !slices.Equal(panel.Summary.Waves, []int{92, 92, 92}) || len(panel.Tasks) != 276 {
		return nil, nil, errors.Join(err, errors.New("changed repair baseline"))
	}
	var admitted []repairLedger
	for _, entry := range panel.Ledger {
		if entry.Excluded == "" {
			admitted = append(admitted, entry)
		}
	}
	if len(admitted) != len(panel.Tasks) {
		return nil, nil, errors.New("unpaired repair ledger")
	}
	return panel.Tasks, admitted, nil
}

// freshCase is the repair at one rank as the worker is given it, its neighbor not yet named: the base, the checks
// and the production files the known repair changed, which are all a patch may change.
func freshCase(ctx context.Context, root string, task repairTask, key repairLedger, wave int) (presenceCase, error) {
	if task.Wave != wave || task.Rows != key.Rows {
		return presenceCase{}, errors.New("changed repair")
	}
	if len(key.Checks) == 0 {
		return presenceCase{}, errors.New("the repair names no assertion check")
	}
	return repairFiles(ctx, root, presenceCase{Base: task.Base, Checks: key.Checks, solution: key.Commit})
}

func repairFiles(ctx context.Context, root string, c presenceCase) (presenceCase, error) {
	names, err := gitauthority.Query(ctx, root, "diff", "--name-only", "--no-renames", c.Base, c.solution, "--", "cmd", "internal")
	if err != nil {
		return presenceCase{}, err
	}
	for name := range strings.FieldsSeq(string(names)) {
		switch {
		case strings.HasSuffix(name, "_test.go"):
			c.tests = append(c.tests, name)
		case strings.HasSuffix(name, ".go"), strings.HasSuffix(name, ".js"), strings.HasSuffix(name, ".json"):
			c.Paths = append(c.Paths, name)
		default:
			return presenceCase{}, fmt.Errorf("unclassified repair file %s", name)
		}
	}
	if len(c.Paths) == 0 || len(c.tests) == 0 {
		return presenceCase{}, errors.New("empty repair scope")
	}
	return c, nil
}

// freshCases rebuilds a stage's cases from the panel and holds them to the frozen ones.
func freshCases(ctx context.Context, store artifact.Reader, root string, frozen []freshControl) ([]presenceCase, error) {
	tasks, admitted, err := repairWave(ctx, store)
	if err != nil {
		return nil, err
	}
	cases := make([]presenceCase, len(frozen))
	for i, control := range frozen {
		c, err := freshCase(ctx, root, tasks[control.Rank], admitted[control.Rank], 1)
		if err != nil {
			return nil, err
		}
		c.Neighbor = control.Case.Neighbor
		if c.Base != control.Case.Base || !slices.Equal(c.Checks, control.Case.Checks) || !slices.Equal(c.Paths, control.Case.Paths) {
			return nil, fmt.Errorf("the repair at rank %d is not the one frozen", control.Rank)
		}
		cases[i] = c
	}
	return cases, nil
}

// freshNeighbors lists the tests a repair's neighbor is taken from, in the rule's order: the tests declared beside
// the repair's own, then the rest of the package its first check runs, each by name. A test the checks run is no
// neighbor, and a file a build tag guards is not read.
func freshNeighbors(tree string, c presenceCase) (names []string, pkg string, err error) {
	var targets []*verifycmd.GoTestTarget
	for _, check := range c.Checks {
		parsed, err := verifycmd.ParseVerify(check)
		if err != nil {
			return nil, "", err
		}
		for _, seg := range parsed.Segments {
			if seg.Target == nil || len(seg.Packages) == 0 {
				return nil, "", errors.New("unsupported repair oracle")
			}
			if pkg == "" {
				pkg = seg.Packages[0]
			}
			targets = append(targets, seg.Target)
		}
	}
	if !strings.HasPrefix(pkg, "./") || strings.Contains(pkg, "...") {
		return nil, "", fmt.Errorf("the first check names no one package: %s", pkg)
	}
	entries, err := os.ReadDir(filepath.Join(tree, pkg))
	if err != nil {
		return nil, "", err
	}
	var beside, rest []string
	for _, entry := range entries {
		if !strings.HasSuffix(entry.Name(), "_test.go") {
			continue
		}
		data, err := os.ReadFile(filepath.Join(tree, pkg, entry.Name()))
		if err != nil {
			return nil, "", err
		}
		own := slices.Contains(c.tests, strings.TrimPrefix(pkg, "./")+"/"+entry.Name())
		for line := range strings.Lines(string(data)) {
			if strings.HasPrefix(line, "//go:build ") {
				break
			}
			declared, found := strings.CutPrefix(line, "func Test")
			name, parameters, _ := strings.Cut(declared, "(")
			if !found || !strings.HasPrefix(parameters, "t *testing.T)") {
				continue
			}
			name = "Test" + name
			if slices.ContainsFunc(targets, func(target *verifycmd.GoTestTarget) bool { return target.RunsTest(name) }) {
				continue
			}
			if own {
				beside = append(beside, name)
			} else {
				rest = append(rest, name)
			}
		}
	}
	slices.Sort(beside)
	slices.Sort(rest)
	return append(beside, rest...), pkg, nil
}

// control runs one known repair through the judge the worker meets: the base must fail each check by assertion, and
// the repair must pass every check and a neighbor inside the budget an attempt is given.
func (c presenceCase) control(ctx context.Context, root, scratch, cache, modules string, budget time.Duration) (freshControl, error) {
	// The judge reads a check as go tests that each name what they run. Preparing a base assumes it.
	for _, check := range c.Checks {
		parsed, err := verifycmd.ParseVerify(check)
		if err != nil || parsed.Composite || len(parsed.Segments) == 0 || len(parsed.GoTests()) != len(parsed.Segments) || parsed.BuildsCardTags() ||
			slices.ContainsFunc(parsed.Segments, func(seg verifycmd.VerifySegment) bool { return seg.Target == nil || len(seg.Target.Names) == 0 }) {
			return freshControl{}, errors.Join(err, errors.New("unsupported repair oracle"))
		}
	}
	judge := repairJudge{tree: filepath.Join(scratch, c.Base), cache: cache, modules: modules, task: c}
	defer os.RemoveAll(judge.tree)
	var a presenceAttempt
	files, err := a.prepare(ctx, judge, root, budget)
	if err != nil {
		return freshControl{}, err
	}
	staged := map[string]string{}
	for _, path := range c.Paths {
		data, held, err := gitauthority.Blob(ctx, root, c.solution+":"+path)
		if err != nil {
			return freshControl{}, err
		}
		if !held {
			return freshControl{}, fmt.Errorf("the known repair deletes %s", path)
		}
		staged[path] = string(data)
	}
	names, pkg, err := freshNeighbors(judge.tree, c)
	if err != nil {
		return freshControl{}, err
	}
	lane := ""
	if strings.HasPrefix(c.Checks[0], "OVERGO_WEBUI_LANE=1 ") {
		lane = "OVERGO_WEBUI_LANE=1 "
	}
	var neighbors []string
	for _, name := range names[:min(len(names), freshNeighborTries)] {
		neighbors = append(neighbors, lane+"go test -count=1 "+pkg+" -run ^"+name+"$")
	}
	// A repair that already has attempts keeps the neighbor they ran with.
	if c.Neighbor != "" {
		neighbors = []string{c.Neighbor}
	}
	for _, neighbor := range neighbors {
		judge.task.Neighbor = neighbor
		var streams []string
		started := time.Now()
		result, _, err := judge.grade(ctx, files, staged, &streams)
		took := time.Since(started)
		switch {
		case strings.HasPrefix(result, "protected neighbor failed") && ctx.Err() == nil:
			continue
		case err != nil:
			return freshControl{}, err
		case result != "verified":
			return freshControl{}, fmt.Errorf("the known repair %s", result)
		case took >= budget:
			return freshControl{}, fmt.Errorf("the known repair takes the judge %v of an attempt's %v", took.Round(time.Second), budget)
		}
		return freshControl{Case: judge.task, Undo: a.Undo, Streams: streams, Judge: took}, nil
	}
	return freshControl{}, errors.New("no neighbor passes on the known repair")
}

// repairBench makes the scratch a host-only pass over repairs works in: a directory of its own under the checkout's
// tmp, an empty build cache inside it, and the module cache the sandbox reads. The caller removes the scratch.
func repairBench(ctx context.Context, root, prefix string) (scratch, cache, modules string, err error) {
	scratch = filepath.Join(root, "tmp", "rsi-repair")
	if err = os.MkdirAll(scratch, 0700); err != nil {
		return "", "", "", err
	}
	if scratch, err = os.MkdirTemp(scratch, prefix); err != nil {
		return "", "", "", err
	}
	cache = filepath.Join(scratch, "cache")
	if err = os.Mkdir(cache, 0700); err != nil {
		return scratch, "", "", err
	}
	listed, err := processcontrol.Output(ctx, processcontrol.Command{Path: "go", Args: []string{"env", "GOMODCACHE"}})
	return scratch, cache, strings.TrimSpace(string(listed)), err
}

// freezeFreshRepairs replays the rule over the unseen ranks and prints the frozen document. It refuses once the
// repairs are frozen: the selection is made once, before the worker runs.
func freezeFreshRepairs(ctx context.Context, budget time.Duration) (err error) {
	d, err := frozenRepairs()
	if err != nil {
		return err
	}
	if len(d.Cases) > 0 {
		return errors.New("the fresh repairs are frozen")
	}
	d.Budget = budget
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
	scratch, cache, modules, err := repairBench(ctx, root, "fresh-")
	defer os.RemoveAll(scratch)
	if err != nil {
		return err
	}
	for len(d.Cases) < freshCount {
		// The rule's next rank is the one it places once every rank refused so far is known.
		ranks, err := d.placed()
		if err != nil {
			return err
		}
		rank := ranks[len(d.Cases)]
		fmt.Fprintf(os.Stderr, "known repair %d/%d\n", len(d.Cases)+1, freshCount)
		c, err := freshCase(ctx, root, tasks[rank], admitted[rank], 1)
		var control freshControl
		if err == nil {
			control, err = c.control(ctx, root, scratch, cache, modules, budget)
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if err != nil {
			why, _, _ := strings.Cut(err.Error(), "\n")
			if errors.Is(err, fs.ErrNotExist) {
				// The judge writes a patch's files into directories the base holds, and makes none.
				why = "the known repair adds a file where the base has no directory"
			}
			d.Refused = append(d.Refused, freshRefusal{rank, why[:min(len(why), 240)]})
			fmt.Fprintf(os.Stderr, "rank %d refused\n", rank)
			continue
		}
		control.Rank, control.Stage = rank, 1+len(d.Cases)%2
		d.Cases = append(d.Cases, control)
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	return encoder.Encode(d)
}
