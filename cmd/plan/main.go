// plan edits and dispatches the validated campaign in docs/plan.json.
// Dispatch claims work; the gate verifies, publishes and advances it.
// Status and context inspect state without acquiring work.
package main

import (
	"cmp"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/authoritylock"
	"overgo/internal/clioptions"
	"overgo/internal/commanddoc"
	"overgo/internal/dataroot"
	"overgo/internal/extent"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/planverify"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/scorecard/publication"
	"overgo/internal/strictjson"
)

// CLI repository operations resolve from the current worktree directory.
const commandWorktree = "."

// standardInput is the -from that reads the document from standard input, and standardInputName how a filing names it.
const (
	standardInput     = "-"
	standardInputName = "standard input"
)

// filedRows reads the plan-shaped document -from names, from input when it names standardInput, so rows are filed
// from a draft that was never written to a file, and says where it read them.
func filedRows(from string, input io.Reader) (plan.Plan, string, error) {
	if from != standardInput {
		document, err := plan.Load(from)
		return document, from, err
	}
	var document plan.Plan
	if err := strictjson.Decode(input, &document); err != nil {
		return plan.Plan{}, standardInputName, fmt.Errorf("parse %s: %w", standardInputName, err)
	}
	return document, standardInputName, nil
}

func main() {
	flag.CommandLine.Init(os.Args[0], flag.ContinueOnError)
	next := flag.Bool("next", false, "print the top open action")
	prompt := flag.Bool("prompt", false, "print the current step's task: -prompt [-json] [item/step]")
	verify := flag.Bool("verify", false, "run the top open step's verify command, or a named open step's: -verify [item/step]; exit code is pass/fail")
	status := flag.Bool("status", false, "one line per item")
	decisions := flag.Bool("decisions", false, "the decisions still open, outside the system's authority, with how long each has waited")
	answer := flag.Bool("answer", false, "record the answer to a decision: -answer <decision-id> -title <one of its options>, or -answer -reason <the answer> <decision-id> for one that is none of them")
	reserved := flag.String("reserved", "", "mark a decision whose answer is one of the listed owner-only acts (store-migration, delete-data, publish-model, push, download, budget, scope-change), so its rows wait for that answer while the others run: -reserved <act> <decision-id>")
	doctrine := flag.Bool("doctrine", false, "mark a decision as changing a standing rule, so its rows wait for the answer: -doctrine <decision-id>")
	add := flag.Bool("add", false, "inject a new top-priority task owned by -role: -add <item-id> -title <t> [-before <id>] [-vcmd <cmd>] [-files <a,b>]; or file a document's rows: -add -from <document> [-before <id>]")
	from := flag.String("from", "", "with -add: a plan-shaped JSON document, or - to read it from standard input so a draft needs no file; every row and decision of it is filed, a row it assigns to no role assigned to -role, an id the plan holds is refused, and no row the plan holds changes. With -next -json: name a clean ref or clone[:branch] for preflight and landing")
	reason := flag.String("reason", "", "with -addstep, -note or -retire: the edit's words, the step's reasoning or why the work will not be done; with -answer: an answer in words, none of the decision's options")
	rationaleFile := flag.String("rationale-file", "", "in place of -reason: a file that holds the edit's words")
	addstep := flag.Bool("addstep", false, "add an open step to a row, last unless -before names a step: -addstep -title <t> -vcmd <cmd> -rationale-file <file> [-before <step-id>] [-depends <item/step,...>] <item-id> <step-id>")
	note := flag.Bool("note", false, "add a working note to a step's reasoning, before its closing Serves lines, which -prompt shows with the step: -note -rationale-file <file> <item-id> <step-id>")
	setdepends := flag.Bool("setdepends", false, "replace an open step's prerequisites with -depends: -setdepends -depends <item/step,...|none> <item/step>")
	depends := flag.String("depends", "", "with -addstep or -setdepends: comma-separated open item/step prerequisites, or none to clear")
	adoptBaseline := flag.Bool("adopt-baseline", false, "name a published cycle scorecard as the closing baseline: -adopt-baseline <scorecard-file-name>")
	show := flag.Bool("show", false, "print one row whole, with each step's check, what it awaits and the reasoning -prompt leaves out: -show <item-id>")
	setfiles := flag.Bool("setfiles", false, "replace an open step's files, running no check, so the change that does the step is judged by them; the next landing's message says the change: -setfiles -files <a,b> <item-id> <step-id>")
	into := flag.String("into", "", "with -retire: the open step (item/step) that carries the retired work, which takes its place in the depends_on of every step that awaited it and the blocks of every decision that blocked it, or none where no step carries it; a retirement another step awaits, or a decision blocks, is refused without it")
	retire := flag.Bool("retire", false, "remove a row, or one step, that will not be worked: -retire -reason <why> <item-id>[/<step-id>]. A landing completes an open step by its check and records it in a Landed-Row trailer; a retirement runs no check, and the plan records it with its reason until the next landing's message says it")
	move := flag.Bool("move", false, "re-rank an open item: -move <item-id> [-before <id>] (default: top of the plan)")
	retitle := flag.Bool("retitle", false, "re-scope an open item and its single step: -retitle <item-id> -title <t>")
	campaign := flag.Bool("campaign", false, "set the plan's campaign line, the goal its rows serve: -campaign -title <line>")
	campaignGaps := flag.String("campaign-gaps", "", "set the kinds of scorecard gap the campaign takes as rows, comma-separated, a kind the scorecard does not file refused with the kinds it does; a publication leaves a gap of another kind to the campaign that takes it, and a plan that declares none takes every kind: -campaign-gaps <kinds>")
	setverify := flag.Bool("setverify", false, "set an existing step's verify: -setverify <item> <step> -vcmd <cmd> (then runs it; exit code is the verdict)")
	jsonFlag := flag.Bool("json", false, "with -next or -prompt: print typed JSON")
	stop := flag.Bool("stop", false, "record a scoped stop until explicit resume: -stop <requested|licence|hardware>: <detail>, a licence or hardware stop naming what it waits on and -clears-when; a choice between options is no stop")
	clearsWhen := flag.String("clears-when", "", "with -stop licence: or hardware:, the command that exits zero once the need is met; dispatch runs it while the stop stands and resumes the work when it passes")
	resumeStop := flag.String("resume-stop", "", "explicitly resume the exact stop ID, preserving its lane and scope")
	executionMode := flag.String("mode", "", "execution mode: interactive or unattended; default inherited from the driver")
	title := flag.String("title", "", "with -add or -addstep: the task title")
	class := flag.String("class", "", "with -add: the row class (merge; empty is an ordinary row)")
	before := flag.String("before", "", "with -add: insert before this item id (default: top of the plan); with -addstep: before this step id (default: last)")
	verifyCmd := flag.String("vcmd", "", "with -add or -addstep: the step's verify command (a shell command that exits 0 iff accepted)")
	runCmd := flag.String("run", "", "with -addstep: a run step's command, which the driver runs with no worker; -record names the file it writes, which -vcmd reads")
	record := flag.String("record", "", "with -addstep -run: the file the run step's command writes")
	files := flag.String("files", "", "with -add, -addstep or -setfiles: the files and directories, comma-separated, a code step's change may write; its landing commits only them and names a changed path it left out")
	role := flag.String("role", "", "lane role for dispatch (default OVERGO_AUTOMATION_ROLE, then unassigned)")
	worker := flag.String("worker", "", "stable session identity a stop is scoped by (default OVERGO_AUTOMATION_WORKER)")
	handled, err := commanddoc.Plan.Command.ParseCommandLine(flag.CommandLine, os.Stdout)
	if err == nil && !handled {
		err = run(cli{runCmd: *runCmd, record: *record, files: *files, clearsWhen: *clearsWhen, resumeStop: *resumeStop, mode: *executionMode, json: *jsonFlag, move: *move, retitle: *retitle, campaign: *campaign, campaignGaps: *campaignGaps, next: *next, prompt: *prompt, verify: *verify, status: *status, decisions: *decisions, answer: *answer, doctrine: *doctrine, reserved: *reserved, add: *add, setverify: *setverify, stop: *stop, title: *title, class: *class, before: *before, verifyCmd: *verifyCmd, role: *role, worker: *worker,
			setdepends: *setdepends, depends: *depends, adoptBaseline: *adoptBaseline,
			from: *from, setfiles: *setfiles, reason: *reason, addstep: *addstep, note: *note, rationaleFile: *rationaleFile, show: *show, retire: *retire, into: *into}, flag.Args())
	}
	clioptions.MainNamed("plan", func() error { return err })
}

type cli struct {
	resumeStop, mode                             string
	worker                                       string
	next, prompt, verify, status, add, setverify bool
	decisions, answer, doctrine                  bool
	reserved                                     string
	stop, move, retitle, campaign, json          bool
	title, class, before, verifyCmd, role        string
	addstep, note, show, retire                  bool
	setdepends, adoptBaseline                    bool
	depends                                      string
	// into is the open step a retirement's dependents await instead (retire-moves-dependents).
	into                                    string
	setfiles                                bool
	from, reason, rationaleFile, clearsWhen string
	runCmd, record, files                   string
	// campaignGaps are the kinds of scorecard gap -campaign-gaps declares the campaign takes.
	campaignGaps string
}

func run(c cli, args []string) error {
	if c.adoptBaseline && (len(args) != 1 || c != (cli{adoptBaseline: true, role: c.role})) {
		return errors.New("usage: plan -adopt-baseline <scorecard-file-name>")
	}
	if c.setdepends && (c != (cli{setdepends: true, depends: c.depends, role: c.role}) || len(listed(c.depends)) == 0) {
		return errors.New("usage: plan -setdepends -depends <item/step,...|none> <item/step>")
	}
	if c.depends != "" && !c.addstep && !c.setdepends {
		return errors.New("plan: -depends requires -addstep or -setdepends")
	}
	if c.stop || c.resumeStop != "" {
		allowed := cli{stop: c.stop, clearsWhen: c.clearsWhen, resumeStop: c.resumeStop, role: c.role, worker: c.worker, json: c.json}
		if c != allowed || c.stop && c.resumeStop != "" {
			return errors.New("plan: stop control cannot be combined with another operation")
		}
		return recordStopControlCommand(commandWorktree, c, args, os.Stdout)
	}

	if c.next || c.prompt || c.verify {
		return printDispatch(c, args, os.Stdout)
	}
	if c.mode != "" {
		return errors.New("-mode requires -next, -prompt or -verify")
	}
	document, err := loadCommandPlan()
	if err != nil {
		return err
	}
	role, err := plan.AutomationRole(c.role)
	if err != nil {
		return err
	}
	switch {
	case c.add && c.from != "":
		if len(args) != 0 {
			return errors.New("usage: plan -add -from <document> [-before <id>]")
		}
		filed, source, err := filedRows(c.from, os.Stdin)
		if err == nil {
			err = checksRefused(filed.Items)
		}
		if err != nil {
			return err
		}
		// Only the document's rows and decisions are taken, and no row the plan
		// holds is edited: what awaits a filed row is the document's to say. A
		// plan holding no row has finished its campaign, so the document's
		// campaign, when it names one, names the plan's goal from here.
		return mutatePlan(commandWorktree, role, "filed the rows and decisions of "+source, func(document plan.Plan) (plan.Plan, error) {
			if filed.Campaign != "" && len(document.Items) == 0 {
				// The gaps a campaign takes are its own: the campaign before it took others.
				document.Campaign, document.CampaignGaps = filed.Campaign, filed.CampaignGaps
				if filed.Baseline != nil {
					document.Baseline = filed.Baseline
				} else {
					size, err := plan.MeasureCampaignSize(commandWorktree)
					if err != nil {
						return document, err
					}
					document.Baseline = &size
				}
			}
			document.Decisions = append(document.Decisions, filed.Decisions...)
			return insertRows(document, c.before, filed.Items...)
		})
	case c.adoptBaseline:
		return adoptBaseline(role, args[0])
	case c.setdepends:
		return editPlan(role, c, args, "prerequisites set to "+c.depends)
	case c.setfiles:
		return editPlan(role, c, args, "")
	case c.addstep:
		if err := verifyRefusal(c.verifyCmd); err != nil {
			return err
		}
		return editPlan(role, c, args, "step added")
	case c.note:
		return editPlan(role, c, args, "reasoning added to")
	case c.retire:
		return editPlan(role, c, args, "retired; the next landing's message says why")
	case c.show:
		return printRow(os.Stdout, document, strings.Join(args, "/"))
	case c.add:
		if len(args) != 1 || strings.TrimSpace(c.title) == "" {
			return errors.New("usage: plan -add <item-id> -title <title> [-before <id>] [-vcmd <verify>] [-files <a,b>]")
		}
		if err := verifyRefusal(c.verifyCmd); err != nil {
			return err
		}
		return addItem(commandWorktree, args[0], c, role)
	case c.move:
		if len(args) != 1 {
			return errors.New("usage: plan -move <item-id> [-before <id>]")
		}
		return moveItem(commandWorktree, args[0], c.before, role)
	case c.retitle:
		if len(args) != 1 || strings.TrimSpace(c.title) == "" {
			return errors.New("usage: plan -retitle <item-id> -title <title>")
		}
		return retitleItem(commandWorktree, args[0], c.title, role)
	case c.campaign:
		if len(args) != 0 {
			return errors.New("usage: plan -campaign -title <line>")
		}
		return mutatePlan(commandWorktree, role, "campaign line set", func(document plan.Plan) (plan.Plan, error) {
			return updateCampaignLine(commandWorktree, document, c.title)
		})
	case c.campaignGaps != "":
		if len(args) != 0 {
			return errors.New("usage: plan -campaign-gaps <kinds>")
		}
		return mutatePlan(commandWorktree, role, "campaign gaps set", func(document plan.Plan) (plan.Plan, error) {
			document.CampaignGaps = nil
			for _, kind := range listed(c.campaignGaps) {
				document.CampaignGaps = append(document.CampaignGaps, metric.GapKind(kind))
			}
			return document, nil
		})
	case c.setverify:
		if len(args) != extent.PairedExtent || strings.TrimSpace(c.verifyCmd) == "" {
			return errors.New("usage: plan -setverify <item-id> <step-id> -vcmd <cmd>")
		}
		if err := verifyRefusal(c.verifyCmd); err != nil {
			return err
		}
		return setStepVerify(commandWorktree, args[0], args[1], c.verifyCmd)
	case c.status:
		printStatus(document)
		return nil
	case c.decisions:
		printDecisions(os.Stdout, document, time.Now())
		return nil
	case c.doctrine || c.reserved != "":
		if len(args) != 1 || c.doctrine && c.reserved != "" {
			return errors.New("usage: plan -doctrine <decision-id>, or plan -reserved <act> <decision-id>")
		}
		mark := plan.MarkDoctrine
		if c.reserved != "" {
			act := plan.OwnersAct(strings.TrimSpace(c.reserved))
			mark = func(document plan.Plan, id string) (plan.Plan, error) {
				return plan.MarkOwnersAct(document, id, act)
			}
		}
		return withPlanMutation(commandWorktree, func(document plan.Plan) error {
			marked, err := mark(document, args[0])
			if err != nil {
				return err
			}
			return savePlanMutation(commandWorktree, marked)
		})
	case c.answer:
		option, words := strings.TrimSpace(c.title), strings.TrimSpace(c.reason)
		if len(args) != 1 || (option == "") == (words == "") {
			return errors.New("usage: plan -answer <decision-id> -title <one of its options>, or plan -answer -reason <an answer that is none of its options> <decision-id>")
		}
		return withPlanMutation(commandWorktree, func(document plan.Plan) error {
			answered, err := plan.Answer(document, args[0], option)
			if words != "" {
				answered, err = plan.AnswerInOwnWords(document, args[0], words)
			}
			if err != nil {
				return err
			}
			if err := savePlanMutation(commandWorktree, answered); err != nil {
				return err
			}
			fmt.Printf("answered %s: %s\n", args[0], cmp.Or(option, words))
			return nil
		})
	default:
		return errors.New("one of -next, -prompt, -verify, -status, -show, -decisions, -answer, -doctrine, -reserved, -add, -addstep, -setdepends, -adopt-baseline, -move, -retitle, -campaign, -campaign-gaps, -setverify, -note, -retire, -stop is required")
	}
}

func withPlanMutation(root string, mutate func(plan.Plan) error) (err error) {
	if mutate == nil {
		return errors.New("plan: mutation callback is required")
	}
	lock, err := authoritylock.Acquire(root)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	document, err := plan.Load(filepath.Join(root, filepath.FromSlash(plan.Path)))
	if err != nil {
		return err
	}
	return mutate(document)
}

// adoptBaseline pins the named cycle's publication as read from the store.
// The campaign's verification and the landing are separate operations.
func adoptBaseline(role, name string) error {
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	commit, digest, err := publication.CycleIdentity(roots.Store, name)
	if err != nil {
		return err
	}
	return mutatePlan(commandWorktree, role, "closing baseline set to "+name, func(document plan.Plan) (plan.Plan, error) {
		document.ClosingBaseline = &plan.ClosingBaseline{Name: name, Commit: commit, Digest: digest}
		return document, nil
	})
}

// addItem injects a new task as a top-priority item (one step "do"), inserted
// before `before` (or at the top of the plan when empty). This is the mechanical
// "inject a task" operation -- a merge, a fix, or any requested work becomes
// a first-class dispatched/verified/advanced task without hand-editing plan.json.
func addItem(root, id string, c cli, role string) error {
	return mutatePlan(root, role, "added item "+id+" (step do)", func(document plan.Plan) (plan.Plan, error) {
		updated, err := insertItem(document, id, c.title, c.class, c.before, c.verifyCmd)
		if err != nil {
			return updated, err
		}
		row := &updated.Items[slices.IndexFunc(updated.Items, itemNamed(id))]
		if files := listed(c.files); len(files) > 0 {
			row.Steps[0].Files = files
		}
		return updated, nil
	})
}

// listed are the values a list flag names, comma- or space-separated: the files of -files, the kinds of -campaign-gaps.
func listed(flag string) []string {
	return strings.Fields(strings.ReplaceAll(flag, ",", " "))
}

// moveItem changes item order through the shared mutation home.
func moveItem(root, id, before, role string) error {
	return mutatePlan(root, role, "moved item "+id, func(document plan.Plan) (plan.Plan, error) {
		return relocateItem(document, id, before)
	})
}

// retitleItem updates the item and its injected single-step title together.
func retitleItem(root, id, title, role string) error {
	return mutatePlan(root, role, "retitled item "+id, func(document plan.Plan) (plan.Plan, error) {
		return rescopeItem(document, id, title)
	})
}

// mutatePlan applies one pure plan mutation, saves it and prints what changed and the next action.
func mutatePlan(root, role, what string, mutation func(plan.Plan) (plan.Plan, error)) error {
	return withPlanMutation(root, func(document plan.Plan) error {
		updated, err := mutation(document)
		if err != nil {
			return err
		}
		if err := savePlanMutation(root, updated); err != nil {
			return err
		}
		action, _ := nextAction(updated, role)
		fmt.Printf("%s; next: %s\n", what, action)
		return nil
	})
}

// updateCampaignLine updates the plan's campaign line without overwriting an
// already-recorded campaign baseline so rewording mid-campaign keeps the start
// baseline intact (SQA-595).
func updateCampaignLine(root string, document plan.Plan, line string) (plan.Plan, error) {
	updated, err := setCampaign(document, line)
	if err != nil {
		return updated, err
	}
	if updated.Baseline == nil {
		size, err := plan.MeasureCampaignSize(root)
		if err != nil {
			return updated, err
		}
		updated.Baseline = &size
	}
	return updated, nil
}

// setCampaign sets the plan's campaign line, the goal its rows serve, whatever rows it holds; an empty line is refused.
func setCampaign(document plan.Plan, line string) (plan.Plan, error) {
	if line = strings.TrimSpace(line); line == "" {
		return plan.Plan{}, errors.New("campaign: the line is empty")
	}
	document.Campaign = line
	return document, nil
}

// rescopeItem is the pure core of retitleItem. No I/O.
func rescopeItem(document plan.Plan, id, title string) (plan.Plan, error) {
	title = strings.TrimSpace(title)
	index := slices.IndexFunc(document.Items, itemNamed(id))
	switch {
	case title == "":
		return plan.Plan{}, errors.New("retitle: the title is empty")
	case index < 0:
		return plan.Plan{}, fmt.Errorf("item %q: no such item", id)
	}
	document.Items[index].Title = title
	if steps := document.Items[index].Steps; len(steps) == 1 && steps[0].ID == "do" {
		steps[0].Title = title
	}
	return document, nil
}

// itemNamed matches a plan item by id.
func itemNamed(id string) func(plan.Item) bool {
	return func(item plan.Item) bool { return item.ID == id }
}

// positionBefore is where an item lands among items: before `before`, or at
// the top when empty.
func positionBefore(items []plan.Item, before string) (top int, err error) {
	if before == "" {
		return top, nil
	}
	if pos := slices.IndexFunc(items, itemNamed(before)); pos >= top {
		return pos, nil
	}
	return top, fmt.Errorf("-before %q: no such item", before)
}

// relocateItem is the pure core of moveItem: returns a plan with the item
// removed from its position and reinserted before `before` (or at the top
// when empty). Moving an item before itself is the identity. No I/O.
func relocateItem(document plan.Plan, id, before string) (plan.Plan, error) {
	from := slices.IndexFunc(document.Items, itemNamed(id))
	switch {
	case id == before:
		return document, nil
	case from < 0:
		return plan.Plan{}, fmt.Errorf("item %q: no such item", id)
	}
	rest := slices.DeleteFunc(slices.Clone(document.Items), itemNamed(id))
	pos, err := positionBefore(rest, before)
	if err != nil {
		return plan.Plan{}, err
	}
	document.Items = slices.Insert(rest, pos, document.Items[from])
	return document, nil
}

// insertItem is the pure core of addItem: returns a plan with a new open item
// (one step "do") inserted before `before` (or at the top when empty), and,
// when awaited, the campaign closeout waiting for it, as the structure policy
// requires. A merge's own row is not awaited: the merge completes it, so the
// merged plan equals the first-parent plan. No I/O.
func insertItem(document plan.Plan, id, title, class, before, verifyCmd string) (plan.Plan, error) {
	document, err := insertRows(document, before, plan.Item{
		ID: id, Title: title, Class: class,
		Steps: []plan.Step{{ID: "do", Title: title, Verify: verifyCmd}},
	})
	if closeout := slices.IndexFunc(document.Items, itemNamed("campaign-closeout")); class != plan.ClassMerge && closeout >= 0 {
		steps := slices.Clone(document.Items[closeout].Steps)
		for index := range steps {
			steps[index].DependsOn = append(slices.Clone(steps[index].DependsOn), id+"/do")
		}
		document.Items[closeout].Steps = steps
	}
	return document, err
}

// insertRows is the one way this command puts rows into a plan: together and
// in their order, before `before` or at the top when empty, never under an
// id the plan holds. It edits no row the plan had. No I/O.
func insertRows(document plan.Plan, before string, rows ...plan.Item) (plan.Plan, error) {
	pos, err := positionBefore(document.Items, before)
	for _, row := range rows {
		if slices.ContainsFunc(document.Items, itemNamed(row.ID)) {
			return plan.Plan{}, fmt.Errorf("item %q already exists", row.ID)
		}
	}
	if err != nil {
		return plan.Plan{}, err
	}
	document.Items = slices.Insert(slices.Clone(document.Items), pos, rows...)
	return document, nil
}

// stepAt finds the row an edit names and the place of the step it names
// there; for an edit that names no step, the place after the row's last.
func stepAt(document plan.Plan, itemID, stepID string, named bool) (item, step int, err error) {
	if item = slices.IndexFunc(document.Items, itemNamed(itemID)); item < 0 {
		return item, step, fmt.Errorf("item %q not found", itemID)
	}
	steps := document.Items[item].Steps
	if step = slices.IndexFunc(steps, func(candidate plan.Step) bool { return candidate.ID == stepID }); !named {
		step = len(steps)
	} else if step < 0 {
		err = fmt.Errorf("step %q not found in %q", stepID, itemID)
	}
	return item, step, err
}

// assignVerify is the pure core of setStepVerify: returns a plan with the named
// step's Verify replaced, or an error if the item/step is absent.
func assignVerify(document plan.Plan, itemID, stepID, cmd string) (plan.Plan, error) {
	item, step, err := stepAt(document, itemID, stepID, true)
	if err != nil {
		return plan.Plan{}, err
	}
	document.Items[item].Steps[step].Verify = strings.TrimSpace(cmd)
	return document, nil
}

// rationaleClosing opens the paragraph a rationale closes with, its Serves,
// Evidence and Batch lines: a note goes before it, so they stay last.
const rationaleClosing = paragraphBreak + "Serves:"

// paragraphBreak parts a step's reasoning into paragraphs, and notePrefix opens each working note plan -note adds, by
// which the task's prompt shows the notes and none of the reasoning beside them.
const (
	paragraphBreak = "\n\n"
	notePrefix     = plan.NotePrefix
)

// editUsage is what the edits of a row or a step take.
const editUsage = `usage, with every flag before the names, where Go's flag parsing stops:
  plan -setfiles -files <a,b> <item-id> <step-id>
  plan -setdepends -depends <item/step,...|none> <item/step>
  plan -addstep -title <title> -vcmd <cmd> -rationale-file <file> [-before <step-id>] [-depends <item/step,...>] <item-id> <step-id>
  plan -note -rationale-file <file> <item-id> <step-id>
  plan -retire -reason <why> [-into <item-id>/<step-id>] <item-id>[/<step-id>]
-reason gives an edit's words, its reason or reasoning, and -rationale-file a file that holds them`

// editPlan makes one of the edits of a row or a step that one-use programs
// used to make, through the plan's lock and its one writer, running no check.
// The names after the flags are the row and, for a step, the step, as two
// words or joined by a slash.
//
// A retirement is not a completion. A landing completes one open step whose
// check passed, and its commit says so in a Landed-Row trailer (plan.Advance).
// A retirement removes a step whatever its state, or a row with every step it
// has; it runs no check, and the plan records it with why until the next
// landing, whose message says it and whose commit carries a Retired-Row
// trailer. A step that awaited the work waits no longer in either case.
func editPlan(role string, c cli, args []string, did string) error {
	reference, words := strings.Join(args, "/"), strings.TrimSpace(c.reason)
	if c.rationaleFile != "" {
		text, err := os.ReadFile(c.rationaleFile)
		if err != nil {
			return err
		}
		words = strings.TrimSpace(string(text))
	}
	itemID, stepID, named := strings.Cut(reference, "/")
	files := listed(c.files)
	if words == "" && !c.setfiles && !c.setdepends || (c.note || c.setfiles || c.setdepends) && !named || c.addstep && strings.TrimSpace(c.title) == "" || c.setfiles && len(files) == 0 {
		return errors.New(editUsage)
	}
	if c.retire {
		did += ": " + words
	}
	if c.setfiles {
		newList := strings.Join(files, ", ")
		return withPlanMutation(commandWorktree, func(document plan.Plan) error {
			item, step, err := stepAt(document, itemID, stepID, named)
			if err != nil {
				return err
			}
			prior := "none"
			if old := document.Items[item].Steps[step].Files; len(old) > 0 {
				prior = strings.Join(old, ", ")
			}
			// The step's reasoning stays as it was: the next landing's message says the files changed and from what
			// (landing's planChanges), where a note here had grown the reasoning past its bound.
			document.Items[item].Steps[step].Files = files
			if err := savePlanMutation(commandWorktree, document); err != nil {
				return err
			}
			action, _ := nextAction(document, role)
			fmt.Printf("%s: files set from %s to %s; next: %s\n", reference, prior, newList, action)
			return nil
		})
	}
	return mutatePlan(commandWorktree, role, reference+": "+did, func(document plan.Plan) (plan.Plan, error) {
		// A new step is placed by -before; every other edit by the step it names.
		place, placed := stepID, named
		if c.addstep {
			place, placed = c.before, c.before != ""
		}
		item, step, err := stepAt(document, itemID, place, placed)
		if err != nil {
			return document, err
		}
		row := &document.Items[item]
		// The stored graph permits already landed targets. A new edge
		// must name existing work so a typo cannot pass as a landing.
		var prerequisites []string
		if c.depends != "none" {
			for _, target := range listed(c.depends) {
				id, stepID, _ := strings.Cut(target, "/")
				if _, open := plan.ExactStep(document, id, stepID); !open {
					return document, fmt.Errorf("plan: prerequisite %q must name an open step", target)
				}
				if slices.Contains(prerequisites, target) {
					return document, fmt.Errorf("plan: duplicate prerequisite %q", target)
				}
				prerequisites = append(prerequisites, target)
			}
		}
		if c.retire {
			gone := []string{reference}
			if !named || len(row.Steps) == 1 {
				gone = gone[:0]
				for _, retired := range row.Steps {
					gone = append(gone, itemID+"/"+retired.ID)
				}
			}
			if err := moveDependents(&document, gone, c.into); err != nil {
				return document, err
			}
			row = &document.Items[item]
		}
		switch {
		case c.setdepends:
			row.Steps[step].DependsOn = prerequisites
		case c.addstep:
			row.Steps = slices.Insert(row.Steps, step, plan.Step{ID: stepID, Title: c.title, Verify: c.verifyCmd, Run: c.runCmd, Record: c.record,
				Files: files, Rationale: words, DependsOn: prerequisites})
		case c.note:
			addNote(&row.Steps[step].Rationale, words)
		case c.retire && named && len(row.Steps) > 1:
			row.Steps = slices.Delete(row.Steps, step, step+1)
		case c.retire:
			// The row goes whole, or with the last step it had.
			document.Items = slices.Delete(document.Items, item, item+1)
		}
		if c.retire {
			document.Retired = append(document.Retired, plan.Retirement{Row: reference, Reason: words})
		}
		return document, nil
	})
}

// intoNone is the -into of a retirement whose work no step carries: the steps that awaited it await it no longer, a
// choice the command is told rather than one it makes.
const intoNone = "none"

// moveDependents makes every step that awaited a step of gone await into instead (none, where into is intoNone), each
// prerequisite once and no step itself, and every decision that blocked one block into instead, and refuses where a
// step awaited one, or a decision blocked one, and into names no open step outside gone: a retired step's dependents
// had been left awaiting a step dispatch counts as done, so cmd/plan -next dispatched them before the step that carried
// the work (SQA-653), and a landing refuses a reference to a step that left the plan without landing (SQA-816).
func moveDependents(document *plan.Plan, gone []string, into string) error {
	var awaiting []string
	for _, item := range document.Items {
		for _, step := range item.Steps {
			if self := item.ID + "/" + step.ID; !slices.Contains(gone, self) && slices.ContainsFunc(step.DependsOn, func(prerequisite string) bool { return slices.Contains(gone, prerequisite) }) {
				awaiting = append(awaiting, self)
			}
		}
	}
	for _, decision := range document.Decisions {
		if slices.ContainsFunc(decision.Blocks, func(row string) bool { return slices.Contains(gone, row) }) {
			awaiting = append(awaiting, "decision "+decision.ID)
		}
	}
	if len(awaiting) == 0 {
		return nil
	}
	successorItem, successorStep, _ := strings.Cut(into, "/")
	if _, open := plan.ExactStep(*document, successorItem, successorStep); into != intoNone && (!open || slices.Contains(gone, into)) {
		return fmt.Errorf("retire: %s awaited by %s; name the open step that carries its work with -into <item>/<step>, or -into %s where none does",
			strings.Join(gone, ", "), strings.Join(awaiting, ", "), intoNone)
	}
	for index := range document.Items {
		for stepIndex := range document.Items[index].Steps {
			step := &document.Items[index].Steps[stepIndex]
			self := document.Items[index].ID + "/" + step.ID
			var moved []string
			for _, prerequisite := range step.DependsOn {
				if slices.Contains(gone, prerequisite) {
					prerequisite = into
				}
				if prerequisite != intoNone && prerequisite != self && !slices.Contains(moved, prerequisite) {
					moved = append(moved, prerequisite)
				}
			}
			step.DependsOn = moved
		}
	}
	document.Decisions = slices.Clone(document.Decisions)
	for index := range document.Decisions {
		decision := &document.Decisions[index]
		var moved []string
		for _, row := range decision.Blocks {
			if slices.Contains(gone, row) {
				row = into
			}
			if row != intoNone && !slices.Contains(moved, row) {
				moved = append(moved, row)
			}
		}
		decision.Blocks = moved
	}
	return nil
}

// addNote adds a working note to a step's reasoning, before its closing Serves lines.
func addNote(rationale *string, words string) {
	cut := strings.LastIndex(*rationale, rationaleClosing)
	if cut < 0 {
		cut = len(*rationale)
	}
	*rationale = strings.TrimSpace((*rationale)[:cut] + paragraphBreak + notePrefix + strings.TrimPrefix(words, notePrefix) + (*rationale)[cut:])
}

// printRow prints one row whole: each step's state, what it awaits, its check
// and its reasoning.
func printRow(output io.Writer, document plan.Plan, id string) error {
	at, _, err := stepAt(document, id, "", false)
	if err != nil {
		return err
	}
	item := document.Items[at]
	fmt.Fprintf(output, "%s | %s\n", item.ID, item.Title)
	for _, step := range item.Steps {
		fmt.Fprintf(output, "-- %s | %s | awaits %v\nverify: %s\n%s\n", step.ID, step.Title, step.DependsOn, step.Verify, step.Rationale)
	}
	return nil
}

// setStepVerify saves a check and runs it if its step is current.
// A lane can need the plan lock to publish before releasing the card
// the check needs. Keep only the edit under that lock.
func setStepVerify(root, itemID, stepID, cmd string) error {
	var updated plan.Plan
	if err := withPlanMutation(root, func(document plan.Plan) error {
		var err error
		updated, err = assignVerify(document, itemID, stepID, cmd)
		if err != nil {
			return err
		}
		return savePlanMutation(root, updated)
	}); err != nil {
		return err
	}
	fmt.Printf("set verify for %s/%s: %s\n", itemID, stepID, strings.TrimSpace(cmd))
	held, found, err := trunkCheck(root, itemID, stepID)
	if err != nil {
		fmt.Printf("the trunk's check of %s/%s is unread, so whether a landing runs this one is unsaid: %v\n", itemID, stepID, err)
	}
	if found && held != strings.TrimSpace(cmd) {
		fmt.Printf("a landing of %s/%s runs the trunk's check, %s, until a change of the plan alone lands this one: "+
			"file a step whose check reads this one in the plan, with -files %s, and land it first\n", itemID, stepID, held, plan.Path)
	}
	if it, st, current := plan.Current(updated); current && it.ID == itemID && st.ID == stepID {
		return runVerify(it, st)
	}
	return nil
}

// trunkCheck is the check the trunk's plan holds for a step, and whether it holds the step: a landing of the step runs
// that check (SQA-378), so a check set in the checkout reaches the step's landing only by a change of the plan alone,
// landed first. A trunk whose plan cannot be read says why.
func trunkCheck(root, itemID, stepID string) (string, bool, error) {
	held, err := commandInput(root, nil, "git", "cat-file", "blob", "HEAD:"+plan.Path)
	if err != nil {
		return "", false, err
	}
	trunk, err := plan.Parse(held)
	if err != nil {
		return "", false, fmt.Errorf("the trunk's plan: %w", err)
	}
	step, found := plan.ExactStep(trunk, itemID, stepID)
	return step.Verify, found, nil
}

// printDecisions lists the decisions still open, oldest first as the
// plan holds them, with the days each has waited: a decision that sits
// stalls the rows it blocks.
func printDecisions(output io.Writer, document plan.Plan, now time.Time) {
	for _, decision := range document.Decisions {
		if decision.Answer != "" {
			continue
		}
		asked, _ := time.Parse(time.DateOnly, decision.Asked)
		days := int(now.Sub(asked).Hours() / hoursPerDay)
		fmt.Fprintf(output, "%s (asked %s, %d days): %s\n", decision.ID, decision.Asked, days, decision.Question)
		if decision.Doctrine {
			fmt.Fprintln(output, "  changes a standing rule: its rows wait for your answer")
		}
		for _, option := range decision.Options {
			mark := " "
			if option == decision.Recommendation {
				mark = "*"
			}
			fmt.Fprintf(output, "  %s %s\n", mark, option)
		}
		if len(decision.Blocks) != 0 {
			fmt.Fprintf(output, "  blocks: %s\n", strings.Join(decision.Blocks, ", "))
		}
	}
}

// hoursPerDay turns a wait into days.
const hoursPerDay = 24

func printStatus(document plan.Plan) {
	for _, entry := range document.Items {
		fmt.Printf("%-30s %d open rows  %s\n", entry.ID, len(entry.Steps), entry.Title)
	}
}

// nextAction: the one-line form of the current step, rendered from the
// dispatch's fields.
func nextAction(document plan.Plan, role string) (string, bool) {
	dispatch := plan.DispatchOf(document)
	if dispatch.Complete {
		return "", false
	}
	return dispatch.Line, true
}

// locateStep finds the dispatched row in the document; a complete dispatch
// or a row the document no longer holds is not found.
func locateStep(document plan.Plan, dispatch plan.Dispatch) (plan.Item, plan.Step, bool) {
	if dispatch.Complete {
		return plan.Item{}, plan.Step{}, false
	}
	for _, it := range document.Items {
		if it.ID != dispatch.Item {
			continue
		}
		if dispatch.Step == "." {
			return it, plan.Step{ID: "."}, true
		}
		for _, st := range it.Steps {
			if st.ID == dispatch.Step {
				return it, st, true
			}
		}
	}
	return plan.Item{}, plan.Step{}, false
}

// printPromptStep renders the task for one located row.
func printPromptStep(it plan.Item, st plan.Step, decided []string, output io.Writer) {
	verify := st.Verify
	if strings.TrimSpace(verify) == "" {
		verify = "MISSING -- add a runnable step.verify before implementation"
	}
	fmt.Fprintf(output, "TASK %s/%s\n%s\nVERIFY %s\n", it.ID, st.ID, st.Title, verify)
	if st.Run != "" {
		fmt.Fprintf(output, "RUN %s, which writes %s; then land the record, editing no code\n", st.Run, st.Record)
	}
	if len(st.Files) != 0 {
		fmt.Fprintf(output, "FILES %s: the change writes these and nothing else\n", strings.Join(st.Files, commandWordSeparator))
	}
	for paragraph := range strings.SplitSeq(st.Rationale, paragraphBreak) {
		if note, noted := strings.CutPrefix(paragraph, notePrefix); noted {
			fmt.Fprintf(output, "NOTE %s\n", strings.Join(strings.Fields(note), commandWordSeparator))
		}
	}
	for _, decision := range decided {
		fmt.Fprintf(output, "UNANSWERED, TAKEN AT ITS RECOMMENDATION %s\n", decision)
	}
	if len(st.DependsOn) != 0 {
		fmt.Fprintf(output, "PREREQUISITES %s\n", strings.Join(st.DependsOn, commandWordSeparator))
	}
	fmt.Fprintf(output, `COMMIT go run ./cmd/loop -land %[1]s/%[2]s (the small gate over the dirty tree, which writes the message, the landing confirmed from git)
SCRATCH tmp/%[1]s/ for this row's probes and documents only
FINDINGS park off-scope work: go run ./cmd/finding -h
`, it.ID, st.ID)
	if st.VerificationBatch != nil {
		for _, checkpoint := range st.VerificationBatch.Checkpoints {
			fmt.Fprintf(output, "BATCH ACCEPTANCE %s: %s\n", checkpoint.ID, checkpoint.Verify)
		}
		fmt.Fprintln(output, "BATCH declarations add required acceptance; full gating and parent completion remain mandatory.")
	}
}

// verifyRefusal is why a step may not take command as its check, nil where it may: a browser test named outside the
// lane runner that makes it run, where it skips; or a check that reads a file under the runtime state directory
// (processlock.StateDirectory) by hand, which the gate's candidate checkout does not hold and whose lines a read's check
// read wrongly three times (passes-query, SQA-453): the passes the lanes and the landings keep are asked of the tool
// that keeps them, validate -passed-since; or a check that cannot run as written by the parse the commit's form stage
// reads it with (runrecord.ParseVerify), so its form fails once, when it is filed, and not at the commit after the work
// is done (check-form: full-measurement/run's check, s=$(...), was refused at its commit on 2026-11-24, the sixth such
// refusal). Whether the packages it names hold a test it runs is the commit's to read, in the change that adds them.
func verifyRefusal(command string) error {
	switch {
	case strings.TrimSpace(command) == "false":
		// A check no work can pass fails at its commit whatever the step did (SQA-482: measured-names-first/do,
		// contended-credit/do, user-size-inapplicable/do and flash-next-projection/do were each filed with it, retired,
		// and landed under another step).
		return errors.New("plan: the check false fails whatever the work does; name the test the change will add (go test ./<package> -run '^<Test>$'), which the commit's form stage finds once it is written")
	case browserVerifyOutsideLane(command):
		return errors.New("plan: a browser test is evidence only where it runs (outside it the test skips): run a page acceptance with " + clioptions.WebUILaneEnvironment + "=1 and a model journey with " + clioptions.ModelJourneyEnvironment + "=1, as their lanes do")
	case strings.Contains(command, processlock.StateDirectory):
		return fmt.Errorf("plan: a check reads %s by hand, which the gate's candidate checkout does not hold; ask the tool that keeps the records: go run ./cmd/validate -passed-since <commit> <package>.<Test>...", processlock.StateDirectory)
	}
	if strings.TrimSpace(command) == "" {
		return nil
	}
	parsed, err := runrecord.ParseVerify(command)
	if err != nil {
		return fmt.Errorf("plan: the check cannot run as written, as the commit's form stage reads it: %w", err)
	}
	// A check that runs a test more than once passes no commit: the verify stage takes one run of a test as its evidence
	// and calls a test that ran again ineligible (internal/testevidence). clone-process/hub-test-order was filed with
	// -count=4000 and refused so by its first preflight, six minutes in (2026-11-27).
	for _, segment := range parsed.Segments {
		for _, flag := range segment.Flags {
			if count, found := strings.CutPrefix(flag, "-count="); segment.Kind == runrecord.SegmentGoTest && found && count != "1" {
				return fmt.Errorf("plan: the check runs its tests %s times (%s), and a commit takes one run of a test as its evidence and passes none that ran again; "+
					"run it once, and where the fault shows one run in many say the runs that show it gone in the step's reasoning or have the test repeat its own case", count, flag)
			}
		}
	}
	return nil
}

// checksRefused is the first refusal (verifyRefusal) of the checks the rows' steps take, nil where each may.
func checksRefused(items []plan.Item) error {
	for _, item := range items {
		for _, step := range item.Steps {
			if err := verifyRefusal(step.Verify); err != nil {
				return fmt.Errorf("%s/%s: %w", item.ID, step.ID, err)
			}
		}
	}
	return nil
}

// browserVerifyOutsideLane: a verify naming a browser test without the switch that makes it run, where outside it the
// test skips: a page acceptance without clioptions.WebUILaneEnvironment and a model journey without
// clioptions.ModelJourneyEnvironment, which their lanes set as they run each by go test.
func browserVerifyOutsideLane(command string) bool {
	return strings.Contains(command, clioptions.BrowserTestPrefix) && !strings.Contains(command, clioptions.WebUILaneEnvironment+"=1") ||
		strings.Contains(command, clioptions.ModelJourneyPrefix) && !strings.Contains(command, clioptions.ModelJourneyEnvironment+"=1")
}

// runVerify executes the step's verify command; its exit code is the verdict.
func runVerify(it plan.Item, st plan.Step) error {
	if strings.TrimSpace(st.Verify) == "" {
		return fmt.Errorf("no verify defined for %s/%s -- add a runnable step.verify (exits 0 iff accepted) before advancing", it.ID, st.ID)
	}
	return quietmachine.Workload("plan verify", os.Stderr, func() error {
		return verifyHeld(it, st)
	})()
}

// verifyHeld keeps the checkpoints, check and undo under a single machine
// share. A child waiting again could block behind a measurement waiting on us.
func verifyHeld(it plan.Item, st plan.Step) error {
	held := []string{quietmachine.HeldEnvironment + "=" + quietmachine.HeldShared}
	if st.VerificationBatch != nil {
		for _, checkpoint := range st.VerificationBatch.Checkpoints {
			fmt.Fprintf(os.Stderr, "plan verify %s/%s checkpoint %s: %s\n", it.ID, st.ID, checkpoint.ID, checkpoint.Verify)
			if _, err := planverify.Execute(context.Background(), commandWorktree, checkpoint.Verify, held); err != nil {
				return fmt.Errorf("verify %s/%s checkpoint %s: %w", it.ID, st.ID, checkpoint.ID, err)
			}
		}
	}
	fmt.Fprintf(os.Stderr, "plan verify %s/%s: %s\n", it.ID, st.ID, st.Verify)
	started := time.Now()
	class, err := planverify.Execute(context.Background(), commandWorktree, st.Verify, held)
	if err != nil {
		return fmt.Errorf("verify %s/%s: %w -- run the named oracle against its real prerequisite or record a recorded stop", it.ID, st.ID, err)
	}
	fmt.Fprintf(os.Stderr, "plan verify %s/%s: PASS verdict=%s\n", it.ID, st.ID, class)
	// The check is judged as the commit attempt judges it, by the attempt's own code (verify-as-gate): its tests listed,
	// and run with the change's production Go restored.
	passed := map[string]time.Duration{st.Verify: time.Since(started)}
	if err := landing.JudgeCheck(context.Background(), commandWorktree, it.ID+"/"+st.ID, passed, os.Stderr); err != nil {
		return fmt.Errorf("verify %s/%s: the check passes on the change, and the commit attempt would refuse it: %w", it.ID, st.ID, err)
	}
	fmt.Fprintf(os.Stderr, "plan verify %s/%s: judged as the commit attempt judges it\n", it.ID, st.ID)
	return nil
}

// All command paths use the same document and campaign validation sequence.
func loadCommandPlan() (plan.Plan, error) {
	document, err := plan.Load("")
	if err != nil {
		return document, err
	}
	if err := plan.Validate(document); err != nil {
		return document, err
	}
	return document, nil
}
