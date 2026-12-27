package landing

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"slices"
	"strings"
	"time"

	"overgo/internal/gitauthority"
	"overgo/internal/plan"
	"overgo/internal/processlock"
)

// ReportFiling is the commit that filed the report's rows (guidance-ops, comfy-recorder and those after them): a row it
// added to the plan is one of them, by its identity, never by a commit's wording.
const ReportFiling = "9479f5815"

// unknownCount is the count of a measure no record holds.
const unknownCount = -1

// Delivery is what the window since the work's last measured milestone says of its delivery (deliveryWindow), read
// from Git and the gate's run records of a checkout and nothing else (review-fixes/status-measures, SQA-376): the
// commits, those changing the plan alone apart; the steps they landed, the steps added to the plan and those retired;
// how many landings were of the report's rows; the commit attempts the gate refused, by the stage that refused them,
// with the refused runs of unknown kind (records from before runs said their kind) and the preflights apart; the
// gate's hours over its runs, of which the waits, its processor and card hours; and the hours nothing was in flight. A
// measure no record holds is unknown (unknownCount), not zero.
type Delivery struct {
	Since time.Time `json:"since"`
	// Opened says the event the window opened at (deliveryWindow).
	Opened         string   `json:"opened,omitempty"`
	Revision       string   `json:"revision"`
	Commits        int      `json:"commits"`
	PlanOnly       int      `json:"plan_only_commits"`
	Landed         []string `json:"landed,omitempty"`
	Added          []string `json:"added,omitempty"`
	Retired        []string `json:"retired,omitempty"`
	ReportLandings int      `json:"report_landings"`
	// ReportUnread is why the report's rows could not be read, which leaves ReportLandings unknown.
	ReportUnread      string         `json:"report_unread,omitempty"`
	Refused           map[string]int `json:"refused_by_stage,omitempty"`
	UnknownKind       map[string]int `json:"refused_of_unknown_kind,omitempty"`
	Preflights        int            `json:"preflights"`
	PreflightsRefused int            `json:"preflights_refused"`
	GateHours         float64        `json:"gate_hours"`
	WaitHours         float64        `json:"wait_hours"`
	// FirstPass of Landings are the window's landings made on their reference's first commit attempt since it last
	// landed, and FirstPassAll of LandingsAll the same since RecordSince, the first run that said its kind: a refused run
	// from before cannot be told from a preflight, so no rate is read from those (first-pass/since). Worst is the most
	// attempts one of the window's landings took, and WorstReference its reference (first-pass/do).
	FirstPass      int       `json:"first_pass"`
	Landings       int       `json:"landings"`
	FirstPassAll   int       `json:"first_pass_all"`
	LandingsAll    int       `json:"landings_all"`
	RecordSince    time.Time `json:"record_since"`
	Worst          int       `json:"worst_attempts"`
	WorstReference string    `json:"worst_reference,omitempty"`
	// StageWalls splits each gate stage's summed wall across the day's landings
	// between changes that reached card/browser lanes and those that reached none.
	StageWalls StageWalls `json:"stage_walls,omitzero"`
	// OverheadHours is gate time outside model compute (all waits, preflights,
	// refused attempts, non-model stages, and non-model lanes such as webui),
	// and LaneWalls keeps each executed lane's summed wall apart (SQA-581).
	OverheadHours float64                  `json:"overhead_hours,omitempty"`
	LaneWalls     map[string]time.Duration `json:"lane_walls,omitempty"`
	// CPUHours is the processor time the window's runs recorded (spent.CPU), CPUUnrecorded how many of them kept none,
	// whose time is unknown, and GPUHours the time their checks held the graphics card (spent.modelDuration).
	CPUHours      float64     `json:"cpu_hours,omitempty"`
	CPUUnrecorded int         `json:"cpu_unrecorded_runs,omitempty"`
	GPUHours      float64     `json:"gpu_hours,omitempty"`
	DeviceHolds   DeviceHolds `json:"device_holds"`
	// IdleHours are the hours of the window to its end nothing was in flight (inFlight), and until the end it is read
	// to, the moment DayDelivery reads it at, the moment its runs are read where none was given.
	IdleHours float64 `json:"idle_hours,omitempty"`
	until     time.Time
	// History is what the window's records say against the campaign close's zero targets (History.classify), from the
	// window's commits, newest first, as commits holds them.
	History History `json:"history,omitzero"`
	// Trials groups recorded results by date and item. A window without evidence has no known counts.
	Trials      map[string]map[string]*TrialCounts `json:"trials"`
	TrialErrors []string                           `json:"trial_errors,omitempty"`
	commits     []historyCommit
}

// StageWalls sums each gate stage's wall duration across a day's landings,
// separating changes that reached a card or browser lane from changes that
// reached none.
type StageWalls struct {
	ReachedCount   int                      `json:"reached_count,omitempty"`
	UnreachedCount int                      `json:"unreached_count,omitempty"`
	Reached        map[string]time.Duration `json:"reached,omitempty"`
	Unreached      map[string]time.Duration `json:"unreached,omitempty"`
}

// Lines formats the stage wall breakdowns for `cmd/loop -status`, ordering each
// bucket's stages from slowest to fastest so the largest cost stands first.
func (walls StageWalls) Lines() []string {
	formatBucket := func(label string, count int, stages map[string]time.Duration) string {
		type entry struct {
			name string
			wall time.Duration
		}
		entries := make([]entry, 0, len(stages))
		for name, wall := range stages {
			entries = append(entries, entry{name: name, wall: wall})
		}
		slices.SortFunc(entries, func(a, b entry) int {
			if c := cmp.Compare(b.wall, a.wall); c != 0 {
				return c
			}
			return cmp.Compare(a.name, b.name)
		})
		parts := make([]string, 0, len(entries))
		for _, item := range entries {
			parts = append(parts, fmt.Sprintf("%s %s", item.name, item.wall.Round(time.Millisecond)))
		}
		noun := "landings"
		if count == 1 {
			noun = "landing"
		}
		return fmt.Sprintf("stage walls (%s, %d %s): %s", label, count, noun, strings.Join(parts, ", "))
	}
	var lines []string
	if walls.UnreachedCount > 0 {
		lines = append(lines, formatBucket("no card/browser lane", walls.UnreachedCount, walls.Unreached))
	}
	if walls.ReachedCount > 0 {
		lines = append(lines, formatBucket("card/browser lanes", walls.ReachedCount, walls.Reached))
	}
	return lines
}

// OverheadLine formats the non-model gate overhead and per-lane durations for
// `cmd/loop -status` so process speed is read apart from model compute (SQA-581).
func (delivery Delivery) OverheadLine() string {
	if delivery.GateHours == 0 && len(delivery.LaneWalls) == 0 {
		return ""
	}
	line := fmt.Sprintf("gate overhead: %.2fh of %.2fh (waits %.2fh)", delivery.OverheadHours, delivery.GateHours, delivery.WaitHours)
	if len(delivery.LaneWalls) == 0 {
		return line
	}
	names := make([]string, 0, len(delivery.LaneWalls))
	for name := range delivery.LaneWalls {
		names = append(names, name)
	}
	slices.SortFunc(names, func(a, b string) int {
		if c := cmp.Compare(delivery.LaneWalls[b], delivery.LaneWalls[a]); c != 0 {
			return c
		}
		return cmp.Compare(a, b)
	})
	parts := make([]string, 0, len(names))
	for _, name := range names {
		parts = append(parts, fmt.Sprintf("%s %s", name, delivery.LaneWalls[name].Round(time.Millisecond)))
	}
	return line + "; lanes: " + strings.Join(parts, ", ")
}

func (run spent) overheadDuration() time.Duration {
	total := run.Ended.Sub(run.Started)
	if model := run.modelDuration(); total > model {
		return total - model
	}
	return 0
}

// DayDelivery reads the delivery of the day before now in the repository of the checkout at root, its runs from its
// trunk's record, its report's rows those reportFiling added to the plan. It writes nothing.
func DayDelivery(ctx context.Context, root string, now time.Time, reportFiling string) (Delivery, error) {
	trunk, err := processlock.TrunkOf(ctx, root)
	if err != nil {
		return Delivery{}, err
	}
	window, err := deliveryWindow(ctx, trunk)
	if err != nil {
		return Delivery{}, err
	}
	return windowDelivery(ctx, root, trunk, Delivery{Since: window.since, Opened: window.opened, ReportLandings: unknownCount, Refused: map[string]int{},
		UnknownKind: map[string]int{}, until: now}, reportFiling)
}

// CampaignHistory is what the trunk's records of the checkout at root say from the campaign's start (campaignWindow,
// the plan's baseline commit) to now against a campaign close's zero targets (History), read as a day's delivery reads
// its window, with what they say from the newest measurement run on counted again (History.Current), and the window's
// start in words. It writes nothing.
func CampaignHistory(ctx context.Context, root string, now time.Time) (History, string, error) {
	trunk, err := processlock.TrunkOf(ctx, root)
	if err != nil {
		return History{}, "", err
	}
	window, err := campaignWindow(ctx, trunk)
	if err != nil {
		return History{}, "", err
	}
	delivery, err := windowDelivery(ctx, root, trunk, Delivery{Since: window.since, Opened: window.opened, ReportLandings: unknownCount, Refused: map[string]int{},
		UnknownKind: map[string]int{}, until: now}, "")
	return delivery.History, window.opened, err
}

// windowDelivery reads delivery's window, from its Since to its until, in the repository of the checkout at root and its
// trunk (DayDelivery).
func windowDelivery(ctx context.Context, root string, trunk processlock.Trunk, delivery Delivery, reportFiling string) (Delivery, error) {
	head, err := gitauthority.Query(ctx, root, "rev-parse", "--short", "HEAD")
	if err != nil {
		return Delivery{}, err
	}
	delivery.Revision = strings.TrimSpace(string(head))
	since := delivery.Since.Format(time.RFC3339)
	log, err := gitauthority.Query(ctx, root, "log", "--since="+since, "--format=%x1e%H%x00%cI%x00%B%x1f", "--name-only", "HEAD")
	if err != nil {
		return Delivery{}, err
	}
	for entry := range strings.SplitSeq(string(log), "\x1e") {
		message, files, found := strings.Cut(entry, "\x1f")
		if !found {
			continue
		}
		hash, message, _ := strings.Cut(message, "\x00")
		committed, body, _ := strings.Cut(message, "\x00")
		at, err := time.Parse(time.RFC3339, committed)
		if err != nil {
			return Delivery{}, err
		}
		delivery.Commits++
		touched := strings.Fields(files)
		planOnly := len(touched) != 0 && onlyReviewerFiles(touched)
		if planOnly {
			delivery.PlanOnly++
		}
		delivery.commits = append(delivery.commits, historyCommit{hash: hash, body: body, at: at, planOnly: planOnly})
		for line := range strings.Lines(body) {
			if row, landed := strings.CutPrefix(strings.TrimSpace(line), "Landed-Row: "); landed {
				delivery.Landed = append(delivery.Landed, row)
			}
			if row, retired := strings.CutPrefix(strings.TrimSpace(line), "Retired-Row: "); retired {
				delivery.Retired = append(delivery.Retired, row)
			}
		}
	}
	slices.Sort(delivery.Landed)
	slices.Sort(delivery.Retired)
	if delivery.Added, err = addedSteps(ctx, root, since, delivery.Landed, delivery.Retired); err != nil {
		return Delivery{}, err
	}
	if rows, err := filedRows(ctx, root, reportFiling); err != nil {
		delivery.ReportUnread = err.Error()
	} else {
		delivery.ReportLandings = 0
		for _, landed := range delivery.Landed {
			item, _, _ := strings.Cut(landed, "/")
			if slices.Contains(rows, item) {
				delivery.ReportLandings++
			}
		}
	}
	return delivery, delivery.readRuns(trunk)
}

// readRuns counts the gate's runs that started in the window, from the trunk's run records, and reads the window's
// history from them, the refusals recorded and the re-test runners' log beside them (History.classify), and the hours
// nothing was in flight in it, the newest measurement run among what was (inFlight), each read and never created.
func (delivery *Delivery) readRuns(trunk processlock.Trunk) error {
	var runs []spent
	var refusals []Refusal
	for _, record := range []struct {
		entry processlock.TrunkEntry
		into  any
	}{{processlock.LandingWaits, &runs}, {processlock.LandingRefusals, &refusals}} {
		data, err := os.ReadFile(record.entry.Path(trunk))
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		if err := json.Unmarshal(data, record.into); err != nil {
			return err
		}
	}
	retests, err := readRetests(processlock.LanesLog.Path(trunk))
	if err != nil {
		return err
	}
	landed := delivery.History.classify(delivery.Since, runs, refusals, retests, delivery.commits)
	for _, commit := range delivery.commits {
		if strings.Contains(commit.body, "Trial-") {
			delivery.readTrials(commit, landed[commit.hash])
		}
	}
	measured, recorded, err := plan.ReadMeasurementRun(trunk)
	if err != nil {
		return err
	}
	until := delivery.until
	if until.IsZero() {
		until = time.Now()
	}
	// From the newest measurement run's start, where it falls after the window opened, the history counts again what it
	// certifies: a day's delivery opens at that run already (deliveryWindow), a campaign's history at its baseline.
	if recorded && measured.Started.After(delivery.Since) && measured.Started.Before(until) {
		delivery.History.certify(measured.Started, runs, refusals, retests, delivery.commits)
	}
	runs = settled(runs)
	busy := inFlight(until, runs, retests, measured, recorded)
	delivery.IdleHours = uncovered(delivery.Since, until, busy).Hours()
	delivery.DeviceHolds = deviceHolds(delivery.Since, until, busy, retests)
	slices.SortStableFunc(runs, func(a, b spent) int { return a.Started.Compare(b.Started) })
	// A landing's attempts are the refused commit attempts of the row of it most attempted, since that row last landed,
	// and itself: rows, not the reference's text, so a batch landed again with a row more is no first pass (sharesRow).
	attempts := map[string]int{}
	for _, run := range runs {
		if delivery.RecordSince.IsZero() && run.Kind != "" {
			delivery.RecordSince = run.Started
		}
		kinded := !delivery.RecordSince.IsZero()
		inWindow := !run.Started.Before(delivery.Since)
		switch {
		case run.Outcome == outcomeLanded:
			took := 1
			for _, row := range referenceRows(run.Reference) {
				took = max(took, attempts[row]+1)
				delete(attempts, row)
			}
			if kinded {
				delivery.LandingsAll++
				if took == 1 {
					delivery.FirstPassAll++
				}
			}
			if inWindow {
				delivery.Landings++
				if took == 1 {
					delivery.FirstPass++
				}
				if took > delivery.Worst {
					delivery.Worst, delivery.WorstReference = took, run.Reference
				}
			}
		case run.Kind == kindCommit:
			for _, row := range referenceRows(run.Reference) {
				attempts[row]++
			}
		}
		if !inWindow {
			continue
		}
		delivery.GateHours += run.Ended.Sub(run.Started).Hours()
		delivery.WaitHours += (run.Queue + run.Measurement + run.Turn + run.Device).Hours()
		delivery.OverheadHours += run.overheadDuration().Hours()
		delivery.GPUHours += run.modelDuration().Hours()
		if run.CPU == 0 {
			delivery.CPUUnrecorded++
		}
		delivery.CPUHours += run.CPU.Hours()
		for laneName, wall := range run.LaneWalls {
			if delivery.LaneWalls == nil {
				delivery.LaneWalls = map[string]time.Duration{}
			}
			delivery.LaneWalls[laneName] += wall
		}
		switch {
		case run.Outcome == outcomeLanded:
			if run.reachedLane() {
				delivery.StageWalls.ReachedCount++
				if delivery.StageWalls.Reached == nil {
					delivery.StageWalls.Reached = map[string]time.Duration{}
				}
				for stage, wall := range run.Stages {
					delivery.StageWalls.Reached[stage] += wall
				}
			} else {
				delivery.StageWalls.UnreachedCount++
				if delivery.StageWalls.Unreached == nil {
					delivery.StageWalls.Unreached = map[string]time.Duration{}
				}
				for stage, wall := range run.Stages {
					delivery.StageWalls.Unreached[stage] += wall
				}
			}
		case run.Outcome == outcomePreflight:
			delivery.Preflights++
		case run.Kind == kindPreflight:
			delivery.Preflights++
			delivery.PreflightsRefused++
		case run.Kind == kindCommit:
			delivery.Refused[run.Outcome]++
		default:
			delivery.UnknownKind[run.Outcome]++
		}
	}
	return nil
}

// planSteps are the steps of the plan at a revision, item/step, read for their identities alone.
func planSteps(ctx context.Context, root, revision string) ([]string, error) {
	data, err := gitauthority.Query(ctx, root, "show", revision+":docs/plan.json")
	if err != nil {
		return nil, err
	}
	var document struct {
		Items []struct {
			ID    string `json:"id"`
			Steps []struct {
				ID string `json:"id"`
			} `json:"steps"`
		} `json:"items"`
	}
	if err := json.Unmarshal(data, &document); err != nil {
		return nil, err
	}
	var steps []string
	for _, item := range document.Items {
		for _, step := range item.Steps {
			steps = append(steps, item.ID+"/"+step.ID)
		}
	}
	return steps, nil
}

// addedSteps are the steps the window added to the plan: those of the head's plan, or landed or retired in the window,
// that the plan before the window did not hold. With no commit before the window, every one is added.
func addedSteps(ctx context.Context, root, since string, landed, retired []string) ([]string, error) {
	held, err := planSteps(ctx, root, "HEAD")
	if err != nil {
		return nil, err
	}
	var before []string
	base, err := gitauthority.Query(ctx, root, "rev-list", "-1", "--before="+since, "HEAD")
	if err != nil {
		return nil, err
	}
	// A history that begins inside the window held no step before it.
	if strings.TrimSpace(string(base)) != "" {
		if before, err = planSteps(ctx, root, strings.TrimSpace(string(base))); err != nil {
			return nil, err
		}
	}
	var added []string
	for _, step := range slices.Concat(held, landed, retired) {
		if !slices.Contains(before, step) && !slices.Contains(added, step) {
			added = append(added, step)
		}
	}
	slices.Sort(added)
	return added, nil
}

// filedRows are the rows a commit added to the plan.
func filedRows(ctx context.Context, root, filing string) ([]string, error) {
	after, err := planSteps(ctx, root, filing)
	if err != nil {
		return nil, err
	}
	before, err := planSteps(ctx, root, filing+"^")
	if err != nil {
		return nil, err
	}
	var rows []string
	for _, step := range after {
		item, _, _ := strings.Cut(step, "/")
		if !slices.ContainsFunc(before, func(held string) bool { return strings.HasPrefix(held, item+"/") }) && !slices.Contains(rows, item) {
			rows = append(rows, item)
		}
	}
	return rows, nil
}

// String is the delivery summary followed by the trial results by day and item.
func (delivery Delivery) String() string {
	stages := func(counts map[string]int) string {
		var parts []string
		for _, stage := range slices.Sorted(func(yield func(string) bool) {
			for stage := range counts {
				if !yield(stage) {
					return
				}
			}
		}) {
			parts = append(parts, fmt.Sprintf("%s %d", stage, counts[stage]))
		}
		return strings.Join(parts, ", ")
	}
	refused := 0
	for _, count := range delivery.Refused {
		refused += count
	}
	unknown := 0
	for _, count := range delivery.UnknownKind {
		unknown += count
	}
	report := "unknown"
	if delivery.ReportUnread != "" {
		report += " (" + delivery.ReportUnread + ")"
	}
	if delivery.ReportLandings != unknownCount {
		report = fmt.Sprint(delivery.ReportLandings)
	}
	first := fmt.Sprintf("first pass %d of %d landings", delivery.FirstPass, delivery.Landings)
	if delivery.Worst > 1 {
		first += fmt.Sprintf(", the most attempts %d (%s)", delivery.Worst, delivery.WorstReference)
	}
	if delivery.LandingsAll > 0 {
		first += fmt.Sprintf("; %d of %d since %s", delivery.FirstPassAll, delivery.LandingsAll, delivery.RecordSince.Format(time.DateOnly))
	}
	return fmt.Sprintf("since %s (%s) to %s: %s; %d commits (%d plan-only); steps %d landed, %d added, %d retired; report rows landed %s; "+
		"%d commit attempts failed (%s), %d failed of unknown kind (%s), %d preflights (%d failed); gate %.1f h, %.1f h of it waiting; %s",
		delivery.Since.Format(time.DateTime), delivery.Opened, delivery.Revision, first, delivery.Commits, delivery.PlanOnly, len(delivery.Landed),
		len(delivery.Added), len(delivery.Retired), report, refused, stages(delivery.Refused), unknown, stages(delivery.UnknownKind), delivery.Preflights,
		delivery.PreflightsRefused, delivery.GateHours, delivery.WaitHours, delivery.perVerdict()) + delivery.trialLines()
}

// perVerdict says what the window's work cost each verdict it completed (no-magic-numbers/delivery): the gate's
// verdicts, its landings and the refusals put down to their change (History.Refused), with its retries, its waits, the
// processor time its runs recorded, those that recorded none counted apart, and the card time its checks held, each a
// verdict; the re-test's, the runs that passed and those that did not, with its hours and its yields; and the hours
// nothing was in flight, and those of runs that completed no verdict (History.EmptyHours). The cost is read per verdict
// completed, never from the length of a queue, which checks skipped would shorten for no gain.
func (delivery Delivery) perVerdict() string {
	retries := 0
	for _, count := range delivery.History.Retries {
		retries += count
	}
	each := func(total float64, verdicts int) string {
		if verdicts == 0 {
			return fmt.Sprintf("%.2f in all", total)
		}
		return fmt.Sprintf("%.2f", total/float64(verdicts))
	}
	gate := delivery.Landings + delivery.History.Refused[causeChange]
	retest := delivery.History.Retests["passed"] + delivery.History.Retests["red"]
	return fmt.Sprintf("per completed verdict: the gate's %d (%d landed, %d refused for their change): %s retries, %s h waiting, %s processor hours "+
		"(%d runs recorded none), %s card hours; the re-test's %d (%d passed, %d red): %s h, %d yields; %.1f h with nothing in flight, %.1f h of runs completing no verdict",
		gate, delivery.Landings, delivery.History.Refused[causeChange], each(float64(retries), gate), each(delivery.WaitHours, gate), each(delivery.CPUHours, gate),
		delivery.CPUUnrecorded, each(delivery.GPUHours, gate), retest, delivery.History.Retests["passed"], delivery.History.Retests["red"],
		each(delivery.History.RetestHours, retest), delivery.History.Retests["yielded"], delivery.IdleHours, delivery.History.EmptyHours)
}
