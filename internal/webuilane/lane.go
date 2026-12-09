package webuilane

// WaitBudgetEnvironment names how long a browser a test opens may wait for one answer from its page, as
// time.ParseDuration reads it: a limit the user sets on a run of the browser tests. With none set a wait ends at the
// page's answer, its browser's end or its caller's cancellation.
const WaitBudgetEnvironment = "OVERGO_WEBUI_LANE_WAIT"
