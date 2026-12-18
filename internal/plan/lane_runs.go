package plan

// LanesDueEnvironment names, for a run of the lanes a runner starts, the file that keeps the commit due next (the
// runner's lanes_due.json): between packages the run yields to a newer commit named there (lanes-first/yield), what it
// ran kept as each test ended (RecordEachTestResult).
const LanesDueEnvironment = "OVERGO_LANES_DUE"

// LanesPinnedEnvironment tells a re-test to keep working through product
// edits while still yielding to a change in the verification programs.
const LanesPinnedEnvironment = "OVERGO_LANES_PINNED"

// PublishedByTheLoopEnvironment marks a run of cmd/validate the loop started (its measurement's phases, cmd/loop
// -publish-scorecard): only such a run publishes a scorecard, so every publication files its gaps as rows
// (publish-files-its-gaps). A record published by hand at 948e194a4 left five Wan reference gaps unfiled (SQA-648).
const PublishedByTheLoopEnvironment = "OVERGO_PUBLISHED_BY_THE_LOOP"
