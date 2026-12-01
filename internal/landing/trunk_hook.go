package landing

// The hook that keeps the trunk for landings (scripts/githooks/reference-transaction).
const (
	trunkHookDirectory = "scripts/githooks"
	trunkHook          = "reference-transaction"
	// trunkBranchConfig is the git config key naming the branch ref landings
	// publish onto and the reference-transaction hook guards.
	trunkBranchConfig = "overgo.trunk"
	// trunkMoveEnvironment marks a landing's ref updates to the hook.
	trunkMoveEnvironment = "OVERGO_TRUNK_MOVE"
)
