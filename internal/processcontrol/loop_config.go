package processcontrol

const (
	// LoopConfigFile names the machine-local loop configuration in the
	// checkout's process state.
	LoopConfigFile = "loop.json"
	// LegacyLoopConfigFile is where the loop configuration lived before the
	// state directory; it is carried across on first use.
	LegacyLoopConfigFile = "docs/loop.json"
)
