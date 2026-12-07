package dataroot

// ReadersEnvironment names, for a gate's test run, the file each test that reads data under a data root appends a line
// to: its package's import path, its top-level name and the path it read, tab-separated (overgodbtest records them as
// a test stages a file or opens a store), so the gate learns which tests read its real data from the tests themselves
// rather than from a build tag or a hand-kept list (real-data-tests-after-commit). The gate keeps only the lines whose
// path lies in its own data root outside the scratch tests make their own roots in.
const ReadersEnvironment = "OVERGO_DATA_ROOT_READERS"
