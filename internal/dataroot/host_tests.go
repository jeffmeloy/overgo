//go:build !modeltest && !integration

package dataroot

// RealDataTests says this binary is built with the cycle's tags (runrecord.CycleTags), whose tests read the real data:
// such a binary opens the live data root, its store withheld (reach), and its tests run on it (overgodbtest.MainDataRoot).
const RealDataTests = false
