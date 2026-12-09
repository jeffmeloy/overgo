//go:build !wholetree

package suitetest

// wholeTreeBuild says the binary is built with the whole-tree tag, whose tests read the tree by design, so OwnReads
// holds none of them to its package.
const wholeTreeBuild = false
