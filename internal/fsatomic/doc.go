// Package fsatomic owns the durable namespace primitives shared by staged-file
// publishers. Replace makes a same-volume move durable before returning;
// SyncFile persists metadata changes made through hard links; SyncDirectory
// persists the containing namespace where the operating system documents that
// operation; PublishDirectory moves a completed staged directory to a name
// that must not exist. One owner keeps the platform split from being re-derived beside
// each store.
package fsatomic

// SupportedSystems lists the operating systems overgo supports and vets on every landing.
var SupportedSystems = []string{"linux", "windows"}
