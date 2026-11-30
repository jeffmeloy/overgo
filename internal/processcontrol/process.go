package processcontrol

// Process is one process that runs on this machine, by its image name, its
// id and the id of the process that started it.
type Process struct {
	Name       string
	ID, Parent int
}
