package server

import (
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
)

// A cursor names the publication boundary of this handler. Reconnection takes
// a fresh durable snapshot; artifact IDs retain identity across handler restarts.
type runtimeServingEvent struct {
	Cursor      uint64           `json:"cursor,string"`
	PublishFail uint64           `json:"publish_failures"`
	Activity    *servingActivity `json:"activity,omitempty"`
}

// servingEvents orders serving publication: its mutex spans the durable
// write and the cursor that names it, so a snapshot that reads the cursor
// first holds every record at or before it. The event hub carries each
// publication to the streams.
type servingEvents struct {
	mu     sync.Mutex
	cursor uint64
	// lost holds, by the recipe it served, each attempt measured since that recipe's last recorded one whose record was
	// lost (Handler.publishServing), oldest first: the recipe's next recorded attempt names them
	// (runrecord.ServingObservation.Lost), and the handler records what is still pending as it closes (Handler.recordLost).
	lost map[artifact.ID][]lostAttempt
}

// lostAttempt is an attempt whose record was lost, and why, in words that follow "whose" (named).
type lostAttempt struct {
	observation runrecord.ServingObservation
	why         string
}

// named is the lost attempt as a later attempt of its recipe names it (runrecord.ServingObservation.Lost).
func (lost lostAttempt) named() string {
	return "a " + string(lost.observation.Task) + " attempt before this one, whose " + lost.why
}
