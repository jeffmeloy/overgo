package main

import (
	_ "embed"
	"errors"
	"fmt"
	"net/http"
	"time"

	llamaserver "overgo/internal/server"
	"overgo/internal/strictjson"
)

// exposureLimits are how long the server waits on a peer before it drops the connection: for a request's header, for
// the whole request, and between requests on a kept-alive connection. A peer the server does not control, slow,
// stalled or gone, so fails in a bounded time. They are no measurement and derive from nothing the server knows: they
// are the owner's decision for a server open to such peers, read from exposureRecord, and each is positive.
type exposureLimits struct {
	ReadHeaderSeconds int64 `json:"read_header_seconds"`
	ReadSeconds       int64 `json:"read_seconds"`
	IdleSeconds       int64 `json:"idle_seconds"`
}

// exposureRecord is the owner's record of the exposure limits every server mode serves under.
//
//go:embed exposure_limits.json
var exposureRecord []byte

// exposedServer is the HTTP server that serves handler under the exposure limits record holds; a record that does not
// read strictly, or holds a limit that is not positive, which would let a peer hold a connection for good, is refused.
// Its Shutdown ends the subscriptions pages hold open as its drain begins, after it has closed its listeners, so no page
// subscribes again: they end only with the handler, which closes after the drain, and the drain had waited on the
// page's activity stream for good under one interrupt (SQA-812).
func exposedServer(handler *llamaserver.Handler, record []byte) (*http.Server, error) {
	var limits exposureLimits
	if err := strictjson.DecodeBytes(record, &limits); err != nil {
		return nil, fmt.Errorf("server: the exposure limits: %w", err)
	}
	if limits.ReadHeaderSeconds <= 0 || limits.ReadSeconds <= 0 || limits.IdleSeconds <= 0 {
		return nil, errors.New("server: an exposure limit that is not positive would let a peer hold a connection for good")
	}
	server := &http.Server{
		Handler:           handler,
		ReadHeaderTimeout: time.Duration(limits.ReadHeaderSeconds) * time.Second,
		ReadTimeout:       time.Duration(limits.ReadSeconds) * time.Second,
		IdleTimeout:       time.Duration(limits.IdleSeconds) * time.Second,
	}
	server.RegisterOnShutdown(handler.EndHeldStreams)
	return server, nil
}
