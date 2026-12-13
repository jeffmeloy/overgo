// Package modelapi is the vocabulary a model's runtime and the layers above it exchange: chat messages, tools and
// their parsing and grammars, generation options and events, embeddings, ranking and adapter readings, the projected
// inputs a media prompt carries, the projector's prompt types and the one Generator interface. It reaches no device
// runtime: internal/inference and internal/projector implement it, and internal/server, the relays and the agents
// speak it without linking CUDA (runtime-types-apart).
package modelapi
