package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"overgo/internal/agentloop"
	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
)

// An agent session's durable entries sit under the response alias root as
// <agent>:<session>-turn-N (a chat turn) and <agent>:<session>-step-N (a
// tool step the coordinator recorded), so the session reads back in the
// order they were committed.
const (
	agentTurnEntry = "turn"
	agentStepEntry = "step"
)

// agentSessionID names an agent's session as its entries are keyed.
func agentSessionID(agent, session string) string {
	if agent == "" {
		return session
	}
	return agent + ":" + session
}

// bufferedResponse holds a response until it is inspected.
type bufferedResponse struct {
	header http.Header
	status int
	body   bytes.Buffer
}

// Header is the held response's header.
func (buffered *bufferedResponse) Header() http.Header { return buffered.header }

// Write holds the body.
func (buffered *bufferedResponse) Write(data []byte) (int, error) { return buffered.body.Write(data) }

// WriteHeader holds the status.
func (buffered *bufferedResponse) WriteHeader(status int) { buffered.status = status }

// relay writes the held response on.
func (buffered *bufferedResponse) relay(response http.ResponseWriter) {
	maps.Copy(response.Header(), buffered.header)
	response.WriteHeader(writtenStatus(buffered.status))
	_, _ = response.Write(buffered.body.Bytes())
}

// writtenStatus: a handler that wrote without a status wrote 200.
func writtenStatus(status int) int {
	if status == 0 {
		return http.StatusOK
	}
	return status
}

// openAgentTurn reads one branch at one store head. The coordinator holds
// the session lock through publication. The step records keep execution
// receipts, while the turn keeps the model's own call IDs and batch order.
func (h *Handler) openAgentTurn(ctx context.Context, sessionID string) (agentloop.TurnHistory, error) {
	var turn agentloop.TurnHistory
	description, ok := h.interactionDescription()
	if !ok {
		return turn, errors.New("server: missing agent interaction identity")
	}
	read := h.repository.ReadAtHead()
	var parent artifact.ID
	for n := 1; n <= h.config.MaxStoredResponses; n++ {
		id := sessionID + "-" + agentTurnEntry + "-" + strconv.Itoa(n)
		interaction, found, err := runrecord.ResolveInteraction(ctx, read, id)
		if err != nil {
			return turn, err
		}
		if !found {
			return h.beginAgentTurn(ctx, id, parent, turn.Previous)
		}
		if interaction.Response != id || interaction.Parent != parent || interaction.Recipe != description.Identity.Recipe || interaction.Model != description.Identity.Model || interaction.Node != description.Interaction.Node {
			return turn, errors.New("server: agent turn differs from the session or served recipe")
		}
		transcript, err := runrecord.RequireInteractionTranscript(ctx, read, interaction.Message)
		if err != nil {
			return turn, err
		}
		status, failure := responseTerminal(ctx, read, interaction)
		if status == "cancelled" {
			// A cancelled prompt is for follow only. Ignore client history
			// even when the first turn was cancelled.
			if turn.Previous == nil {
				turn.Previous = []modelapi.ChatMessage{}
			}
			parent = interaction.ID
			continue
		}
		if status != "completed" || len(transcript.Messages) == 0 || transcript.Messages[len(transcript.Messages)-1].Role != string(modelapi.ChatRoleAssistant) {
			return turn, errors.New("server: unconfirmed agent turn: " + failure)
		}
		steps := interaction.Tools
		for _, reply := range transcript.Messages {
			if reply.Role != string(modelapi.ChatRoleTool) || reply.ToolResultError {
				continue
			}
			if len(steps) == 0 {
				return turn, errors.New("server: recorded tool result has no execution")
			}
			step, err := runrecord.RequireInteraction(ctx, read, steps[0])
			if err != nil {
				return turn, err
			}
			steps = steps[1:]
			number, ok := strings.CutPrefix(step.Response, sessionID+"-step-")
			if !ok || !numbered(number) || step.Recipe != interaction.Recipe || step.Model != interaction.Model || step.Node != interaction.Node {
				return turn, errors.New("server: tool step outside agent session")
			}
			executed, err := runrecord.RequireInteractionTranscript(ctx, read, step.Message)
			if err != nil {
				return turn, err
			}
			if len(executed.Messages) != 2 || executed.Messages[1].ToolCallID != step.Response || executed.Messages[1].Content != reply.Content {
				return turn, errors.New("server: agent result differs from step")
			}
		}
		if len(steps) != 0 {
			return turn, errors.New("server: agent turn has unmatched steps")
		}
		turn.Previous = append(turn.Previous, responseMessages(transcript.Messages)...)
		parent = interaction.ID
	}
	return turn, errors.New("server: the agent session holds its bound of turns")
}

// beginAgentTurn uses the stored Responses registry. An HTTP disconnect
// ends the first reader. Stop and shutdown still cancel the execution.
func (h *Handler) beginAgentTurn(ctx context.Context, id string, parent artifact.ID, previous []modelapi.ChatMessage) (agentloop.TurnHistory, error) {
	if err := ctx.Err(); err != nil {
		return agentloop.TurnHistory{}, err
	}
	durable := context.WithoutCancel(ctx)
	execution, cancel := context.WithCancel(durable)
	live := h.inflight.begin(id, h.config.MaxStoredResponses, cancel)
	if live == nil {
		cancel()
		return agentloop.TurnHistory{}, errors.New("server: stored response capacity is unavailable")
	}
	finish := func(messages []modelapi.ChatMessage, steps []artifact.ID, answer modelapi.ChatMessage, cause error) error {
		defer cancel()
		final := responsesResponse{ID: id, Object: "response", Model: h.config.ModelID, Status: "completed"}
		var err error
		switch {
		case cause == nil && answer.Role == modelapi.ChatRoleAssistant:
			// An undecided write has no result and must return to its operator.
			if len(answer.ToolCalls) == 0 {
				err = h.publishResponseInteraction(durable, id, parent, append(messages, answer), runrecord.OutcomeSucceeded, "", turnRecord{tools: steps})
				if err == nil {
					live.append(answer.Content)
				}
			}
		case execution.Err() != nil:
			final.Status = "cancelled"
			// Keep only the user's prompt. A partial tool batch cannot
			// masquerade as a completed exchange on the next request.
			for _, message := range slices.Backward(messages) {
				if message.Role == modelapi.ChatRoleUser {
					err = h.publishResponseInteraction(durable, id, parent, []modelapi.ChatMessage{message}, runrecord.OutcomeCancelled, "", turnRecord{})
					break
				}
			}
		default:
			final.Status = "failed"
		}
		var failure string
		if err != nil {
			final.Status = "failed"
			failure = err.Error()
		} else if final.Status == "cancelled" {
			failure = "Stopped"
		} else if cause != nil {
			failure = cause.Error()
		}
		live.finish(final, failure)
		return err
	}
	return agentloop.TurnHistory{Previous: previous, Execution: execution, Finish: finish}, nil
}

// hubAgentOutput names a running agent tool's output pieces on the event hub.
const hubAgentOutput = "agent.output"

// agentOutputEvent: one piece of a running tool's output for the session's
// running tool card; the step's result stays the authority.
type agentOutputEvent struct {
	Session  string `json:"session"`
	Sequence int    `json:"sequence"`
	Text     string `json:"text"`
}

// agentOutput publishes a running tool's output as it arrives; a rune split
// across pieces waits for its rest. The tool's one output drain calls it.
func (h *Handler) agentOutput(sessionID string) func([]byte) {
	var pending []byte
	sequence := 0
	return func(piece []byte) {
		pending = append(pending, piece...)
		cut := len(pending)
		for start := len(pending) - 1; start >= 0 && start >= len(pending)-utf8.UTFMax; start-- {
			if utf8.RuneStart(pending[start]) {
				if !utf8.FullRune(pending[start:]) {
					cut = start
				}
				break
			}
		}
		if cut == 0 {
			return
		}
		sequence++
		h.events.publish(hubAgentOutput, agentOutputEvent{Session: sessionID, Sequence: sequence, Text: string(pending[:cut])})
		pending = append(pending[:0], pending[cut:]...)
	}
}

// agentThreadEntry: one entry of a session's thread: a chat turn's user and
// assistant text, or a tool step's call and its result.
type agentThreadEntry struct {
	Kind        string          `json:"kind"`
	Call        string          `json:"call"`
	Interaction string          `json:"interaction"`
	User        string          `json:"user,omitzero"`
	Assistant   string          `json:"assistant,omitzero"`
	Tool        string          `json:"tool,omitzero"`
	Arguments   json.RawMessage `json:"arguments,omitempty"`
	Result      string          `json:"result,omitzero"`
	Error       bool            `json:"error,omitzero"`
}

type agentThreadResponse struct {
	Running   string             `json:"running,omitzero"`
	Session   string             `json:"session"`
	Steps     int                `json:"steps"`
	Bound     int                `json:"bound"`
	Entries   []agentThreadEntry `json:"entries"`
	Truncated bool               `json:"truncated"`
}

// agentThread reads a session's turns and steps back in commit order, as a
// restarted server or a reloaded page resumes it.
func (h *Handler) agentThread(response http.ResponseWriter, request *http.Request) {
	values := request.URL.Query()
	if values.Get("session") == "" {
		writeInvalidRequestMessage(response, "session is required")
		return
	}
	sessionID := agentSessionID(values.Get("agent"), values.Get("session"))
	thread := agentThreadResponse{Running: h.inflight.runningAgentTurn(sessionID), Session: sessionID, Bound: h.config.MaxStoredResponses, Entries: []agentThreadEntry{}}
	// The prefix also names sessions whose names extend this one's: pages are read until the bound's worth of this
	// session's own entries, and one more shows the thread is truncated.
	query := overgodb.DocumentQuery{
		Contracts:     []artifact.DocumentContract{{Kind: artifact.KindEvidence, MediaType: runrecord.InteractionMediaType, Schema: runrecord.InteractionSchema}},
		AliasPrefixes: []string{runrecord.InteractionResponseAliasRoot + sessionID + "-"},
		Order:         overgodb.DocumentOldestFirst,
	}
	// Every page of the thread reads at one head: a step that commits
	// beside the read changes nothing it sees.
	read := h.repository.ReadAtHead()
	visit := func(_ overgodb.DocumentView, interaction runrecord.Interaction) error {
		kind, number, named := strings.Cut(strings.TrimPrefix(interaction.Response, sessionID+"-"), "-")
		if !named || !numbered(number) || (kind != agentTurnEntry && kind != agentStepEntry) {
			return nil // another session whose name extends this one's
		}
		if len(thread.Entries) == thread.Bound {
			thread.Truncated = true
			return errAgentThreadFull
		}
		transcript, err := runrecord.RequireInteractionTranscript(request.Context(), read, interaction.Message)
		if err != nil {
			return err
		}
		entry := agentThreadEntry{Kind: kind, Call: interaction.Response, Interaction: idText(interaction.ID)}
		for _, message := range transcript.Messages {
			switch {
			case kind == agentStepEntry && message.ToolCallID != "":
				entry.Result, entry.Error = message.Content, message.ToolResultError
			case kind == agentStepEntry && len(message.ToolCalls) != 0:
				entry.Tool = message.ToolCalls[0].Name
				if message.ToolCalls[0].Arguments != "" {
					entry.Arguments = json.RawMessage(message.ToolCalls[0].Arguments)
				}
			case message.Role == string(modelapi.ChatRoleUser):
				entry.User = message.Content
			case message.Role == string(modelapi.ChatRoleAssistant):
				entry.Assistant = message.Content
			}
		}
		if kind == agentStepEntry {
			thread.Steps++
		}
		thread.Entries = append(thread.Entries, entry)
		return nil
	}
	for {
		query.MaxResults = thread.Bound + 1 - len(thread.Entries)
		page, err := overgodb.VisitDecodedDocuments(request.Context(), read, query, runrecord.ParseInteraction, visit)
		if errors.Is(err, errAgentThreadFull) || err == nil && page.Next == nil {
			break
		}
		if err != nil {
			writeReadError(response, err)
			return
		}
		query.Cursor = page.Next
	}
	writeJSON(response, http.StatusOK, thread)
}

// errAgentThreadFull stops a thread's read at the entry past its bound.
var errAgentThreadFull = errors.New("agent thread holds more entries than its bound")

// numbered says text is a whole number, as a turn's or a step's place in its session is written.
func numbered(text string) bool {
	_, err := strconv.Atoi(text)
	return err == nil
}

// runningAgentTurn finds a live turn even when the stored thread was
// truncated. The session lock permits only one such turn at a time.
func (r *inflightRegistry) runningAgentTurn(sessionID string) string {
	r.mu.Lock()
	defer r.mu.Unlock()
	for id, turn := range r.turns {
		n, found := strings.CutPrefix(id, sessionID+"-"+agentTurnEntry+"-")
		if found && numbered(n) {
			if _, done, _, _, _ := turn.snapshot(); !done {
				return id
			}
		}
	}
	return ""
}
