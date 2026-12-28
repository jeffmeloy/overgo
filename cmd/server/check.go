package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"

	"overgo/internal/apimanifest"
	"overgo/internal/clioptions"
	"overgo/internal/processcontrol"
	"overgo/internal/strictjson"
)

type agentProtocol struct{ agent, route string }

const (
	chatRoute      = "/v1/chat/completions"
	messagesRoute  = "/v1/messages"
	responsesRoute = "/v1/responses"
)

var agentProtocols = []agentProtocol{{"opencode", chatRoute}, {"claude-code", messagesRoute}, {"codex", responsesRoute}}

type agentModel struct {
	ID   string `json:"id"`
	Meta struct {
		Context int `json:"n_ctx"`
		Output  int `json:"max_output_tokens"`
	} `json:"meta"`
}

type agentProbe struct {
	root, key string
	tokens    int
	model     agentModel
	client    http.Client
}

func runAgentCommand(args []string, out io.Writer) error {
	flags := flag.NewFlagSet("server "+args[0], flag.ContinueOnError)
	flags.SetOutput(out)
	protocols := agentProtocols
	var target agentConfig
	if args[0] == "connect" {
		if len(args) < 2 {
			return errors.New("usage: server connect <claude-code|opencode|codex> [options]")
		}
		protocols = nil
		for _, protocol := range agentProtocols {
			if protocol.agent == args[1] {
				protocols = []agentProtocol{protocol}
				target.agent = protocol.agent
			}
		}
		if protocols == nil {
			return errors.New("choose claude-code, opencode or codex")
		}
		args = args[1:]
		target.flags(flags)
	}
	server := flags.String("server", "http://127.0.0.1:8080", "Overgo origin or /v1 URL (HTTP only on loopback)")
	keyFile := flags.String("api-key-file", "", "read bearer token from file (default OVERGO_API_KEY)")
	budget := flags.Duration("budget", 0, "required time limit across all HTTP requests, e.g. 2m")
	tokens := flags.Int("max-tokens", 0, "output cap per turn (default server limit up to half the context), at most three turns per protocol")
	if err := flags.Parse(args[1:]); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if flags.NArg() != 0 {
		return errors.New("unexpected positional arguments after options")
	}
	if target.agent != "" {
		if err := target.resolve(); err != nil {
			return err
		}
		if target.undo {
			return target.restore(out)
		}
	}
	if *budget <= 0 || clioptions.ExplicitOverrides(flags).Has("max-tokens") && *tokens <= 0 {
		return errors.New("supply a positive -budget duration, and a positive -max-tokens if specified")
	}
	endpoint, err := url.Parse(strings.TrimRight(*server, "/"))
	if err != nil {
		// A URL parse error includes the untrusted input, possibly credentials.
		return fmt.Errorf("invalid server origin (%T)", err)
	}
	if endpoint.User != nil || endpoint.Hostname() == "" || endpoint.RawQuery != "" || endpoint.ForceQuery || endpoint.Fragment != "" || (endpoint.EscapedPath() != "" && endpoint.EscapedPath() != "/v1") ||
		!(endpoint.Scheme == "https" || endpoint.Scheme == "http" && (endpoint.Hostname() == "localhost" || net.ParseIP(endpoint.Hostname()).IsLoopback())) {
		return errors.New("use a server origin without credentials, query or fragment, with HTTPS outside loopback")
	}
	key, err := serverKey(*keyFile)
	if err != nil {
		return err
	}
	probe := agentProbe{root: endpoint.Scheme + "://" + endpoint.Host, key: key, tokens: *tokens,
		client: http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}}
	parent, stop := processcontrol.SignalContext(context.Background())
	defer stop()
	ctx, cancel := probeContext(parent, *budget)
	defer cancel()
	if target.mcp {
		if err := probe.checkMCP(ctx); err != nil {
			return err
		}
	} else if err := probe.check(ctx, protocols, out); err != nil {
		return err
	}
	if target.agent != "" {
		return target.connect(out, agentSettings{probe.model, probe.root, probe.key != ""})
	}
	return nil
}

// A generation workspace can run without a chat model. Check its MCP
// handshake without executing a tool or asking for a completion.
func (p *agentProbe) checkMCP(ctx context.Context) error {
	if p.key == "" {
		return errors.New("MCP requires -api-key-file or OVERGO_API_KEY")
	}
	const version = "2025-06-18"
	req := wireObject{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": wireObject{
		"protocolVersion": version, "capabilities": wireObject{}, "clientInfo": wireObject{"name": "overgo", "version": "1"},
	}}
	var reply struct {
		JSONRPC string
		ID      int
		Error   json.RawMessage
		Result  struct {
			ProtocolVersion string
			ServerInfo      struct{ Name string }
			Capabilities    struct{ Tools map[string]json.RawMessage }
		}
	}
	if err := p.request(ctx, apimanifest.CapabilityMCP, req, &reply); err != nil {
		return fmt.Errorf("MCP initialization: %w", err)
	}
	if reply.JSONRPC != "2.0" || reply.ID != 1 || reply.Error != nil || reply.Result.ProtocolVersion != version ||
		reply.Result.ServerInfo.Name != "overgo" || reply.Result.Capabilities.Tools == nil {
		return errors.New("expected Overgo MCP with tools")
	}
	return nil
}

func (p *agentProbe) request(ctx context.Context, path string, body any, answer any) error {
	method := http.MethodGet
	var data bytes.Buffer
	if body != nil {
		method = http.MethodPost
		if err := json.NewEncoder(&data).Encode(body); err != nil {
			return err
		}
	}
	req, err := http.NewRequestWithContext(ctx, method, p.root+path, &data)
	if err != nil {
		return errors.New("invalid probe request")
	}
	req.Header.Set("Content-Type", "application/json")
	if path == messagesRoute {
		req.Header.Set("anthropic-version", "2023-06-01")
	}
	if p.key != "" && body != nil {
		req.Header.Set("Authorization", "Bearer "+p.key)
	}
	res, err := p.client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return context.Cause(ctx)
		}
		return errors.New("cannot reach server, check -server and TLS")
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return fmt.Errorf("HTTP %d", res.StatusCode)
	}
	// Never echo a peer's error body or a malformed field into the terminal.
	var raw json.RawMessage
	if strictjson.DecodeBounded(res.Body, 1<<20, &raw) != nil || json.Unmarshal(raw, answer) != nil {
		if ctx.Err() != nil {
			return context.Cause(ctx)
		}
		return errors.New("invalid or oversized JSON response")
	}
	return nil
}

func (p *agentProbe) check(ctx context.Context, protocols []agentProtocol, out io.Writer) error {
	var listing struct {
		Data []agentModel `json:"data"`
	}
	if err := p.request(ctx, "/v1/models", nil, &listing); err != nil {
		return fmt.Errorf("/v1/models: %w", err)
	}
	if len(listing.Data) != 1 {
		return errors.New("/v1/models must advertise one served model")
	}
	m := listing.Data[0]
	if strings.TrimSpace(m.ID) == "" || p.key != "" && strings.Contains(m.ID, p.key) || m.Meta.Context <= 1 || m.Meta.Output <= 0 {
		return errors.New("/v1/models requires a served id, meta.n_ctx and meta.max_output_tokens")
	}
	p.model = m
	if p.tokens == 0 {
		// Reserve at least as much space for the prompt as for generation.
		p.tokens = m.Meta.Context / 2
	}
	p.tokens = min(p.tokens, m.Meta.Output, m.Meta.Context-1)
	fmt.Fprintf(out, "Model %q, context %d, max output %d, probe cap %d tokens per turn.\n", m.ID, m.Meta.Context, m.Meta.Output, p.tokens)
	// https://docs.ollama.com/integrations/{claude-code,opencode,codex}
	// gives 64k guidance for local deployments of all three agents.
	compare := func(have, want int) string {
		if have < want {
			return "below"
		}
		return "at or above"
	}
	fmt.Fprintf(out, "Context %s the Ollama integration guides' 64K (%d token) recommendation.\n", compare(m.Meta.Context, 64<<10), 64<<10)
	var failures []error
	for _, protocol := range protocols {
		if protocol.route == messagesRoute {
			// https://code.claude.com/docs/en/env-vars#claude-code-max-output-tokens
			fmt.Fprintf(out, "Output %s Claude Code's 32000 token default for unrecognized model IDs.\n", compare(m.Meta.Output, 32000))
		}
		fmt.Fprintf(out, "%s %s ", protocol.agent, protocol.route)
		if err := p.exercise(ctx, protocol.route); err != nil {
			fmt.Fprintln(out, err)
			failures = append(failures, fmt.Errorf("%s %s: %w", protocol.agent, protocol.route, err))
			if ctx.Err() != nil {
				break
			}
		} else {
			fmt.Fprintln(out, "verified forced call, result round trip and multi-tool selection")
		}
	}
	fmt.Fprintln(out, "Non-streaming tool probes only. Full agent sessions and their token needs remain untested.")
	return errors.Join(failures...)
}

type wireObject = map[string]any

func (p *agentProbe) exercise(ctx context.Context, path string) error {
	var receipt [4]byte
	rand.Read(receipt[:])
	result := fmt.Sprintf("%x", receipt)
	var follow []any
	for _, stage := range []string{"forced", "result", "selection"} {
		prompt := "Look up the weather in Oslo. After receiving the tool result reply with only its exact value."
		names := []string{"weather"}
		if stage == "selection" {
			prompt = "What time is it in Paris now? Use the appropriate tool."
			names = append(names, "local_time")
		}
		turns := []any{wireObject{"role": "user", "content": prompt}}
		if stage == "result" {
			turns = append(turns, follow...)
		}
		body := p.turn(path, turns, names, stage == "forced")
		var answer probeAnswer
		if err := p.request(ctx, path, body, &answer); err != nil {
			return fmt.Errorf("%s: %w", stage, err)
		}
		if answer.Model != p.model.ID {
			return fmt.Errorf("%s: answer model differs from listing", stage)
		}
		calls, text, complete := answer.read(path, stage == "result")
		if !complete {
			return fmt.Errorf("%s: unexpected or incomplete turn", stage)
		}
		if stage == "result" {
			if len(calls) != 0 || strings.TrimSpace(text) != result {
				return errors.New("result: answer did not return the supplied tool result")
			}
			continue
		}
		if len(calls) != 1 || strings.TrimSpace(calls[0].id) == "" || calls[0].name != names[len(names)-1] {
			return fmt.Errorf("%s: expected one structured %s call with an ID", stage, names[len(names)-1])
		}
		call := calls[0]
		var args map[string]string
		city := "Oslo"
		if stage == "selection" {
			city = "Paris"
		}
		if strictjson.DecodeBytes([]byte(call.args), &args) != nil || len(args) != 1 || args["city"] != city {
			return fmt.Errorf("%s: wrong tool arguments", stage)
		}
		if stage == "forced" {
			follow = call.replay(path, result)
		}
	}
	return nil
}

func (p *agentProbe) turn(path string, turns []any, names []string, forced bool) wireObject {
	schema := wireObject{"type": "object", "properties": wireObject{"city": wireObject{"type": "string"}}, "required": []string{"city"}, "additionalProperties": false}
	var tools []wireObject
	for _, name := range names {
		description := "Look up current weather for a city."
		if name == "local_time" {
			description = "Look up the current local time for a city."
		}
		tool := wireObject{"name": name, "description": description, "parameters": schema}
		switch path {
		case chatRoute:
			tool = wireObject{"type": "function", "function": tool}
		case responsesRoute:
			tool["type"] = "function"
		case messagesRoute:
			tool = wireObject{"name": name, "description": description, "input_schema": schema}
		}
		tools = append(tools, tool)
	}
	body := wireObject{"model": p.model.ID, "temperature": 0, "tools": tools, "tool_choice": "auto"}
	if path == responsesRoute {
		body["input"], body["max_output_tokens"], body["store"] = turns, p.tokens, false
	} else {
		body["messages"], body["max_tokens"] = turns, p.tokens
	}
	if path == messagesRoute {
		body["tool_choice"] = wireObject{"type": "auto"}
	}
	if forced {
		switch path {
		case messagesRoute:
			body["tool_choice"] = wireObject{"type": "tool", "name": names[0]}
		case chatRoute:
			body["tool_choice"] = wireObject{"type": "function", "function": wireObject{"name": names[0]}}
		case responsesRoute:
			body["tool_choice"] = wireObject{"type": "function", "name": names[0]}
		}
	}
	return body
}

// Read the distinct output shapes without treating prose as a tool call.
// OpenAI arguments must be JSON encoded inside a string, Anthropic input an object.
type probeAnswer struct {
	Model, Role, Status string
	Stop                string `json:"stop_reason"`
	Choices             []struct {
		Finish  string `json:"finish_reason"`
		Message struct {
			Role, Content string
			Calls         []struct {
				ID, Type string
				Function struct{ Name, Arguments string }
			} `json:"tool_calls"`
		}
	}
	Content []struct {
		Type, ID, Name, Text string
		Input                json.RawMessage
	}
	Output []struct {
		Type, Role, Name, Arguments, Status string
		CallID                              string `json:"call_id"`
		Content                             []struct{ Type, Text string }
	}
}

type probeCall struct{ id, name, args string }

func (a probeAnswer) read(path string, final bool) (calls []probeCall, text string, complete bool) {
	switch path {
	case chatRoute:
		if len(a.Choices) != 1 {
			return nil, "", false
		}
		choice := a.Choices[0]
		if choice.Message.Role != "assistant" {
			return nil, "", false
		}
		for _, c := range choice.Message.Calls {
			if c.Type != "function" {
				return nil, "", false
			}
			calls = append(calls, probeCall{c.ID, c.Function.Name, c.Function.Arguments})
		}
		text = choice.Message.Content
		complete = final && choice.Finish == "stop" || !final && choice.Finish == "tool_calls"
	case messagesRoute:
		if a.Role != "assistant" {
			return nil, "", false
		}
		for _, block := range a.Content {
			switch block.Type {
			case "tool_use":
				calls = append(calls, probeCall{block.ID, block.Name, string(block.Input)})
			case "text":
				text += block.Text
			case "thinking":
			default:
				return nil, "", false
			}
		}
		complete = final && a.Stop == "end_turn" || !final && a.Stop == "tool_use"
	case responsesRoute:
		for _, item := range a.Output {
			if item.Status != "" && item.Status != "completed" {
				return nil, "", false
			}
			switch item.Type {
			case "function_call":
				calls = append(calls, probeCall{item.CallID, item.Name, item.Arguments})
			case "message":
				if item.Role != "assistant" {
					return nil, "", false
				}
				for _, part := range item.Content {
					if part.Type != "output_text" {
						return nil, "", false
					}
					text += part.Text
				}
			case "reasoning":
			default:
				return nil, "", false
			}
		}
		complete = a.Status == "completed"
	}
	return calls, text, complete
}

func (c probeCall) replay(path, result string) []any {
	switch path {
	case messagesRoute:
		call := wireObject{"type": "tool_use", "id": c.id, "name": c.name, "input": json.RawMessage(c.args)}
		reply := wireObject{"type": "tool_result", "tool_use_id": c.id, "content": result}
		return []any{wireObject{"role": "assistant", "content": []any{call}}, wireObject{"role": "user", "content": []any{reply}}}
	case responsesRoute:
		return []any{wireObject{"type": "function_call", "call_id": c.id, "name": c.name, "arguments": c.args}, wireObject{"type": "function_call_output", "call_id": c.id, "output": result}}
	default:
		call := wireObject{"type": "function", "id": c.id, "function": wireObject{"name": c.name, "arguments": c.args}}
		return []any{wireObject{"role": "assistant", "tool_calls": []any{call}}, wireObject{"role": "tool", "tool_call_id": c.id, "content": result}}
	}
}
