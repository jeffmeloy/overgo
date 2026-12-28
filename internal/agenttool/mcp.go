package agenttool

import (
	"context"
	"encoding/json"

	"overgo/internal/strictjson"
)

// MCPServer answers stateless JSON-RPC messages. Lookup resolves each call
// afresh so an earlier tools/list never grants authority to execute.
type MCPServer struct {
	Name, Version string
	List          func(context.Context) ([]MCPTool, error)
	Lookup        func(context.Context, string) (MCPCall, error)
}

type MCPCall func(json.RawMessage) (any, error)

// The Model Context Protocol, by which agents call tools: JSON-RPC messages, of which these are answered.
type (
	rpcRequest struct {
		JSONRPC string          `json:"jsonrpc"`
		ID      json.RawMessage `json:"id"`
		Method  string          `json:"method"`
		Params  json.RawMessage `json:"params"`
	}
	rpcAnswer struct {
		JSONRPC string          `json:"jsonrpc"`
		ID      json.RawMessage `json:"id"`
		Result  any             `json:"result,omitzero"`
		Error   *mcpError       `json:"error,omitzero"`
	}
	MCPTool struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		InputSchema map[string]any  `json:"inputSchema"`
		Annotations map[string]bool `json:"annotations"`
	}
	rpcText struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	rpcCalled struct {
		Content []rpcText `json:"content"`
		IsError bool      `json:"isError"`
	}
)

// Codes that JSON-RPC gives its errors.
const (
	rpcNotJSON   = -32700
	rpcNoMethod  = -32601
	rpcBadParams = -32602
)

// RPC answers one message, with nil for a notification.
func (s MCPServer) RPC(ctx context.Context, message []byte) any {
	var asked rpcRequest
	answer := rpcAnswer{JSONRPC: "2.0", ID: json.RawMessage("null")}
	if err := strictjson.DecodeBytes(message, &asked); err != nil {
		code := -32600
		if !json.Valid(message) {
			code = rpcNotJSON
		}
		answer.Error = &mcpError{Code: code, Message: err.Error()}
		return answer
	}
	if asked.JSONRPC != "2.0" || asked.Method == "" ||
		len(asked.ID) != 0 && strictjson.Kind(asked.ID) != strictjson.KindString && strictjson.Kind(asked.ID) != strictjson.KindNumber {
		answer.Error = &mcpError{Code: -32600, Message: "invalid JSON-RPC request"}
		return answer
	}
	if len(asked.ID) == 0 {
		return nil
	}
	answer.ID = asked.ID
	answer.Result, answer.Error = s.rpc(ctx, asked)
	return answer
}

func (s MCPServer) rpc(ctx context.Context, asked rpcRequest) (any, *mcpError) {
	if len(asked.Params) != 0 && strictjson.Kind(asked.Params) != strictjson.KindObject {
		return nil, &mcpError{Code: rpcBadParams, Message: "expected an object for params"}
	}
	switch asked.Method {
	case mcpInitializeMethod:
		var hello mcpInitializeParams
		if err := json.Unmarshal(asked.Params, &hello); err != nil {
			return nil, &mcpError{Code: rpcBadParams, Message: err.Error()}
		}
		if hello.ProtocolVersion == "" {
			return nil, &mcpError{Code: rpcBadParams, Message: "expected protocolVersion"}
		}
		return map[string]any{"protocolVersion": hello.ProtocolVersion, "capabilities": map[string]any{"tools": map[string]any{}},
			"serverInfo": map[string]string{"name": s.Name, "version": s.Version}}, nil
	case "ping":
		return map[string]any{}, nil
	case "tools/list":
		tools, err := s.List(ctx)
		if err != nil {
			return nil, &mcpError{Code: -32603, Message: err.Error()}
		}
		return map[string]any{"tools": tools}, nil
	case mcpToolsCallMethod:
		var call struct {
			mcpRequestParams
			Meta map[string]json.RawMessage `json:"_meta"`
		}
		if err := strictjson.DecodeBytes(asked.Params, &call); err != nil {
			return nil, &mcpError{Code: rpcBadParams, Message: err.Error()}
		}
		if call.Name == "" || len(call.Arguments) != 0 && strictjson.Kind(call.Arguments) != strictjson.KindObject {
			return nil, &mcpError{Code: rpcBadParams, Message: "expected a tool name and object arguments"}
		}
		tool, err := s.Lookup(ctx, call.Name)
		if err != nil {
			return nil, &mcpError{Code: rpcBadParams, Message: err.Error()}
		}
		if len(call.Arguments) == 0 {
			call.Arguments = json.RawMessage("{}")
		}
		answer, err := tool(call.Arguments)
		var said []byte
		if err == nil {
			said, err = json.Marshal(answer)
		}
		if err != nil {
			said = []byte(err.Error())
		}
		return rpcCalled{Content: []rpcText{{Type: "text", Text: string(said)}}, IsError: err != nil}, nil
	}
	return nil, &mcpError{Code: rpcNoMethod, Message: "no method " + asked.Method}
}
