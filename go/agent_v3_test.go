package main

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

func TestAgentV3ToolPaddingAndDispatchLabeling(t *testing.T) {
	// Zero declared tools -> still padded to 16 placeholder slots.
	mcpList, mcpNames, avail := buildAgentV3Tools(nil)
	if len(avail) != 16 {
		t.Fatalf("avail len = %d, want 16", len(avail))
	}
	names := mcpNames["client"].([]string)
	if len(names) != 16 || names[0] != agentV3Slot+"0" || avail[0] != "client_"+agentV3Slot+"0" {
		t.Fatalf("names/avail = %#v / %#v", names[:2], avail[:2])
	}
	tools := mcpList[0]["tools"].([]map[string]any)
	if tools[0]["full_label"] != "client_"+agentV3Slot+"0" {
		t.Fatalf("slot full_label = %v", tools[0]["full_label"])
	}

	// One declared tool colliding with Agent -> client_Agent label, padded to 16.
	offered := []chatTool{{Function: chatFunction{Name: "Agent"}}, {Function: chatFunction{Name: "get_weather"}}}
	mcpList, _, avail = buildAgentV3Tools(offered)
	if len(avail) != 16 {
		t.Fatalf("avail len = %d, want 16", len(avail))
	}
	tools = mcpList[0]["tools"].([]map[string]any)
	if tools[0]["full_label"] != "client_Agent" || tools[1]["full_label"] != "get_weather" {
		t.Fatalf("labels = %v, %v", tools[0]["full_label"], tools[1]["full_label"])
	}
}

func TestAgentV3LongInputKeepsFullVariablesInput(t *testing.T) {
	c := testCNCredential15("u1")
	spec := mustSite(t, siteTraeCN)
	huge := strings.Repeat("中", 90000) + "TAIL_MARKER"
	chat := chatRequest{
		Messages: []chatMessage{
			{Role: "system", Content: json.RawMessage(`"SYS_RULES"`)},
			{Role: "user", Content: json.RawMessage(`"` + huge + `"`)},
		},
	}
	req, ok, err := buildAgentV3Request(chat, c, spec, traeModel{ID: "DeepSeek-V4-Pro-max"}, "sess-1", false, nil)
	if err != nil || !ok {
		t.Fatalf("buildAgentV3Request ok=%v err=%v", ok, err)
	}
	plain, err := unsealV5(string(req.HTTP.Body), req.HTTP.Headers.Get("X-Request-Pin"), req.HTTP.Headers.Get("X-Requested-At"))
	if err != nil {
		t.Fatal(err)
	}
	var body map[string]any
	if err := json.Unmarshal(plain, &body); err != nil {
		t.Fatal(err)
	}
	if body["model_name"] != "DeepSeek-V4-Pro" || body["config_name"] != "DeepSeek-V4-Pro" {
		t.Fatalf("model_name=%v config_name=%v", body["model_name"], body["config_name"])
	}
	uiRaw, _ := json.Marshal(body["user_input"])
	if len(uiRaw) > agentV3InputMax {
		t.Fatalf("user_input too large: %d > %d", len(uiRaw), agentV3InputMax)
	}
	varsStr := body["render_context"].(map[string]any)["variables"].(string)
	var vars map[string]any
	_ = json.Unmarshal([]byte(varsStr), &vars)
	fullIn := vars["input"].(string)
	if !strings.Contains(fullIn, "SYS_RULES") || !strings.HasSuffix(fullIn, "TAIL_MARKER") || len(fullIn) < 200000 {
		t.Fatalf("variables.input lost content: len=%d", len(fullIn))
	}
	if !strings.HasSuffix(vars["raw_input"].(string), "TAIL_MARKER") {
		t.Fatalf("raw_input missing tail")
	}
}

func TestAgentV3DecoderRunMCPPlaceholderAndDiscoveryFilter(t *testing.T) {
	spec := mustSite(t, siteTraeCN)
	offered := []chatTool{{Function: chatFunction{Name: "get_weather"}}}
	d := newAgentV3Decoder(spec, offered)

	sse := strings.Join([]string{
		"event: history\ndata: {\"history_data\":{\"messages\":{\"raw_messages\":[{\"role\":\"user\"}]}}}\n\n",
		"event: thought\ndata: {\"thought\":\"internal search\",\"reasoning_content\":\"hidden\"}\n\n",
		"event: history\ndata: {\"history_data\":{\"messages\":{\"raw_messages\":[{\"role\":\"assistant\",\"tool_calls\":[{\"function_call\":{\"name\":\"ToolSearch\"}}]}]}}}\n\n",
		"event: thought\ndata: {\"thought\":\"sub\",\"parent_agent_run_id\":\"sub_1\"}\n\n",
		"event: tool_call\ndata: {\"toolcall_id\":\"c_cloud\",\"tool_name\":\"WebSearch\",\"require_local_execution\":false,\"args\":{}}\n\n",
		"event: tool_call\ndata: {\"toolcall_id\":\"c_slot\",\"tool_name\":\"client_" + agentV3Slot + "2\",\"args\":{}}\n\n",
		"event: tool_call\ndata: {\"toolcall_id\":\"c_real\",\"tool_name\":\"run_mcp\",\"args\":{\"server_name\":\"client\",\"tool_name\":\"get_weather\",\"args\":{\"city\":\"北京\"}}}\n\n",
		"event: token_usage\ndata: {\"prompt_tokens\":100,\"completion_tokens\":20,\"total_tokens\":120}\n\n",
		"event: token_usage\ndata: {\"prompt_tokens\":130,\"completion_tokens\":15,\"total_tokens\":145}\n\n",
		"event: turn_completion\ndata: {\"finish_reason\":\"tool_use\",\"task_completion\":true}\n\n",
	}, "")

	events := append(d.feed([]byte(sse)), d.flush()...)
	var text, reasoning, stop string
	var calls []traeCall
	var usage *openAIUsage
	for _, e := range events {
		if e.Err != nil {
			t.Fatalf("unexpected err: %#v", e.Err)
		}
		text += e.Text
		reasoning += e.Reasoning
		if e.Call != nil {
			calls = append(calls, *e.Call)
		}
		if e.Stop != "" {
			stop = e.Stop
			usage = e.Usage
		}
	}
	if text != "" || reasoning != "" {
		t.Fatalf("internal thoughts leaked: text=%q reasoning=%q", text, reasoning)
	}
	if len(calls) != 1 || calls[0].Name != "get_weather" || calls[0].Args != `{"city":"北京"}` || stop != "tool_calls" {
		t.Fatalf("calls=%#v stop=%q", calls, stop)
	}
	if usage == nil || usage.PromptTokens != 100 || usage.CompletionTokens != 35 || usage.TotalTokens != 135 {
		t.Fatalf("usage=%#v", usage)
	}

	// Only placeholder called -> dropped and finish_reason becomes "stop".
	d2 := newAgentV3Decoder(spec, nil)
	sse2 := "event: thought\ndata: {\"thought\":\"hi\"}\n\n" +
		"event: tool_call\ndata: {\"toolcall_id\":\"c1\",\"tool_name\":\"" + agentV3Slot + "0\",\"args\":{}}\n\n" +
		"event: turn_completion\ndata: {\"finish_reason\":\"tool_use\"}\n\n"
	ev2 := append(d2.feed([]byte(sse2)), d2.flush()...)
	stop2 := ""
	for _, e := range ev2 {
		if e.Call != nil {
			t.Fatalf("placeholder call leaked: %#v", e.Call)
		}
		if e.Stop != "" {
			stop2 = e.Stop
		}
	}
	if stop2 != "stop" {
		t.Fatalf("stop2=%q, want stop", stop2)
	}
}

func TestExecuteFallsBackFromV54011ToAgentV3AndRemembersPreference(t *testing.T) {
	resetAgentV3Cache()
	resetV5Caches()
	t.Cleanup(func() { resetAgentV3Cache(); resetV5Caches() })

	var paths []string
	sender := &fakeSender{reply: func(req pluginapi.HTTPRequest) (pluginapi.HTTPResponse, error) {
		if strings.Contains(req.URL, "/api/agent/") {
			paths = append(paths, req.URL)
		}
		if strings.Contains(req.URL, v5Path) {
			return pluginapi.HTTPResponse{
				StatusCode: http.StatusForbidden,
				Body:       []byte(`{"code":4011,"message":"access_rejected [U002]"}`),
			}, nil
		}
		if strings.Contains(req.URL, agentV3Path) {
			return pluginapi.HTTPResponse{
				StatusCode: http.StatusOK,
				Body:       []byte("event: thought\ndata: {\"thought\":\"ok from agent_v3\"}\n\nevent: turn_completion\ndata: {\"finish_reason\":\"stop\",\"task_completion\":true}\n\n"),
			}, nil
		}
		return pluginapi.HTTPResponse{StatusCode: http.StatusNotFound}, nil
	}}

	c := testCNCredential15("u-4011")
	execReq := pluginapi.ExecutorRequest{
		AuthID:      "auth-4011",
		Model:       "DeepSeek-V4-Pro",
		StorageJSON: credentialJSON(c),
		Payload:     []byte(`{"model":"DeepSeek-V4-Pro","messages":[{"role":"user","content":"hi"}]}`),
	}

	// 1st call: v5 returns 4011 -> fallback to agent_v3 -> HTTP 200!
	resp, err := execute(execReq, sender)
	if err != nil {
		t.Fatalf("1st execute err = %v", err)
	}
	if !strings.Contains(string(resp.Payload), "ok from agent_v3") {
		t.Fatalf("1st payload = %s", resp.Payload)
	}
	if len(paths) != 2 || !strings.Contains(paths[0], v5Path) || !strings.Contains(paths[1], agentV3Path) {
		t.Fatalf("1st paths = %#v", paths)
	}

	// 2nd call: goes straight to agent_v3 without hitting v5 again.
	paths = nil
	resp2, err := execute(execReq, sender)
	if err != nil || !strings.Contains(string(resp2.Payload), "ok from agent_v3") {
		t.Fatalf("2nd execute err=%v payload=%s", err, resp2.Payload)
	}
	if len(paths) != 1 || !strings.Contains(paths[0], agentV3Path) {
		t.Fatalf("2nd paths = %#v, want agent_v3 directly", paths)
	}
}
