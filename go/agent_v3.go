package main

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginabi"
	"github.com/router-for-me/CLIProxyAPI/v8/sdk/pluginapi"
)

const (
	agentV3Path          = "/api/agent/v3/create_agent_task"
	agentV3ClientVersion = "3.4.38"
	agentV3ClientCode    = "20261124"

	// Trae CN's create_agent_task rejects available_tool_list with fewer than 10
	// entries using 403 4011 access_rejected [U002]. Padding to 16 placeholder slots
	// satisfies the entry gate without exposing executable capabilities.
	agentV3MinTools = 16
	agentV3Slot     = "__trae_client_tool_slot_"

	// create_agent_task rejects user_input JSON > 256 KiB with the same 403 4011.
	// The model reads render_context.variables.input alone, which has no 256 KiB cap.
	agentV3InputMax = 256 * 1024
	agentV3TailRunes = 1000

	// After v5 rejects a credential with 4011, prefer create_agent_task for 1 hour.
	agentV3PreferTTL = time.Hour
)

var (
	agentV3SlotCallRe = regexp.MustCompile(`^(?:client_)?` + regexp.QuoteMeta(agentV3Slot) + `\d+$`)

	agentV3DispatchTools = map[string]bool{
		"ToolSearch":       true,
		"DeferExecuteTool": true,
		"Agent":            true,
		"SendMessage":      true,
		"new_context":      true,
		"run_mcp":          true,
	}
	agentV3OwnTools = map[string]bool{
		"ToolSearch":       true,
		"DeferExecuteTool": true,
		"Agent":            true,
		"SendMessage":      true,
		"new_context":      true,
	}
	agentV3ClientToo = map[string]bool{
		"Agent":       true,
		"SendMessage": true,
	}
	agentV3FinishMap = map[string]string{
		"end_turn":       "stop",
		"tool_use":       "tool_calls",
		"max_tokens":     "length",
		"stop":           "stop",
		"tool_calls":     "tool_calls",
		"length":         "length",
		"content_filter": "content_filter",
	}

	agentV3PreferMu sync.Mutex
	agentV3Prefer   = map[string]time.Time{}
)

func resetAgentV3Cache() {
	agentV3PreferMu.Lock()
	clear(agentV3Prefer)
	agentV3PreferMu.Unlock()
}

func agentV3PreferKey(plan requestPlan) string {
	return firstNonEmpty(plan.Credential.UID, plan.Credential.DeviceID, plan.Session)
}

func isAgentV3Preferred(key string) bool {
	if key == "" {
		return false
	}
	agentV3PreferMu.Lock()
	until, ok := agentV3Prefer[key]
	if ok && time.Now().After(until) {
		delete(agentV3Prefer, key)
		ok = false
	}
	agentV3PreferMu.Unlock()
	return ok
}

func markAgentV3Preferred(key string) {
	if key == "" {
		return
	}
	agentV3PreferMu.Lock()
	agentV3Prefer[key] = time.Now().Add(agentV3PreferTTL)
	agentV3PreferMu.Unlock()
}

func is4011Failure(f *traeFailure) bool {
	if f == nil {
		return false
	}
	if strings.TrimSpace(f.Code) == "4011" {
		return true
	}
	msg := strings.ToLower(f.Message)
	return strings.Contains(msg, "code 4011") || strings.Contains(msg, "access_rejected")
}

func is4011Error(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "code 4011") || strings.Contains(msg, "access_rejected")
}

func agentV3RandomHex(n int) string {
	b := make([]byte, n)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

func agentV3RandomUUID() string {
	b := make([]byte, 16)
	_, _ = rand.Read(b)
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x",
		b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

func agentV3Headers(c credential, spec siteSpec, sealed v5Sealed) http.Header {
	trace := agentV3RandomHex(16)
	span := agentV3RandomHex(8)
	brand := spec.Brand
	if brand == "" {
		brand = "All Series"
	}
	h := http.Header{}
	h.Set("Content-Type", "application/json")
	h.Set("Accept", "text/event-stream")
	h.Set("User-Agent", "TraeClient/TTNet")
	h.Set("Authorization", "Cloud-IDE-JWT "+c.Access)
	h.Set("X-Cloudide-Token", c.Access)
	h.Set("X-Ide-Token", c.Access)
	h.Set("X-Uid", c.UID)
	h.Set("X-App-Id", spec.AppID)
	h.Set("App-Version", agentV3ClientVersion)
	h.Set("X-App-Version", agentV3ClientVersion)
	h.Set("X-Ide-Version", agentV3ClientVersion)
	h.Set("X-Ide-Version-Code", agentV3ClientCode)
	h.Set("X-App-Version-Code", agentV3ClientCode)
	h.Set("X-Ide-Version-Type", "stable")
	h.Set("X-Plugin-Channel", "stable_cn")
	h.Set("Package-Type", "stable_cn")
	h.Set("X-Device-Id", c.DeviceID)
	h.Set("X-Machine-Id", c.MachineID)
	h.Set("X-Device-Type", "windows")
	h.Set("X-Device-Cpu", "Intel")
	h.Set("X-OS-Version", "Windows 11 Pro")
	h.Set("X-Device-Brand", url.QueryEscape(brand))
	h.Set("Request-Traffic-Type", "prod")
	h.Set("X-User-Region", "CN")
	h.Set("X-Harness", "1")
	h.Set("X-Bridge-Transport", "aha")
	h.Set("X-Agent-Host-Type", "0")
	h.Set("X-Lgw-Req-Sdk-Type", "3")
	h.Set("X-Custom-Trace-Id", trace)
	h.Set("Traceparent", fmt.Sprintf("00-%s-%s-01", trace, span))
	h.Set("X-Flow-Traceparent", fmt.Sprintf("04-%s-%s-01", trace, span))
	h.Set("X-Request-Id", "req_"+agentV3RandomUUID())
	h.Set("X-Trae-Request-Id", agentV3RandomUUID())
	h.Set("X-Request-Pin", sealed.Pin)
	h.Set("X-Requested-At", sealed.At)
	h.Set("X-Requested-At-Ms", strconv.FormatInt(time.Now().UnixMilli(), 10))
	return h
}

func agentV3ToolLabel(name string, declared map[string]bool) string {
	label := name
	if agentV3DispatchTools[name] {
		for declared[label] {
			label = "client_" + label
		}
	}
	return label
}

func buildAgentV3Tools(offered []chatTool) (mcpList []map[string]any, mcpNames map[string]any, available []string) {
	declared := make(map[string]bool, len(offered))
	for _, t := range offered {
		declared[t.Function.Name] = true
	}
	tools := make([]map[string]any, 0, max(len(offered), agentV3MinTools))
	names := make([]string, 0, max(len(offered), agentV3MinTools))
	seen := make(map[string]bool, max(len(offered), agentV3MinTools))
	for _, t := range offered {
		n := strings.TrimSpace(t.Function.Name)
		if n == "" || seen[n] {
			continue
		}
		schema := `{"type":"object","properties":{}}`
		if len(t.Function.Parameters) > 0 && string(t.Function.Parameters) != "null" {
			var asStr string
			if json.Unmarshal(t.Function.Parameters, &asStr) == nil {
				schema = asStr
			} else {
				schema = string(t.Function.Parameters)
			}
		}
		tools = append(tools, map[string]any{
			"name":         n,
			"full_label":   agentV3ToolLabel(n, declared),
			"description":  t.Function.Description,
			"input_schema": schema,
		})
		names = append(names, n)
		seen[n] = true
	}
	for slot := 0; len(names) < agentV3MinTools; slot++ {
		n := fmt.Sprintf("%s%d", agentV3Slot, slot)
		if seen[n] {
			continue
		}
		tools = append(tools, map[string]any{
			"name":         n,
			"full_label":   "client_" + n,
			"description":  "预留槽位，仅供协议对齐，不提供任何功能，禁止调用。",
			"input_schema": `{"type":"object","properties":{}}`,
		})
		names = append(names, n)
		seen[n] = true
	}
	available = make([]string, len(names))
	for i, n := range names {
		available[i] = "client_" + n
	}
	mcpList = []map[string]any{{
		"server_name":               "client",
		"defer_loading_server_name": "client",
		"tools":                     tools,
	}}
	mcpNames = map[string]any{"client": names}
	return mcpList, mcpNames, available
}

func agentV3WritableTools(offered []chatTool) []chatTool {
	declared := make(map[string]bool, len(offered))
	for _, t := range offered {
		declared[t.Function.Name] = true
	}
	out := make([]chatTool, 0, len(offered)*2+1)
	out = append(out, offered...)
	for _, t := range offered {
		lbl := agentV3ToolLabel(t.Function.Name, declared)
		if !declared[lbl] {
			cp := t
			cp.Function.Name = lbl
			out = append(out, cp)
		}
	}
	if !declared["run_mcp"] {
		out = append(out, chatTool{Function: chatFunction{Name: "run_mcp"}})
	}
	return out
}

func agentV3Tail(prompt string, maxRunes int) string {
	if utf8.RuneCountInString(prompt) <= maxRunes {
		return prompt
	}
	r := []rune(prompt)
	return string(r[len(r)-maxRunes:])
}

func agentV3ModelName(m traeModel) string {
	if base := strings.TrimSpace(m.Base); base != "" {
		return base
	}
	id := strings.TrimSpace(m.ID)
	if strings.HasSuffix(id, "-max") {
		return strings.TrimSuffix(id, "-max")
	}
	return id
}

func agentV3Variables(c credential, model, prompt, system, rawInput string, now time.Time) map[string]any {
	dateStr, stampStr := beijingClock(now)
	var customPrompt any
	if system != "" {
		customPrompt = system
	}
	return map[string]any{
		"agent_name":                    "Agent",
		"agent_type":                    "solo_agent",
		"is_solo_mode":                  true,
		"is_in_chat_mode":               false,
		"is_in_plan_v2":                 true,
		"finish_tool_name":              "finish",
		"response_can_be_text":          true,
		"native_function_call":          true,
		"is_auto_mode":                  false,
		"powered_by":                    model,
		"date":                          dateStr,
		"current_time":                  stampStr,
		"user_timezone":                 "Asia/Shanghai",
		"workspace_folder":              "",
		"workspace_folders":             "",
		"workspace_rule":                "",
		"global_rule":                   "",
		"left_turns":                    nil,
		"enable_multi_agent_reader":     false,
		"sub_agents":                    nil,
		"parent_agent_instruction":      nil,
		"user_auto_run_prompt":          nil,
		"custom_agent_prompt":           customPrompt,
		"system_type":                   "Windows",
		"locale":                        "zh-cn",
		"language_settings":             "zh-cn",
		"environment_context":           "",
		"os_version":                    "Windows 11 Pro",
		"available_commands":            nil,
		"actived_environments":          "",
		"supported_environments":        "",
		"init_env_enabled":              "true",
		"has_terminal_info":             true,
		"max_terminals_count":           5,
		"available_terminals_count":     0,
		"available_terminals":           "<available_terminal>\nNo available terminals. Running command will automatically create a new terminal.\n</available_terminal>",
		"terminal_shell_type":           "powershell7+",
		"memory_info":                   nil,
		"project_chat_memory_folder":    "",
		"chat_memory_folder":            "",
		"project_id_for_chat_memory":    "",
		"enable_chat_memory_with_history": false,
		"enable_todo_list":              true,
		"empty_todo_list":               true,
		"current_filename":              "",
		"brand":                         "Trae",
		"hash_workspace":                false,
		"hash_code":                     0,
		"hash_file":                     0,
		"hash_folder":                   0,
		"is_command":                    false,
		"identifier":                    "",
		"is_inline_chat":                false,
		"badge_clickable":               true,
		"workspace_path":                "",
		"file_path":                     nil,
		"is_workspace_folder_changed":   false,
		"is_worktree":                   false,
		"home_dir":                      "",
		"unique_user_id":                firstNonEmpty(c.DeviceID, c.UID),
		"workspace_id":                  "",
		"user_data_dir":                 "",
		"skills_dir":                    nil,
		"vm_session_base_dir":           nil,
		"work_dir":                      nil,
		"upload_dir":                    nil,
		"design_libraries_dir":          nil,
		"enable_terminal_tool":          nil,
		"enable_plan_mode":              nil,
		"language":                      "",
		"raw_input":                     rawInput,
		"input":                         prompt,
		"doc_type":                      "",
		"sandbox_mode_enabled":          "true",
		"sandbox_filesystem_config":     "",
		"sandbox_network_config":        nil,
		"ralph_loop_context":            nil,
		"is_scheduled_task":             nil,
	}
}

type agentV3Request struct {
	HTTP    pluginapi.HTTPRequest
	Tools   []chatTool
	Offered []chatTool
	Model   string
	Spec    siteSpec
}

func buildAgentV3Request(chat chatRequest, c credential, spec siteSpec, m traeModel, session string, sees bool, imageIDs map[string]string) (*agentV3Request, bool, error) {
	flat, ok := flattenV5(chat.Messages, sees)
	if !ok {
		return nil, false, nil
	}
	var imgIDList []string
	for _, img := range flat.Images {
		id, found := imageIDs[img.Key]
		if !found || id == "" {
			return nil, false, nil
		}
		imgIDList = append(imgIDList, id)
	}
	offered := offeredTools(chat)
	mcpList, mcpNames, available := buildAgentV3Tools(offered)
	modelName := agentV3ModelName(m)

	prompt := flat.Prompt
	if flat.System != "" {
		prompt = flat.System + "\n\n" + flat.Prompt
	}
	queryOf := func(text string) string {
		parts := make([]any, 0, 1+len(imgIDList))
		parts = append(parts, map[string]any{"type": "text", "data": map[string]any{"content": text}})
		for _, id := range imgIDList {
			parts = append(parts, map[string]any{"type": "image", "data": map[string]any{"image_id": id}})
		}
		raw, _ := json.Marshal(parts)
		return string(raw)
	}
	msgsOf := func(text string) []any {
		msgs := make([]any, 0, 1+len(imgIDList))
		msgs = append(msgs, map[string]any{"type": "text", "text_content": text})
		for _, id := range imgIDList {
			msgs = append(msgs, map[string]any{"type": "image", "image_id": id})
		}
		return msgs
	}
	conv := strings.TrimSpace(session)
	if conv == "" {
		conv = agentV3RandomUUID()
	}
	query := queryOf(prompt)
	userInput := map[string]any{
		"id":       agentV3RandomHex(12),
		"messages": msgsOf(prompt),
		"query":    query,
	}
	rawInput := prompt
	if uiBytes, err := json.Marshal(userInput); err == nil && len(uiBytes) > agentV3InputMax {
		short := agentV3Tail(prompt, agentV3TailRunes)
		shortQuery := queryOf(short)
		userInput["messages"] = msgsOf(short)
		userInput["query"] = shortQuery
		query = shortQuery
		rawInput = short
	}
	now := time.Now()
	varsJSON, err := json.Marshal(agentV3Variables(c, modelName, prompt, flat.System, rawInput, now))
	if err != nil {
		return nil, false, err
	}
	body := map[string]any{
		"agent_id":           nil,
		"tunnel_id":          nil,
		"is_custom_model":    false,
		"provider":           "",
		"conversation_id":    conv,
		"session_id":         agentV3RandomHex(12),
		"user_id":            c.UID,
		"device_id":          c.DeviceID,
		"ide_version":        agentV3ClientVersion,
		"plugin_channel":     "stable_cn",
		"agent_type":         "solo_agent",
		"function":           "solo_agent",
		"config_name":        modelName,
		"model_name":         modelName,
		"config_source":      1,
		"agent_version":      "v3",
		"mode_type":          2,
		"is_solo_mode":       true,
		"session_type":       "side_chat",
		"permission_profile_id": "auto_approval",
		"extra":              map[string]any{"auth_token": c.Access, "user_scope": "marscode"},
		"query":              query,
		"user_input":         userInput,
		"history_id_list":    []any{},
		"missing_history":    nil,
		"available_tool_list": available,
		"mcp_tool_list":      mcpList,
		"mcp_tool_name":      mcpNames,
		"render_context":     map[string]any{"variables": string(varsJSON), "references": map[string]any{}},
		"request_seq":        1,
		"queue_id":           nil,
		"custom_agent_list":  []any{},
		"custom_subagent_info": map[string]any{},
		"extra_config": map[string]any{
			"disable_parallel_agent":               true,
			"enable_todo_list":                     true,
			"enable_core_memory":                   false,
			"enable_ask_user_question_tool_user_config": true,
			"enable_init_command_user_config":      false,
			"enable_chat_memory_user_config":       false,
			"enable_cloud_memory_client_config":    false,
			"disable_exit_plan_mode_tool":          true,
			"visible_session_ids":                  nil,
			"hooks_configured":                     false,
		},
		"skill_list":                       []any{},
		"skill_list_changed":               false,
		"access_type":                      0,
		"is_remote_req":                    false,
		"mcp_folder_base_path":             "",
		"enable_decouple_model_extra_config": true,
		"history_message_limit":            600,
		"raw_rules":                        []any{},
	}
	if effort := v5EffortLevel(chat.ReasoningEffort); effort != "" && strings.TrimSpace(chat.ReasoningEffort) != "" {
		body["reasoning_effort_level"] = effort
	}
	plain, err := json.Marshal(body)
	if err != nil {
		return nil, false, err
	}
	sealed, err := sealV5(plain)
	if err != nil {
		return nil, false, err
	}
	httpReq := pluginapi.HTTPRequest{
		Method:  "POST",
		URL:     c.v5Host(spec) + agentV3Path,
		Headers: agentV3Headers(c, spec, sealed),
		Body:    []byte(sealed.Body),
	}
	return &agentV3Request{
		HTTP:    httpReq,
		Tools:   chat.Tools,
		Offered: offered,
		Model:   modelName,
		Spec:    spec,
	}, true, nil
}

// ---- agent_v3 SSE decoder ---------------------------------------------------

type agentV3CallAcc struct {
	id     string
	name   string
	pieces []string
}

type agentV3PendingFrame struct {
	event string
	data  map[string]any
}

type agentV3Decoder struct {
	spec       siteSpec
	tools      []chatTool
	offered    []chatTool
	declared   map[string]bool
	dec        sseDecoder
	split      *textSplitter
	calls      map[string]*agentV3CallAcc
	callOrder  []string
	textCalls  []traeCall
	counts     []openAIUsage
	finish     string
	done       bool
	closed     bool
	sawText    bool
	completed  *bool
	pending    []agentV3PendingFrame
	hold       bool
	holdShown  int
	holdChars  int
	holdStart  time.Time
}

func newAgentV3Decoder(spec siteSpec, offered []chatTool) *agentV3Decoder {
	declared := make(map[string]bool, len(offered))
	for _, t := range offered {
		if n := strings.TrimSpace(t.Function.Name); n != "" {
			declared[n] = true
		}
	}
	var split *textSplitter
	if len(offered) > 0 {
		split = newV5TextSplitter(agentV3WritableTools(offered))
	}
	return &agentV3Decoder{
		spec:     spec,
		tools:    offered,
		offered:  offered,
		declared: declared,
		split:    split,
		calls:    map[string]*agentV3CallAcc{},
	}
}

func (d *agentV3Decoder) feed(chunk []byte) []traeEvent {
	var out []traeEvent
	for _, f := range d.dec.feed(chunk) {
		out = append(out, d.handleFrame(f)...)
	}
	return out
}

func (d *agentV3Decoder) flushPending() []traeEvent {
	if len(d.pending) == 0 {
		return nil
	}
	items := d.pending
	d.pending = nil
	var out []traeEvent
	for _, p := range items {
		out = append(out, d.processFrame(p.event, p.data)...)
	}
	return out
}

func agentV3HistoryStep(data map[string]any) (role string, names []string) {
	h, ok := data["history_data"]
	if !ok {
		return "", nil
	}
	var hMap map[string]any
	switch v := h.(type) {
	case string:
		_ = json.Unmarshal([]byte(v), &hMap)
	case map[string]any:
		hMap = v
	}
	if hMap == nil {
		return "", nil
	}
	var mMap map[string]any
	switch v := hMap["messages"].(type) {
	case string:
		_ = json.Unmarshal([]byte(v), &mMap)
	case map[string]any:
		mMap = v
	}
	if mMap == nil {
		return "", nil
	}
	rawMsgs, ok := mMap["raw_messages"].([]any)
	if !ok || len(rawMsgs) == 0 {
		return "", nil
	}
	msg, ok := rawMsgs[0].(map[string]any)
	if !ok {
		return "", nil
	}
	role = rawString(msg["role"])
	if calls, ok := msg["tool_calls"].([]any); ok {
		for _, item := range calls {
			cm, ok := item.(map[string]any)
			if !ok {
				continue
			}
			if fc, ok := cm["function_call"].(map[string]any); ok {
				names = append(names, rawString(fc["name"]))
			}
		}
	}
	return role, names
}

func (d *agentV3Decoder) handleFrame(frame sseFrame) []traeEvent {
	if d.closed || d.done {
		return nil
	}
	raw := strings.TrimSpace(frame.Data)
	if raw == "" {
		return nil
	}
	if raw == "[DONE]" {
		d.done = true
		return nil
	}
	var data map[string]any
	if json.Unmarshal([]byte(raw), &data) != nil {
		return nil
	}
	ev := eventName(frame.Event)
	if ev == "" {
		ev = eventName(firstNonEmpty(rawString(data["event"]), rawString(data["type"])))
	}
	hasTools := len(d.offered) > 0
	if hasTools && rawString(data["parent_agent_run_id"]) != "" {
		switch ev {
		case "history", "thought", "tool_call", "message", "output":
			return nil
		}
	}
	if hasTools && ev == "history" {
		role, names := agentV3HistoryStep(data)
		if role == "assistant" && len(names) > 0 {
			allSearch := true
			hasDefer := false
			for _, n := range names {
				if n != "ToolSearch" {
					allSearch = false
				}
				if n == "DeferExecuteTool" {
					hasDefer = true
				}
			}
			if allSearch {
				d.pending = nil
			} else if hasDefer {
				kept := make([]agentV3PendingFrame, 0, len(d.pending))
				for _, p := range d.pending {
					if th := stringValue(p.data["thought"]); th != "" {
						kept = append(kept, agentV3PendingFrame{
							event: "thought",
							data:  map[string]any{"thought": th},
						})
					}
				}
				d.pending = kept
			}
		}
		out := d.flushPending()
		d.hold = role == "user" || role == "tool"
		d.holdShown = 0
		d.holdChars = 0
		return out
	}
	if d.hold && ev == "thought" {
		if len(d.pending) == 0 {
			d.holdStart = time.Now()
		}
		d.pending = append(d.pending, agentV3PendingFrame{event: ev, data: data})
		d.holdShown += len(stringValue(data["thought"]))
		d.holdChars += len(stringValue(data["reasoning_content"]))
		if d.holdShown < 160 && d.holdChars < 4096 && len(d.pending) < 1024 && time.Since(d.holdStart) < 2*time.Second {
			return nil
		}
		d.hold = false
		return d.flushPending()
	}
	var out []traeEvent
	if ev == "output" || ev == "message" || ev == "turn_completion" || ev == "done" || ev == "chat_done" {
		d.hold = false
		out = append(out, d.flushPending()...)
	}
	out = append(out, d.processFrame(ev, data)...)
	return out
}

func (d *agentV3Decoder) processFrame(ev string, data map[string]any) []traeEvent {
	if ev == "error" || (ev == "" && (data["code"] != nil || data["error"] != nil) && data["thought"] == nil && data["content"] == nil) {
		code := rawString(data["code"])
		msg := firstNonEmpty(rawString(data["message"]), rawString(data["msg"]))
		if errObj, ok := data["error"].(map[string]any); ok {
			code = firstNonEmpty(code, rawString(errObj["code"]))
			msg = firstNonEmpty(msg, rawString(errObj["message"]))
		}
		d.closed = true
		f := classifyV5Failure(d.spec, code, firstNonEmpty(msg, "Trae's agent task returned an error"), http.StatusBadGateway, nil)
		return []traeEvent{{Err: f}}
	}
	if ev == "thought" || ev == "output" || ev == "message" {
		var out []traeEvent
		if r := stringValue(data["reasoning_content"]); r != "" {
			out = append(out, traeEvent{Reasoning: r})
		}
		t := ""
		if ev == "thought" {
			t = stringValue(data["thought"])
		} else {
			t = firstString(stringValue(data["response"]), stringValue(data["content"]))
		}
		if t != "" {
			if d.split != nil {
				out = append(out, d.captureSplit(d.split.feed(t))...)
			} else {
				d.sawText = true
				out = append(out, traeEvent{Text: t})
			}
		}
		return out
	}
	if ev == "tool_call" {
		if reqLocal, ok := data["require_local_execution"].(bool); ok && !reqLocal {
			return nil
		}
		id := firstNonEmpty(rawString(data["toolcall_id"]), rawString(data["tool_call_id"]), rawString(data["toolCallId"]))
		name := firstNonEmpty(rawString(data["tool_name"]), rawString(data["name"]))
		if id == "" && name == "" {
			return nil
		}
		key := id
		if key == "" {
			key = "name:" + name
		}
		acc := d.calls[key]
		if acc == nil {
			cid := id
			if cid == "" {
				cid = randomCallID()
			}
			acc = &agentV3CallAcc{id: cid, name: name}
			d.calls[key] = acc
			d.callOrder = append(d.callOrder, key)
		}
		if name != "" {
			acc.name = name
		}
		if rawArgs, ok := data["arguments"]; ok && rawArgs != nil {
			d.appendCallArg(acc, rawArgs)
		} else if rawArgs, ok := data["args"]; ok && rawArgs != nil {
			d.appendCallArg(acc, rawArgs)
		}
		return nil
	}
	if ev == "token_usage" {
		var u *openAIUsage
		if usageRaw, ok := data["usage"].(map[string]any); ok {
			u = tokensOf(usageRaw)
		} else {
			u = tokensOf(data)
		}
		if u != nil {
			d.counts = append(d.counts, *u)
		}
		return nil
	}
	if ev == "turn_completion" || ev == "done" || ev == "chat_done" {
		d.done = true
		if tc, ok := data["task_completion"].(bool); ok {
			d.completed = &tc
		}
		rawFinish := strings.ToLower(firstNonEmpty(rawString(data["finish_reason"]), rawString(data["stop_reason"])))
		if mapped, ok := agentV3FinishMap[rawFinish]; ok {
			d.finish = mapped
		}
		return nil
	}
	return nil
}

func (d *agentV3Decoder) appendCallArg(acc *agentV3CallAcc, v any) {
	switch a := v.(type) {
	case string:
		if a != "" {
			acc.pieces = append(acc.pieces, a)
		}
	default:
		if raw, err := json.Marshal(a); err == nil && len(raw) > 0 {
			acc.pieces = append(acc.pieces, string(raw))
		}
	}
}

func (d *agentV3Decoder) captureSplit(found splitResult) []traeEvent {
	var out []traeEvent
	if found.Reasoning != "" {
		out = append(out, traeEvent{Reasoning: found.Reasoning})
	}
	if found.Text != "" {
		d.sawText = true
		out = append(out, traeEvent{Text: found.Text})
	}
	if len(found.Calls) > 0 {
		d.textCalls = append(d.textCalls, found.Calls...)
	}
	if found.Err != "" {
		d.closed = true
		out = append(out, traeEvent{Err: &traeFailure{Status: 502, Message: found.Err}})
	}
	return out
}

func (d *agentV3Decoder) resolveName(name string) string {
	if d.declared[name] {
		return name
	}
	for disp := range agentV3DispatchTools {
		if d.declared[disp] && name == agentV3ToolLabel(disp, d.declared) {
			return disp
		}
	}
	if strings.HasPrefix(name, "client_") {
		trimmed := strings.TrimPrefix(name, "client_")
		if d.declared[trimmed] {
			return trimmed
		}
	}
	return name
}

func (d *agentV3Decoder) unwrapCall(name string, args map[string]any) (string, map[string]any) {
	if args == nil {
		args = map[string]any{}
	}
	if name != "run_mcp" {
		return d.resolveName(name), args
	}
	srv := rawString(args["server_name"])
	if srv != "" && srv != "client" {
		return "", nil
	}
	inner := firstNonEmpty(rawString(args["tool_name"]), rawString(args["name"]))
	if inner == "" {
		return "", nil
	}
	outArgs := map[string]any{}
	rawInner := firstAny(args["args"], args["arguments"])
	switch v := rawInner.(type) {
	case map[string]any:
		outArgs = v
	case string:
		if strings.TrimSpace(v) != "" {
			if json.Unmarshal([]byte(v), &outArgs) != nil || outArgs == nil {
				outArgs = map[string]any{"arguments": v}
			}
		}
	}
	return d.resolveName(inner), outArgs
}

func (d *agentV3Decoder) isSlot(name string) bool {
	return agentV3SlotCallRe.MatchString(name) && !d.declared[name]
}

func (d *agentV3Decoder) turnUsage() *openAIUsage {
	if len(d.counts) == 0 {
		return nil
	}
	var each []openAIUsage
	for i, u := range d.counts {
		if i+1 < len(d.counts) && u.PromptTokens == d.counts[i+1].PromptTokens {
			continue
		}
		each = append(each, u)
	}
	if len(each) == 0 {
		return nil
	}
	if len(each) == 1 {
		cp := each[0]
		return &cp
	}
	out := each[0]
	written, thought := 0, 0
	for _, u := range each {
		written += u.CompletionTokens
		thought += u.ReasoningTokens
	}
	out.CompletionTokens = written
	out.TotalTokens = out.PromptTokens + written
	out.ReasoningTokens = thought
	return &out
}

func (d *agentV3Decoder) flush() []traeEvent {
	var out []traeEvent
	for _, f := range d.dec.flush() {
		out = append(out, d.handleFrame(f)...)
	}
	if d.closed {
		return out
	}
	out = append(out, d.flushPending()...)
	if !d.done {
		d.closed = true
		return append(out, traeEvent{Err: &traeFailure{Status: 502, Message: "Trae's agent task ended before its turn did"}})
	}
	if d.split != nil {
		out = append(out, d.captureSplit(d.split.flush())...)
		if d.closed || d.split.broken {
			return out
		}
	}

	var calls []traeCall
	var bare []traeCall
	push := func(id, name string, args map[string]any, dst *[]traeCall) {
		unwrapped, uArgs := d.unwrapCall(name, args)
		if unwrapped == "" || d.isSlot(unwrapped) {
			return
		}
		if resolved := resolveV5Declared(d.offered, unwrapped, false); resolved != nil {
			unwrapped = resolved.Function.Name
		}
		if uArgs == nil {
			uArgs = map[string]any{}
		}
		rawArgs, _ := json.Marshal(uArgs)
		*dst = append(*dst, traeCall{ID: id, Name: unwrapped, Args: string(rawArgs)})
	}

	for _, key := range d.callOrder {
		c := d.calls[key]
		if c == nil {
			continue
		}
		args := mergeV5Args(c.pieces)
		if !agentV3OwnTools[c.name] {
			push(c.id, c.name, args, &calls)
		} else if agentV3ClientToo[c.name] && len(args) > 0 && d.declared[c.name] {
			push(c.id, c.name, args, &bare)
		}
	}

	for _, tc := range d.textCalls {
		name := tc.Name
		var args map[string]any
		known := strings.TrimSpace(tc.Args) != "" && json.Unmarshal([]byte(tc.Args), &args) == nil && args != nil
		if known && name == "DeferExecuteTool" && !d.declared[name] {
			tn := firstNonEmpty(rawString(args["toolName"]), rawString(args["tool_name"]), rawString(args["name"]))
			if tn != "" {
				name = tn
			}
			inner := map[string]any{}
			if m, ok := args["params"].(map[string]any); ok {
				inner = m
			} else if m, ok := args["arguments"].(map[string]any); ok {
				inner = m
			}
			args = inner
		}
		if (agentV3OwnTools[name] && !d.declared[name]) || d.isSlot(name) {
			continue
		}
		if known {
			push(tc.ID, name, args, &calls)
		} else {
			calls = append(calls, tc)
		}
	}

	if len(calls) == 0 {
		calls = append(calls, bare...)
	}
	if len(calls) == 0 && !d.sawText {
		msg := "Trae's agent task answered nothing"
		if d.completed != nil && !*d.completed {
			msg = "Trae's agent task ended its turn unfinished, with nothing said"
		}
		d.closed = true
		return append(out, traeEvent{Err: &traeFailure{Status: 502, Message: msg}})
	}
	for i := range calls {
		call := calls[i]
		out = append(out, traeEvent{Call: &call})
	}
	stop := d.finish
	if len(calls) == 0 && stop == "tool_calls" {
		stop = "stop"
	}
	if len(calls) > 0 && stop != "length" {
		stop = "tool_calls"
	} else if stop == "" {
		stop = "stop"
	}
	d.closed = true
	return append(out, traeEvent{Stop: stop, Usage: d.turnUsage()})
}

// ---- executor entry points --------------------------------------------------

func executeAgentV3(plan requestPlan, sender httpSender) (pluginapi.ExecutorResponse, bool, error) {
	var imageIDs map[string]string
	if plan.Sees {
		imageIDs = uploadV5Images(sender, plan.Credential, plan.Spec, plan.Chat.Messages)
	}
	a3Req, ok, err := buildAgentV3Request(plan.Chat, plan.Credential, plan.Spec, plan.Model, plan.Session, plan.Sees, imageIDs)
	if err != nil || !ok {
		return pluginapi.ExecutorResponse{}, true, nil
	}
	resp, err := sender.Do(a3Req.HTTP)
	if err != nil {
		return pluginapi.ExecutorResponse{}, false, pluginabi.NewError("transport_error", plan.Spec.Realm+" upstream transport failed", 503)
	}
	if resp.StatusCode == http.StatusNotFound {
		return pluginapi.ExecutorResponse{}, true, nil
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		code, msg := errorOf(resp.Body)
		f := classifyV5Failure(plan.Spec, code, msg, resp.StatusCode, resp.Headers)
		return pluginapi.ExecutorResponse{}, false, decisionError(f)
	}
	if !bytes.Contains(resp.Body, []byte("data:")) {
		code, msg := errorOf(resp.Body)
		f := classifyV5Failure(plan.Spec, code, msg, http.StatusBadGateway, resp.Headers)
		return pluginapi.ExecutorResponse{}, false, decisionError(f)
	}
	dec := newAgentV3Decoder(plan.Spec, a3Req.Offered)
	events := dec.feed(resp.Body)
	events = append(events, dec.flush()...)
	raw, failure := completionFromEvents(plan.ModelName, events)
	if failure != nil {
		return pluginapi.ExecutorResponse{}, false, decisionError(failure)
	}
	return pluginapi.ExecutorResponse{Payload: raw}, false, nil
}

func executeStreamAgentV3(plan requestPlan, callbackID, streamID string, sender httpSender, release func()) (map[string]any, bool, bool, error) {
	var imageIDs map[string]string
	if plan.Sees {
		imageIDs = uploadV5Images(sender, plan.Credential, plan.Spec, plan.Chat.Messages)
	}
	a3Req, ok, err := buildAgentV3Request(plan.Chat, plan.Credential, plan.Spec, plan.Model, plan.Session, plan.Sees, imageIDs)
	if err != nil || !ok {
		return nil, true, false, nil
	}
	response, err := openRawUpstreamStream(a3Req.HTTP, callbackID)
	if err != nil {
		return nil, false, false, pluginabi.NewError("transport_error", plan.Spec.Realm+" upstream stream failed", 503)
	}
	if response.StatusCode == http.StatusNotFound {
		if response.StreamID != "" {
			closeHostStream(response.StreamID)
		}
		return nil, true, false, nil
	}
	if response.StreamID == "" {
		return nil, false, false, pluginabi.NewError("transport_error", plan.Spec.Realm+" upstream stream unavailable", 503)
	}
	contentType := strings.ToLower(response.Headers.Get("Content-Type"))
	if response.StatusCode < 200 || response.StatusCode >= 300 || strings.Contains(contentType, "application/json") {
		raw, readErr := readWholeStream(response.StreamID)
		if readErr != nil {
			return nil, false, false, pluginabi.NewError("transport_error", plan.Spec.Realm+" upstream stream failed", 503)
		}
		code, msg := errorOf(raw)
		status := response.StatusCode
		if status >= 200 && status < 300 {
			status = http.StatusBadGateway
		}
		f := classifyV5Failure(plan.Spec, code, msg, status, response.Headers)
		return nil, false, false, decisionError(f)
	}
	dec := newAgentV3Decoder(plan.Spec, a3Req.Offered)
	var pending []traeEvent
	sourceDone := false
	for attempt := 0; attempt < 64 && len(pending) == 0 && !dec.done && !dec.closed; attempt++ {
		r, readErr := readHostStream(response.StreamID)
		if readErr != nil {
			if len(r.Payload) > 0 {
				pending = append(pending, dec.feed(r.Payload)...)
			}
			if dec.done {
				sourceDone = true
				break
			}
			closeHostStream(response.StreamID)
			return nil, false, false, pluginabi.NewError("transport_error", plan.Spec.Realm+" upstream stream failed", 503)
		}
		pending = append(pending, dec.feed(r.Payload)...)
		if dec.done || r.Done {
			sourceDone = true
			break
		}
	}
	for _, ev := range pending {
		if ev.Err != nil {
			closeHostStream(response.StreamID)
			return nil, false, false, decisionError(ev.Err)
		}
	}
	pump := &agentV3StreamPump{
		sourceID: response.StreamID,
		targetID: streamID,
		dec:      dec,
		answer:   newStreamAnswer(plan.ModelName),
		release:  release,
	}
	go pump.run(pending, sourceDone)
	return map[string]any{"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}, false, true, nil
}

type agentV3StreamPump struct {
	sourceID string
	targetID string
	dec      *agentV3Decoder
	answer   *streamAnswer
	release  func()
}

func (p *agentV3StreamPump) deliver(events []traeEvent) (stop bool) {
	for _, ev := range events {
		if ev.Err != nil {
			closeStreamWithError(p.targetID, ev.Err.Message, decisionError(ev.Err))
			return true
		}
		for _, frame := range p.answer.frames(ev) {
			if err := emitStreamChunk(p.targetID, frame); err != nil {
				return true
			}
		}
	}
	return false
}

func (p *agentV3StreamPump) run(pending []traeEvent, sourceDone bool) {
	defer p.release()
	defer closeHostStream(p.sourceID)
	if p.deliver(pending) {
		return
	}
	for !sourceDone && !p.dec.done && !p.dec.closed {
		r, err := readHostStream(p.sourceID)
		if err != nil {
			if len(r.Payload) > 0 {
				if p.deliver(p.dec.feed(r.Payload)) {
					return
				}
			}
			if p.dec.done {
				break
			}
			closeStreamWithError(p.targetID, "upstream stream failed", pluginabi.NewError("transport_error", "Trae CN upstream stream failed", 503))
			return
		}
		if p.deliver(p.dec.feed(r.Payload)) {
			return
		}
		if r.Done || p.dec.done {
			break
		}
	}
	if p.deliver(p.dec.flush()) {
		return
	}
	if tail := p.answer.done(); len(tail) > 0 {
		_ = emitStreamChunk(p.targetID, tail)
	}
	closeStream(p.targetID, "")
}
