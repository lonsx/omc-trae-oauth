package main

import (
	"encoding/json"
	"strings"
	"testing"
)

func runSplitChunks(s *textSplitter, input string, chunkSize int) splitResult {
	var all splitResult
	if chunkSize <= 0 {
		chunkSize = len(input)
	}
	if chunkSize == 0 {
		return s.flush()
	}
	for i := 0; i < len(input); i += chunkSize {
		end := i + chunkSize
		if end > len(input) {
			end = len(input)
		}
		r := s.feed(input[i:end])
		all.Text += r.Text
		all.Reasoning += r.Reasoning
		all.Calls = append(all.Calls, r.Calls...)
		if s.broken {
			all.Err = s.brokenText
			return all
		}
	}
	f := s.flush()
	all.Text += f.Text
	all.Reasoning += f.Reasoning
	all.Calls = append(all.Calls, f.Calls...)
	if s.broken {
		all.Err = s.brokenText
	}
	return all
}

func TestSplitterDeepSeekDSMLVariants(t *testing.T) {
	readTool := chatTool{Function: chatFunction{
		Name:       "Read",
		Parameters: json.RawMessage(`{"type":"object","properties":{"file_path":{"type":"string"},"limit":{"type":"integer"}}}`),
	}}
	fixtures := []struct {
		name     string
		input    string
		wantText string
		wantName string
		wantArgs string
	}{
		{
			name:     "full-width double bar from issue report",
			input:    "<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke name=\"Read\">\n<｜｜DSML｜｜ parameter name=\"file_path\" string=\"true\">/etc/hostname</｜｜DSML｜｜ parameter>\n</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>",
			wantText: "",
			wantName: "Read",
			wantArgs: `{"file_path":"/etc/hostname"}`,
		},
		{
			name:     "full-width single bar with prose prefix",
			input:    "我来读取文件。\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"Read\">\n<｜DSML｜parameter name=\"file_path\" string=\"true\">/etc/hosts</｜DSML｜parameter>\n<｜DSML｜parameter name=\"limit\">42</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
			wantText: "我来读取文件。\n",
			wantName: "Read",
			wantArgs: `{"file_path":"/etc/hosts","limit":42}`,
		},
		{
			name:     "ASCII bar variant",
			input:    "<|DSML|calls><|DSML|invoke name=\"Read\"><|DSML|parameter name=\"file_path\">12345</|DSML|parameter></|DSML|invoke></|DSML|calls>",
			wantText: "",
			wantName: "Read",
			wantArgs: `{"file_path":"12345"}`,
		},
	}

	for _, tc := range fixtures {
		for _, chunk := range []int{0, 1, 3, 7, 19} {
			s := newTextSplitter([]chatTool{readTool})
			got := runSplitChunks(s, tc.input, chunk)
			if got.Err != "" {
				t.Fatalf("%s chunk=%d unexpected err: %s", tc.name, chunk, got.Err)
			}
			if got.Text != tc.wantText {
				t.Fatalf("%s chunk=%d text=%q want %q", tc.name, chunk, got.Text, tc.wantText)
			}
			if len(got.Calls) != 1 || got.Calls[0].Name != tc.wantName || got.Calls[0].Args != tc.wantArgs {
				t.Fatalf("%s chunk=%d calls=%#v want %s %s", tc.name, chunk, got.Calls, tc.wantName, tc.wantArgs)
			}
		}
	}
}

func TestSplitterDSMLOrphanCutShortAndQuoted(t *testing.T) {
	readTool := chatTool{Function: chatFunction{Name: "Read"}}

	for _, chunk := range []int{0, 2, 5} {
		s := newTextSplitter([]chatTool{readTool})
		got := runSplitChunks(s, "Hello</｜｜DSML｜｜ invoke></｜｜DSML｜｜ calls>", chunk)
		if got.Err != "" || got.Text != "Hello" || len(got.Calls) != 0 {
			t.Fatalf("orphan chunk=%d got=%#v", chunk, got)
		}
	}

	for _, chunk := range []int{0, 4} {
		s := newTextSplitter([]chatTool{readTool})
		got := runSplitChunks(s, "<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke name=\"Read\">\n<｜｜DSML｜｜ parameter name=\"file_path\">/etc/host", chunk)
		if got.Err == "" || !strings.Contains(got.Err, "cut short") {
			t.Fatalf("cut-short chunk=%d got=%#v", chunk, got)
		}
	}

	s := newTextSplitter([]chatTool{{Function: chatFunction{Name: "get_weather"}}})
	got := runSplitChunks(s, "<｜｜DSML｜｜ invoke name=\"Read\"><｜｜DSML｜｜ parameter name=\"file_path\">/etc/hostname</｜｜DSML｜｜ parameter></｜｜DSML｜｜ invoke>", 0)
	if got.Err == "" || !strings.Contains(got.Err, "did not declare") {
		t.Fatalf("undeclared got=%#v", got)
	}

	s = newTextSplitter(nil)
	got = runSplitChunks(s, "<｜｜DSML｜｜ calls><｜｜DSML｜｜ invoke name=\"Read\"><｜｜DSML｜｜ parameter name=\"file_path\">/etc/hostname</｜｜DSML｜｜ parameter></｜｜DSML｜｜ invoke></｜｜DSML｜｜ calls>", 0)
	if got.Err == "" || !strings.Contains(got.Err, "no tools") {
		t.Fatalf("no-tools got=%#v", got)
	}

	sample := "<｜DSML｜invoke name=\"Read\"><｜DSML｜parameter name=\"file_path\">/a</｜DSML｜parameter></｜DSML｜invoke>"
	quotedCases := []string{
		"Example:\n```xml\n" + sample + "\n```\nEnd.",
		"Example:\n~~~\n" + sample + "\n~~~\nEnd.",
		"Use `" + sample + "` here.",
		"Quote:\n> " + sample + "\nEnd.",
	}
	for _, qc := range quotedCases {
		for _, chunk := range []int{0, 5} {
			s := newTextSplitter([]chatTool{readTool})
			got := runSplitChunks(s, qc, chunk)
			if got.Err != "" || len(got.Calls) != 0 || got.Text != qc {
				t.Fatalf("quoted chunk=%d got=%#v want text=%q", chunk, got, qc)
			}
		}
	}
}

func TestSplitterXMLSeedAndKimiVariants(t *testing.T) {
	tools := []chatTool{
		{Function: chatFunction{Name: "LS"}},
		{Function: chatFunction{Name: "Grep"}},
		{Function: chatFunction{Name: "Read"}},
	}

	dupXML := "我来搜索代码库。\n\n<tool_calls>\n<tool_calls>\n<invoke name=\"LS\">\n<parameter name=\"path\">.</parameter>\n</invoke>\n<invoke name=\"Grep\">\n<parameter name=\"pattern\">TODO</parameter>\n<parameter name=\"-n\">true</parameter>\n</invoke>\n</tool_calls>"
	for _, chunk := range []int{0, 3, 11} {
		s := newTextSplitter(tools)
		got := runSplitChunks(s, dupXML, chunk)
		if got.Err != "" {
			t.Fatalf("dupXML chunk=%d err=%s", chunk, got.Err)
		}
		if got.Text != "我来搜索代码库。\n\n" {
			t.Fatalf("dupXML chunk=%d text=%q", chunk, got.Text)
		}
		if len(got.Calls) != 2 || got.Calls[0].Name != "LS" || got.Calls[1].Name != "Grep" {
			t.Fatalf("dupXML chunk=%d calls=%#v", chunk, got.Calls)
		}
		if got.Calls[1].Args != `{"-n":true,"pattern":"TODO"}` {
			t.Fatalf("dupXML chunk=%d grep args=%s", chunk, got.Calls[1].Args)
		}
	}

	s := newTextSplitter([]chatTool{{Function: chatFunction{Name: "get_weather"}}})
	got := runSplitChunks(s, dupXML, 0)
	if got.Err == "" || !strings.Contains(got.Err, "did not declare") {
		t.Fatalf("dupXML undeclared got=%#v", got)
	}

	anth := "<function_calls><invoke name=\"Read\"><parameter name=\"file_path\">/etc/hostname</parameter></invoke></function_calls>"
	s = newTextSplitter(tools)
	got = runSplitChunks(s, anth, 4)
	if got.Err != "" || len(got.Calls) != 1 || got.Calls[0].Name != "Read" {
		t.Fatalf("anthropic got=%#v", got)
	}
	anthUndecl := "<function_calls><invoke name=\"Nope\"><parameter name=\"x\">1</parameter></invoke></function_calls>"
	s = newTextSplitter(tools)
	got = runSplitChunks(s, anthUndecl, 4)
	if got.Err != "" || len(got.Calls) != 0 || got.Text != anthUndecl {
		t.Fatalf("anthropic prose got=%#v", got)
	}

	qwen := "<function=Read><parameter=file_path>/etc/hosts</parameter></function>"
	s = newTextSplitter(tools)
	got = runSplitChunks(s, qwen, 3)
	if got.Err != "" || len(got.Calls) != 1 || got.Calls[0].Name != "Read" || got.Calls[0].Args != `{"file_path":"/etc/hosts"}` {
		t.Fatalf("qwen got=%#v", got)
	}

	seed := "<seed:tool_call><function name=\"Read\"><parameter name=\"file_path\">/etc/hostname</parameter></function></seed:tool_call>"
	s = newTextSplitter(tools)
	got = runSplitChunks(s, seed, 5)
	if got.Err != "" || len(got.Calls) != 1 || got.Calls[0].Name != "Read" || got.Calls[0].Args != `{"file_path":"/etc/hostname"}` {
		t.Fatalf("seed got=%#v", got)
	}

	kimi := `<|open|>tools<|sep|>{"name":"Read","arguments":{"file_path":"/etc/hostname"}}<|close|>`
	s = newTextSplitter(tools)
	got = runSplitChunks(s, kimi, 4)
	if got.Err != "" || len(got.Calls) != 1 || got.Calls[0].Name != "Read" || got.Calls[0].Args != `{"file_path":"/etc/hostname"}` {
		t.Fatalf("kimi got=%#v", got)
	}
}

func TestV5FunctionsPrefersSoloAgentWhenToolsPresent(t *testing.T) {
	withTools := requestPlan{
		Model: traeModel{Function: "chat_v3"},
		Chat:  chatRequest{Tools: []chatTool{{Function: chatFunction{Name: "get_weather"}}}},
	}
	fns := withTools.v5Functions()
	if len(fns) < 2 || fns[0] != "solo_agent" || fns[1] != "chat_v3" {
		t.Fatalf("withTools v5Functions = %#v", fns)
	}

	withoutTools := requestPlan{
		Model: traeModel{Function: "chat_v3"},
	}
	fns = withoutTools.v5Functions()
	if len(fns) < 2 || fns[0] != "chat_v3" || fns[1] != "solo_agent" {
		t.Fatalf("withoutTools v5Functions = %#v", fns)
	}
}

func TestV5RoundHandlesDSMLCallsAndToolSearch(t *testing.T) {
	c := testCNCredential15("u1")
	spec := mustSite(t, siteTraeCN)
	chat := chatRequest{
		Messages: []chatMessage{{Role: "user", Content: json.RawMessage(`"read host"`)}},
		Tools:    []chatTool{{Function: chatFunction{Name: "Read"}}},
	}
	req, err := buildV5Request(chat, c, spec, traeModel{ID: "deepseek-v4.1-flash-1214"}, "solo_agent", false, nil)
	if err != nil {
		t.Fatal(err)
	}

	r := newV5Round(req)
	r.feed([]byte("event: output_text_delta\ndata: {\"delta\":\"<｜｜DSML｜｜ calls><｜｜DSML｜｜ invoke name=\\\"Read\\\"><｜｜DSML｜｜ parameter name=\\\"file_path\\\" string=\\\"true\\\">/etc/hostname</｜｜DSML｜｜ parameter></｜｜DSML｜｜ invoke></｜｜DSML｜｜ calls>\"}\n\n"))
	r.feed([]byte("event: request_completion\ndata: {\"finish_reason\":\"stop\",\"status\":\"completed\"}\n\n"))
	out := r.complete(nil)
	if out.Failure != nil {
		t.Fatalf("unexpected failure: %#v", out.Failure)
	}
	if !out.Finished || out.FinishLabel != "tool_calls" {
		t.Fatalf("outcome = %#v", out)
	}
	foundCall := false
	for _, e := range out.Events {
		if e.Call != nil && e.Call.Name == "Read" && e.Call.Args == `{"file_path":"/etc/hostname"}` {
			foundCall = true
		}
		if e.Text != "" {
			t.Fatalf("leaked text: %q", e.Text)
		}
	}
	if !foundCall {
		t.Fatalf("missing Read call in events: %#v", out.Events)
	}

	req.Context = "ctx_123"
	r2 := newV5Round(req)
	r2.feed([]byte("event: output_text_delta\ndata: {\"delta\":\"<｜｜DSML｜｜ invoke name=\\\"ToolSearch\\\"><｜｜DSML｜｜ parameter name=\\\"query\\\" string=\\\"true\\\">Read</｜｜DSML｜｜ parameter></｜｜DSML｜｜ invoke>\"}\n\n"))
	r2.feed([]byte("event: request_completion\ndata: {\"finish_reason\":\"stop\",\"status\":\"completed\"}\n\n"))
	out2 := r2.complete(nil)
	if out2.Failure != nil || out2.NextHTTP == nil {
		t.Fatalf("expected ToolSearch continuation, got %#v", out2)
	}
}

func TestV5MergeArgsArrayDeltas(t *testing.T) {
	got := mergeV5Args([]string{
		`{"items":["a"]}`,
		`{"items":["b","c"]}`,
	})
	raw, _ := json.Marshal(got["items"])
	if string(raw) != `["a","b","c"]` {
		t.Fatalf("incremental items = %s", raw)
	}

	got2 := mergeV5Args([]string{
		`{"items":["a"]}`,
		`{"items":["a","b"]}`,
	})
	raw2, _ := json.Marshal(got2["items"])
	if string(raw2) != `["a","b"]` {
		t.Fatalf("cumulative items = %s", raw2)
	}
}

func TestSplitterHyphenatedToolCalls(t *testing.T) {
	input := "I'll try to read that file for you.\n\n<tool-calls>\n<invoke name=\"Read\">\n<parameter name=\"file_path\">/etc/hostname</parameter>\n</invoke>\n</tool-calls>"
	for _, chunk := range []int{0, 3, 9} {
		s := newTextSplitter([]chatTool{{Function: chatFunction{Name: "Read"}}})
		got := runSplitChunks(s, input, chunk)
		if got.Err != "" || len(got.Calls) != 1 || got.Calls[0].Name != "Read" || got.Calls[0].Args != `{"file_path":"/etc/hostname"}` {
			t.Fatalf("dash chunk=%d got=%#v", chunk, got)
		}
	}
	s := newTextSplitter(nil)
	got := runSplitChunks(s, input, 0)
	if got.Err == "" || !strings.Contains(got.Err, "no tools") {
		t.Fatalf("dash no-tools got=%#v", got)
	}
}
