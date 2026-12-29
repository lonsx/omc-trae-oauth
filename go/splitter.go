package main

import (
	"encoding/json"
	"regexp"
	"strings"
)

// splitResult is what a piece of the model's text turned out to be: the text
// the agent sees, the reasoning it wrote into it, and the tool calls it wrote
// as blocks.
type splitResult struct {
	Text      string
	Reasoning string
	Calls     []traeCall
	Err       string
}

const (
	openCall        = "<tool_call>"
	closeCall       = "</tool_call>"
	openCallShort   = "<toolcall>"
	closeShort      = "</toolcall>"
	openCallsWrap   = "<tool_calls>"
	closeCallsWrap  = "</tool_calls>"
	openCallsDash   = "<tool-calls>"
	closeCallsDash  = "</tool-calls>"
	openSeedCall    = "<seed:tool_call>"
	closeSeedCall   = "</seed:tool_call>"
	reasonMarker    = `{"reasoning_content"`
	cutShortText    = "the model's tool call, written as text, was cut short; it is not sent on as the answer"
	unreadable      = "the model's tool call, written as text, can't be read; it is not sent on as the answer"
	noToolsDeclared = "the model tried to call a tool, written as text, but no tools were declared"
)

var (
	// DeepSeek DSML tags with full-width (｜) or ASCII (|) bars, single or repeated.
	dsmlPrefixPattern = `<\s*/?\s*[|｜][\s|｜]*DSML[\s|｜]*`
	dsmlAtRe          = regexp.MustCompile(dsmlPrefixPattern)
	dsmlTagRe         = regexp.MustCompile(`^` + dsmlPrefixPattern + `[^<>]*>`)
	dsmlInvokeRe      = regexp.MustCompile(`^<\s*[|｜][\s|｜]*DSML[\s|｜]*invoke\s+name\s*=\s*(?:"([^"<>]+)"|'([^'<>]+)')\s*>`)
	dsmlInvokeAtRe    = regexp.MustCompile(`<\s*[|｜][\s|｜]*DSML[\s|｜]*invoke\s+name\s*=`)
	dsmlCloseRe       = regexp.MustCompile(`<\s*/\s*[|｜][\s|｜]*DSML[\s|｜]*invoke\s*>`)
	dsmlParamOpenRe   = regexp.MustCompile(`<\s*[|｜][\s|｜]*DSML[\s|｜]*parameter\s+name\s*=\s*(?:"([^"]+)"|'([^']+)')((?:\s+[\w-]+\s*=\s*(?:"[^"]*"|'[^']*'))*)\s*>`)
	dsmlParamCloseRe  = regexp.MustCompile(`<\s*/?\s*[|｜][\s|｜]*DSML[\s|｜]*parameter\s*>`)
	dsmlParamAnyOpen  = regexp.MustCompile(`<\s*[|｜][\s|｜]*DSML[\s|｜]*parameter\b`)
	dsmlStringAttrRe  = regexp.MustCompile(`(?i)\bstring\s*=\s*(?:"true"|'true')`)

	// Kimi tool blocks: <|open|>tools<|sep|>...<|close|> (ASCII or full-width bars).
	kimiOpenAtRe  = regexp.MustCompile(`<[|｜]open[|｜]>\s*tools\s*<[|｜]sep[|｜]>`)
	kimiCloseAtRe = regexp.MustCompile(`<[|｜]close[|｜]>`)

	// Tool call opener supporting optional attributes: <tool_call name="...">
	toolCallOpenRe = regexp.MustCompile(`<tool[_-]?call(?:\s+name\s*=\s*(?:"([^"<>]+)"|'([^'<>]+)'))?\s*>`)

	// XML tool call wrappers and invocations (Anthropic, Qwen, Seed, <tool_calls>).
	xmlAtRe         = regexp.MustCompile(`<(?:antml:)?(?:function_calls>|invoke\s+name\s*=|function=|function\s+name\s*=)|<tool[_-]calls>|<seed:tool_call>`)
	xmlHoldRe       = regexp.MustCompile(`<(?:antml:)?(?:invoke\s[^<>]{0,300}|function=[^<>]{0,300}|function\s+name[^<>]{0,300})$`)
	xmlInvokeOpenRe = regexp.MustCompile(`^<(?:antml:)?invoke\s+name\s*=\s*(?:"([^"<>]+)"|'([^'<>]+)')\s*>`)
	xmlInvokeClose  = regexp.MustCompile(`</(?:antml:)?invoke\s*>`)
	xmlFuncNameOpen = regexp.MustCompile(`^<function\s+name\s*=\s*(?:"([^"<>]+)"|'([^'<>]+)')\s*>`)
	xmlFuncEqOpen   = regexp.MustCompile(`^<function=([^\s<>]+?)\s*>`)
	xmlFuncClose    = regexp.MustCompile(`</function\s*>`)
	xmlNextCallRe   = regexp.MustCompile(`<(?:antml:)?invoke\s+name\s*=|<function=|<function\s+name\s*=`)
	xmlWrapCloseRe  = regexp.MustCompile(`</(?:tool[_-]calls|antml:function_calls|function_calls|seed:tool_call)\s*>`)
	xmlParamOpenRe  = regexp.MustCompile(`<(?:antml:)?parameter(?:\s+name\s*=\s*(?:"([^"]+)"|'([^']+)')((?:\s+[\w-]+\s*=\s*(?:"[^"]*"|'[^']*'))*)|=([^\s<>]+?))\s*>`)
	xmlParamCloseRe = regexp.MustCompile(`</(?:antml:)?parameter\s*>`)
	xmlParamAnyRe   = regexp.MustCompile(`<(?:antml:)?parameter\b`)

	// DeepSeek pipe line right before a call (e.g. <｜tool invokes>) and partial holds.
	pipeTailRe = regexp.MustCompile(`<[|｜][^<>\n]{0,60}>\s*$`)
	pipeHoldRe = regexp.MustCompile(`<[|｜](?:[^<>\n]{0,60}|[^<>\n]{0,60}>\s*)$`)

	// Leftover wrapper/closing tags dropped right after a parsed call (DSML handled in consumeLeftover).
	leftoverSimpleRe = regexp.MustCompile(`^(?:\s+|</tool[_-]?calls?>|</(?:antml:)?(?:function_calls|invoke|function)>|</seed:tool_call>|<[|｜]close[|｜]>)+`)

	// Orphan closing tags for explicit call formats (never legitimate prose).
	orphanCloseRe = regexp.MustCompile(`^(?:</tool[_-]calls>|</seed:tool_call>|<[|｜]close[|｜]>)`)

	// Marks whose prefixes must be held back across stream chunk boundaries.
	holdMarks = []string{
		openCall,
		closeCall,
		openCallShort,
		closeShort,
		openCallsWrap,
		closeCallsWrap,
		openCallsDash,
		closeCallsDash,
		openSeedCall,
		closeSeedCall,
		reasonMarker,
		"<｜DSML｜",
		"<｜｜DSML｜｜",
		"<|DSML|",
		"<||DSML||",
		"</｜DSML｜",
		"</｜｜DSML｜｜",
		"</|DSML|",
		"</||DSML||",
		"<function_calls>",
		"</function_calls>",
		"<antml:function_calls>",
		"</antml:function_calls>",
		"<invoke ",
		"<antml:invoke ",
		"</invoke>",
		"</antml:invoke>",
		"<function=",
		"<function ",
		"</function>",
		"<|open|>",
		"<｜open｜>",
		"<|close|>",
		"<｜close｜>",
	}

	dsmlHoldRe         = regexp.MustCompile(`<\s*/?\s*[|｜][\s|｜DSML]{0,20}$`)
	toolCallAttrHoldRe = regexp.MustCompile(`<tool_?call\s[^<>]{0,200}$`)
	kimiHoldRe         = regexp.MustCompile(`<[|｜]open[|｜]>\s*(?:t(?:o(?:o(?:l(?:s(?:\s*(?:<[|｜](?:s(?:e(?:p)?)?)?)?)?)?)?)?)?)?$`)
)

// textSplitter splits the model's text into what the agent sees and the tool
// calls it wrote as blocks, holding back the start of a block until it is
// whole. A block cut short at the stream's end is not sent on as the answer:
// the reply ends with an error so the gateway can try again.
type textSplitter struct {
	tools           []chatTool
	deferValidation bool
	buf             string
	sent            string
	after           bool
	said            bool
	called          bool
	broken          bool
	brokenText      string
}

func newTextSplitter(tools []chatTool) *textSplitter {
	return &textSplitter{tools: tools}
}

func newV5TextSplitter(tools []chatTool) *textSplitter {
	return &textSplitter{tools: tools, deferValidation: true}
}

func (s *textSplitter) feed(text string) splitResult {
	if s.broken {
		return splitResult{}
	}
	s.buf += text
	return s.drain(false)
}

func (s *textSplitter) flush() splitResult {
	if s.broken {
		return splitResult{}
	}
	return s.drain(true)
}

func (s *textSplitter) fail(msg string) {
	s.broken = true
	s.brokenText = msg
	s.buf = ""
}

func (s *textSplitter) validateExplicitCall(name string) (string, string) {
	name = strings.TrimSpace(name)
	if name == "" {
		return "", unreadable
	}
	if s.deferValidation {
		return name, ""
	}
	if len(s.tools) == 0 {
		return "", noToolsDeclared
	}
	resolved := resolveV5Declared(s.tools, name, false)
	if resolved == nil {
		return "", "the model called a tool this client did not declare: " + name
	}
	return resolved.Function.Name, ""
}

func (s *textSplitter) drain(end bool) splitResult {
	var out splitResult
	emit := func(text string) {
		if text == "" {
			return
		}
		s.said = true
		s.sent += text
		out.Text += text
	}
	emitCall := func(call traeCall) {
		s.called = true
		out.Calls = append(out.Calls, call)
		s.after = true
	}

	for {
		if s.broken {
			break
		}
		if s.after {
			s.buf = consumeLeftover(s.buf)
			if s.buf == "" {
				break
			}
			if !end && couldStartMark(s.buf) {
				break
			}
			if end && len(s.buf) > 1 && couldStartMark(strings.TrimRight(s.buf, " \t\r\n")) {
				s.buf = ""
				break
			}
			s.after = false
		}

		// Find earliest candidate token in s.buf.
		atReason := strings.Index(s.buf, reasonMarker)
		atCallLoc := toolCallOpenRe.FindStringSubmatchIndex(s.buf)
		atCall := -1
		if atCallLoc != nil {
			atCall = atCallLoc[0]
		}
		atDSML := -1
		if loc := dsmlAtRe.FindStringIndex(s.buf); loc != nil {
			atDSML = loc[0]
		}
		atKimi := -1
		if loc := kimiOpenAtRe.FindStringIndex(s.buf); loc != nil {
			atKimi = loc[0]
		}
		atXML := -1
		if loc := xmlAtRe.FindStringIndex(s.buf); loc != nil {
			atXML = loc[0]
		}
		atOrphan := -1
		if loc := orphanCloseRe.FindStringIndex(s.buf); loc != nil {
			atOrphan = loc[0]
		}

		bestKind := ""
		bestPos := -1
		consider := func(kind string, pos int) {
			if pos >= 0 && (bestPos < 0 || pos < bestPos) {
				bestKind = kind
				bestPos = pos
			}
		}
		consider("reason", atReason)
		consider("call", atCall)
		consider("dsml", atDSML)
		consider("kimi", atKimi)
		consider("xml", atXML)
		consider("orphan", atOrphan)

		if bestPos < 0 {
			hold := 0
			if !end {
				hold = heldPrefix(s.buf)
			}
			if hold == 0 {
				emit(s.buf)
				s.buf = ""
			} else if hold < len(s.buf) {
				emit(s.buf[:len(s.buf)-hold])
				s.buf = s.buf[len(s.buf)-hold:]
			}
			break
		}

		switch bestKind {
		case "reason":
			if stop, ok := jsonObjectEnd(s.buf, bestPos); ok {
				var obj struct {
					Reasoning string `json:"reasoning_content"`
				}
				if json.Unmarshal([]byte(s.buf[bestPos:stop]), &obj) == nil && obj.Reasoning != "" {
					emit(s.buf[:bestPos])
					out.Reasoning += obj.Reasoning
					s.buf = s.buf[stop:]
					continue
				}
				emit(s.buf[:bestPos+1])
				s.buf = s.buf[bestPos+1:]
				continue
			} else if !end {
				emit(s.buf[:bestPos])
				s.buf = s.buf[bestPos:]
				return out
			}
			emit(s.buf[:bestPos+1])
			s.buf = s.buf[bestPos+1:]
			continue

		case "orphan":
			head := s.buf[:bestPos]
			loc := orphanCloseRe.FindStringIndex(s.buf[bestPos:])
			token := s.buf[bestPos : bestPos+loc[1]]
			if isQuoted(s.sent+head, len(s.sent+head)) {
				emit(head + token)
				s.buf = s.buf[bestPos+loc[1]:]
				continue
			}
			emit(head)
			s.buf = s.buf[bestPos+loc[1]:]
			s.after = true
			continue

		case "kimi":
			head := s.buf[:bestPos]
			if isQuoted(s.sent+head, len(s.sent+head)) {
				emit(head + "<")
				s.buf = s.buf[bestPos+1:]
				continue
			}
			loc := kimiOpenAtRe.FindStringIndex(s.buf[bestPos:])
			body := s.buf[bestPos+loc[1]:]
			closeLoc := kimiCloseAtRe.FindStringIndex(body)
			if closeLoc == nil {
				emit(head)
				s.buf = s.buf[bestPos:]
				if end {
					s.fail(cutShortText)
				}
				return out
			}
			inner := body[:closeLoc[0]]
			emit(head)
			call, errMsg := parseTextCall(inner, s.tools)
			if errMsg != "" {
				s.fail(errMsg)
				return out
			}
			name, vErr := s.validateExplicitCall(call.Name)
			if vErr != "" {
				s.fail(vErr)
				return out
			}
			call.Name = name
			emitCall(call)
			s.buf = body[closeLoc[1]:]
			continue

		case "dsml":
			head := s.buf[:bestPos]
			if isQuoted(s.sent+head, len(s.sent+head)) {
				emit(head + "<")
				s.buf = s.buf[bestPos+1:]
				continue
			}
			emit(head)
			s.buf = s.buf[bestPos:]
			tagLoc := dsmlTagRe.FindStringIndex(s.buf)
			if tagLoc == nil {
				next := strings.IndexByte(s.buf[1:], '<')
				if next < 0 && !end {
					return out
				}
				if next < 0 {
					// Truncated DSML opener at EOF: fail rather than leaking.
					s.fail(cutShortText)
					return out
				}
				s.buf = s.buf[next+1:]
				continue
			}
			tag := s.buf[:tagLoc[1]]
			inv := dsmlInvokeRe.FindStringSubmatch(tag)
			if inv == nil {
				// Wrapper or closing tag (<｜｜DSML｜｜ calls>, </｜｜DSML｜｜ invoke>, etc.): drop.
				s.buf = s.buf[tagLoc[1]:]
				s.after = true
				continue
			}
			rawName := firstNonEmpty(inv[1], inv[2])
			body := s.buf[tagLoc[1]:]
			closeLoc := dsmlCloseRe.FindStringIndex(body)
			nextInv := dsmlInvokeAtRe.FindStringIndex(body)
			stop := -1
			closed := false
			if closeLoc != nil {
				stop = closeLoc[0]
				closed = true
			}
			if nextInv != nil && (stop < 0 || nextInv[0] < stop) {
				stop = nextInv[0]
				closed = false
			}
			if stop < 0 {
				if !end {
					return out
				}
				stop = len(body)
			}
			region := body[:stop]
			argsJSON, complete := parseDSMLArgs(region, rawName, s.tools)
			if !closed && !complete {
				s.fail(cutShortText)
				return out
			}
			name, vErr := s.validateExplicitCall(rawName)
			if vErr != "" {
				s.fail(vErr)
				return out
			}
			emitCall(traeCall{ID: randomCallID(), Name: name, Args: argsJSON})
			if closed {
				s.buf = body[closeLoc[1]:]
			} else {
				s.buf = body[stop:]
			}
			continue

		case "xml":
			head := s.buf[:bestPos]
			at := s.buf[bestPos:]
			openerEnd := strings.IndexByte(at, '>')
			opener := at
			if openerEnd >= 0 {
				opener = at[:openerEnd+1]
			}
			if isQuoted(s.sent+head, len(s.sent+head)) {
				emit(head + opener)
				s.buf = at[len(opener):]
				continue
			}
			res := s.parseXMLCall(at, end)
			if res.wait {
				emit(head)
				s.buf = at
				return out
			}
			if res.asText {
				emit(head + opener)
				s.buf = at[len(opener):]
				continue
			}
			head = pipeTailRe.ReplaceAllString(head, "")
			emit(head)
			if res.err != "" {
				s.fail(res.err)
				return out
			}
			if res.dropped {
				s.buf = res.rest
				s.after = true
				continue
			}
			emitCall(res.call)
			s.buf = res.rest
			continue

		case "call":
			open := s.buf[atCallLoc[0]:atCallLoc[1]]
			named := ""
			if atCallLoc[2] >= 0 {
				named = s.buf[atCallLoc[2]:atCallLoc[3]]
			} else if atCallLoc[4] >= 0 {
				named = s.buf[atCallLoc[4]:atCallLoc[5]]
			}
			closeTag := closeCall
			if strings.HasPrefix(open, openCallShort) {
				closeTag = closeShort
			}
			head := s.buf[:bestPos]
			if isQuoted(s.sent+head, len(s.sent+head)) {
				emit(head + open)
				s.buf = s.buf[bestPos+len(open):]
				continue
			}
			start := bestPos + len(open)
			stop := strings.Index(s.buf[start:], closeTag)
			if stop < 0 {
				altClose := closeShort
				if closeTag == closeShort {
					altClose = closeCall
				}
				if altStop := strings.Index(s.buf[start:], altClose); altStop >= 0 {
					stop = altStop
					closeTag = altClose
				}
			}
			if stop < 0 {
				emit(head)
				s.buf = s.buf[bestPos:]
				if end {
					s.fail(cutShortText)
				}
				return out
			}
			inner := s.buf[start : start+stop]
			emit(head)
			var call traeCall
			var errMsg string
			if named != "" {
				call, errMsg = parseNamedTextCall(named, inner, s.tools)
			} else {
				call, errMsg = parseTextCall(inner, s.tools)
			}
			if errMsg != "" {
				s.fail(errMsg)
				return out
			}
			emitCall(call)
			s.buf = s.buf[start+stop+len(closeTag):]
			continue
		}
	}
	return out
}

type xmlParseResult struct {
	wait    bool
	asText  bool
	dropped bool
	call    traeCall
	rest    string
	err     string
}

func (s *textSplitter) parseXMLCall(at string, end bool) xmlParseResult {
	wrapped := false
	rest := at
	closeWrapper := ""
	switch {
	case strings.HasPrefix(at, openCallsWrap):
		wrapped = true
		closeWrapper = closeCallsWrap
		rest = at[len(openCallsWrap):]
	case strings.HasPrefix(at, openCallsDash):
		wrapped = true
		closeWrapper = closeCallsDash
		rest = at[len(openCallsDash):]
	case strings.HasPrefix(at, openSeedCall):
		wrapped = true
		closeWrapper = closeSeedCall
		rest = at[len(openSeedCall):]
	case strings.HasPrefix(at, "<function_calls>"):
		rest = at[len("<function_calls>"):]
	case strings.HasPrefix(at, "<antml:function_calls>"):
		rest = at[len("<antml:function_calls>"):]
	}

	if rest != at {
		trimmed := strings.TrimLeft(rest, " \t\r\n")
		for wrapped && (strings.HasPrefix(trimmed, openCallsWrap) || strings.HasPrefix(trimmed, openCallsDash)) {
			if strings.HasPrefix(trimmed, openCallsWrap) {
				trimmed = strings.TrimLeft(trimmed[len(openCallsWrap):], " \t\r\n")
			} else {
				trimmed = strings.TrimLeft(trimmed[len(openCallsDash):], " \t\r\n")
			}
		}
		if trimmed == "" {
			if !end {
				return xmlParseResult{wait: true}
			}
			if wrapped {
				return xmlParseResult{err: cutShortText}
			}
			return xmlParseResult{asText: true}
		}
		if wrapped && strings.HasPrefix(trimmed, closeWrapper) {
			return xmlParseResult{dropped: true, rest: trimmed[len(closeWrapper):]}
		}
		if !end && couldStartXMLInner(trimmed) {
			return xmlParseResult{wait: true}
		}
		if wrapped && strings.HasPrefix(trimmed, "{") {
			cLoc := strings.Index(trimmed, closeWrapper)
			if cLoc < 0 {
				if !end {
					return xmlParseResult{wait: true}
				}
				return xmlParseResult{err: cutShortText}
			}
			call, errMsg := parseTextCall(trimmed[:cLoc], s.tools)
			if errMsg != "" {
				return xmlParseResult{err: errMsg}
			}
			name, vErr := s.validateExplicitCall(call.Name)
			if vErr != "" {
				return xmlParseResult{err: vErr}
			}
			call.Name = name
			return xmlParseResult{call: call, rest: trimmed[cLoc+len(closeWrapper):]}
		}
		res := s.parseXMLInvoke(trimmed, end, wrapped)
		if res.asText && wrapped {
			return xmlParseResult{err: cutShortText}
		}
		return res
	}
	return s.parseXMLInvoke(at, end, false)
}

func (s *textSplitter) parseXMLInvoke(src string, end bool, explicitWrapper bool) xmlParseResult {
	var rawName string
	openerLen := 0
	var closeRe *regexp.Regexp
	useArgKey := false

	if loc := xmlInvokeOpenRe.FindStringSubmatchIndex(src); loc != nil {
		if loc[2] >= 0 {
			rawName = src[loc[2]:loc[3]]
		} else {
			rawName = src[loc[4]:loc[5]]
		}
		openerLen = loc[1]
		closeRe = xmlInvokeClose
	} else if loc := xmlFuncNameOpen.FindStringSubmatchIndex(src); loc != nil {
		if loc[2] >= 0 {
			rawName = src[loc[2]:loc[3]]
		} else {
			rawName = src[loc[4]:loc[5]]
		}
		openerLen = loc[1]
		closeRe = xmlFuncClose
		useArgKey = true
	} else if loc := xmlFuncEqOpen.FindStringSubmatchIndex(src); loc != nil {
		rawName = src[loc[2]:loc[3]]
		openerLen = loc[1]
		closeRe = xmlFuncClose
	} else {
		if !end && couldStartXMLInner(src) {
			return xmlParseResult{wait: true}
		}
		return xmlParseResult{asText: true}
	}

	rawName = strings.TrimSpace(rawName)
	var finalName string
	if explicitWrapper {
		name, vErr := s.validateExplicitCall(rawName)
		if vErr != "" {
			return xmlParseResult{err: vErr}
		}
		finalName = name
	} else {
		resolved := resolveV5Declared(s.tools, rawName, false)
		if resolved == nil {
			return xmlParseResult{asText: true}
		}
		finalName = resolved.Function.Name
	}

	body := src[openerLen:]
	closeLoc := closeRe.FindStringIndex(body)
	nextLoc := xmlNextCallRe.FindStringIndex(body)
	wrapEndLoc := xmlWrapCloseRe.FindStringIndex(body)
	stop := -1
	whole := false
	if closeLoc != nil {
		stop = closeLoc[0]
		whole = true
	}
	if nextLoc != nil && (stop < 0 || nextLoc[0] < stop) {
		stop = nextLoc[0]
		whole = false
	}
	if wrapEndLoc != nil && (stop < 0 || wrapEndLoc[0] < stop) {
		stop = wrapEndLoc[0]
		whole = false
	}
	if stop < 0 {
		if !end {
			return xmlParseResult{wait: true}
		}
		stop = len(body)
	}
	region := body[:stop]
	var argsJSON string
	var paramsClosed bool
	if useArgKey && strings.Contains(region, "<arg_key>") {
		argsJSON, paramsClosed = parseArgKeyPairs(region)
	} else {
		argsJSON, paramsClosed = parseXMLParams(region, finalName, s.tools)
	}
	if !whole && !paramsClosed {
		if !explicitWrapper && !xmlParamAnyRe.MatchString(region) {
			return xmlParseResult{asText: true}
		}
		return xmlParseResult{err: cutShortText}
	}
	rest := body[stop:]
	if whole {
		rest = body[closeLoc[1]:]
	}
	return xmlParseResult{
		call: traeCall{ID: randomCallID(), Name: finalName, Args: argsJSON},
		rest: rest,
	}
}

func consumeLeftover(s string) string {
	for s != "" {
		if m := leftoverSimpleRe.FindStringIndex(s); m != nil {
			s = s[m[1]:]
			continue
		}
		if loc := dsmlTagRe.FindStringIndex(s); loc != nil {
			tag := s[:loc[1]]
			if dsmlInvokeRe.MatchString(tag) {
				break
			}
			s = s[loc[1]:]
			continue
		}
		break
	}
	return s
}

func couldStartXMLInner(s string) bool {
	for _, prefix := range []string{
		"<invoke ",
		"<antml:invoke ",
		"<function=",
		"<function ",
		openCallsWrap,
		closeCallsWrap,
		openCallsDash,
		closeCallsDash,
		openSeedCall,
		closeSeedCall,
	} {
		if strings.HasPrefix(prefix, s) {
			return true
		}
	}
	return xmlHoldRe.MatchString(s)
}

func couldStartMark(s string) bool {
	for _, m := range holdMarks {
		if strings.HasPrefix(m, s) {
			return true
		}
	}
	return false
}

// heldPrefix is the length of the longest suffix of text that could be the
// start of a tool-call opener, so a chunk boundary inside the tag does not
// send half of it on as the answer.
func heldPrefix(text string) int {
	longest := 0
	for _, tag := range holdMarks {
		limit := len(tag) - 1
		if limit > len(text) {
			limit = len(text)
		}
		for n := 1; n <= limit; n++ {
			if strings.HasSuffix(text, tag[:n]) && n > longest {
				longest = n
			}
		}
	}
	for _, re := range []*regexp.Regexp{dsmlHoldRe, toolCallAttrHoldRe, xmlHoldRe, kimiHoldRe, pipeHoldRe} {
		if loc := re.FindStringIndex(text); loc != nil {
			if n := len(text) - loc[0]; n > longest {
				longest = n
			}
		}
	}
	return longest
}

// isQuoted reports whether position i is inside a fenced code block (``` or ~~~),
// an inline backtick span on the same line, or a markdown blockquote line.
func isQuoted(text string, i int) bool {
	if i < 0 {
		return false
	}
	if i > len(text) {
		i = len(text)
	}
	prefix := text[:i]
	if strings.Count(prefix, "```")%2 == 1 {
		return true
	}
	if strings.Count(prefix, "~~~")%2 == 1 {
		return true
	}
	lineStart := strings.LastIndexByte(prefix, '\n') + 1
	line := prefix[lineStart:]
	backticks := 0
	for k := 0; k < len(line); k++ {
		if line[k] == '\\' {
			k++
			continue
		}
		if line[k] == '`' {
			backticks++
		}
	}
	if backticks%2 == 1 {
		return true
	}
	trimmed := strings.TrimLeft(line, " \t")
	if strings.HasPrefix(trimmed, "> ") || strings.HasPrefix(trimmed, ">\t") {
		return true
	}
	return false
}

func parseDSMLArgs(body, toolName string, tools []chatTool) (string, bool) {
	args := map[string]any{}
	rest := body
	for {
		openLoc := dsmlParamOpenRe.FindStringSubmatchIndex(rest)
		if openLoc == nil {
			if dsmlParamAnyOpen.MatchString(rest) {
				return "{}", false
			}
			break
		}
		key := ""
		if openLoc[2] >= 0 {
			key = rest[openLoc[2]:openLoc[3]]
		} else {
			key = rest[openLoc[4]:openLoc[5]]
		}
		attrs := ""
		if openLoc[6] >= 0 {
			attrs = rest[openLoc[6]:openLoc[7]]
		}
		after := rest[openLoc[1]:]
		closeLoc := dsmlParamCloseRe.FindStringIndex(after)
		if closeLoc == nil {
			return "{}", false
		}
		valRaw := after[:closeLoc[0]]
		forceString := dsmlStringAttrRe.MatchString(attrs) || schemaParamType(tools, toolName, key) == "string"
		args[key] = decodeParamValue(valRaw, forceString)
		rest = after[closeLoc[1]:]
	}
	raw, err := json.Marshal(args)
	if err != nil {
		return "{}", true
	}
	return string(raw), true
}

func parseXMLParams(body, toolName string, tools []chatTool) (string, bool) {
	args := map[string]any{}
	rest := body
	for {
		openLoc := xmlParamOpenRe.FindStringSubmatchIndex(rest)
		if openLoc == nil {
			if xmlParamAnyRe.MatchString(rest) {
				return "{}", false
			}
			break
		}
		key := ""
		attrs := ""
		if openLoc[2] >= 0 {
			key = rest[openLoc[2]:openLoc[3]]
		} else if openLoc[4] >= 0 {
			key = rest[openLoc[4]:openLoc[5]]
		} else if openLoc[8] >= 0 {
			key = rest[openLoc[8]:openLoc[9]]
		}
		if openLoc[6] >= 0 {
			attrs = rest[openLoc[6]:openLoc[7]]
		}
		after := rest[openLoc[1]:]
		closeLoc := xmlParamCloseRe.FindStringIndex(after)
		if closeLoc == nil {
			return "{}", false
		}
		valRaw := after[:closeLoc[0]]
		forceString := dsmlStringAttrRe.MatchString(attrs) || schemaParamType(tools, toolName, key) == "string"
		args[key] = decodeParamValue(valRaw, forceString)
		rest = after[closeLoc[1]:]
	}
	raw, err := json.Marshal(args)
	if err != nil {
		return "{}", true
	}
	return string(raw), true
}

func parseArgKeyPairs(rest string) (string, bool) {
	fields := map[string]any{}
	for {
		key, after, ok := strings.Cut(rest, "</arg_key>")
		if !ok {
			if strings.Contains(rest, "<arg_key>") {
				return "{}", false
			}
			break
		}
		key = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(key), "<arg_key>"))
		after = strings.TrimLeft(after, " \t\r\n")
		after = strings.TrimPrefix(after, "<arg_value>")
		value, tail, ok := strings.Cut(after, "</arg_value>")
		if !ok {
			return "{}", false
		}
		var parsed any
		if json.Unmarshal([]byte(strings.TrimSpace(value)), &parsed) == nil {
			fields[key] = parsed
		} else {
			fields[key] = value
		}
		rest = tail
		next := strings.Index(rest, "<arg_key>")
		if next < 0 {
			break
		}
		rest = rest[next+len("<arg_key>"):]
	}
	raw, err := json.Marshal(fields)
	if err != nil {
		return "{}", true
	}
	return string(raw), true
}

func decodeParamValue(raw string, forceString bool) any {
	if forceString {
		return raw
	}
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return raw
	}
	var parsed any
	if json.Unmarshal([]byte(trimmed), &parsed) == nil {
		return parsed
	}
	return raw
}

func schemaParamType(tools []chatTool, toolName, key string) string {
	t := resolveV5Declared(tools, toolName, false)
	if t == nil || len(t.Function.Parameters) == 0 {
		return ""
	}
	var schema struct {
		Properties map[string]struct {
			Type any `json:"type"`
		} `json:"properties"`
	}
	raw := t.Function.Parameters
	var asStr string
	if json.Unmarshal(raw, &asStr) == nil {
		raw = []byte(asStr)
	}
	if json.Unmarshal(raw, &schema) != nil {
		return ""
	}
	prop, ok := schema.Properties[key]
	if !ok {
		return ""
	}
	if s, ok := prop.Type.(string); ok {
		return strings.ToLower(s)
	}
	return ""
}

// jsonObjectEnd is where the JSON object starting at i ends, when it is whole.
// Strings and escapes are respected.
func jsonObjectEnd(text string, i int) (int, bool) {
	depth := 0
	inString := false
	escaped := false
	for j := i; j < len(text); j++ {
		c := text[j]
		if inString {
			if escaped {
				escaped = false
				continue
			}
			switch c {
			case '\\':
				escaped = true
			case '"':
				inString = false
			}
			continue
		}
		switch c {
		case '"':
			inString = true
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return j + 1, true
			}
		}
	}
	return 0, false
}

func parseNamedTextCall(name, inner string, tools []chatTool) (traeCall, string) {
	inner = strings.TrimSpace(inner)
	if inner == "" {
		return traeCall{ID: randomCallID(), Name: toolNamed(name, tools), Args: "{}"}, ""
	}
	if strings.HasPrefix(inner, "{") && json.Valid([]byte(inner)) {
		return traeCall{ID: randomCallID(), Name: toolNamed(name, tools), Args: inner}, ""
	}
	if strings.Contains(inner, "<arg_key>") {
		args, _ := parseArgKeyPairs(strings.TrimPrefix(inner, "<arg_key>"))
		return traeCall{ID: randomCallID(), Name: toolNamed(name, tools), Args: args}, ""
	}
	if xmlParamAnyRe.MatchString(inner) {
		args, _ := parseXMLParams(inner, name, tools)
		return traeCall{ID: randomCallID(), Name: toolNamed(name, tools), Args: args}, ""
	}
	return traeCall{}, unreadable
}

// parseTextCall reads a call a model wrote as text: the JSON block agents are
// told to write, or GLM's own template (name then arg_key/arg_value pairs).
func parseTextCall(inner string, tools []chatTool) (traeCall, string) {
	inner = strings.TrimSpace(inner)
	if inner == "" {
		return traeCall{}, unreadable
	}
	name := ""
	var args any
	if strings.HasPrefix(inner, "{") {
		var obj map[string]any
		if json.Unmarshal([]byte(inner), &obj) != nil {
			return traeCall{}, unreadable
		}
		name = firstNonEmpty(rawString(obj["name"]), rawString(obj["tool"]))
		if fn, ok := obj["function"].(map[string]any); ok {
			name = firstNonEmpty(name, rawString(fn["name"]))
			args = fn["arguments"]
		}
		if args == nil {
			for _, key := range []string{"arguments", "input", "parameters", "args"} {
				if v, ok := obj[key]; ok {
					args = v
					break
				}
			}
		}
	} else {
		head, rest, found := strings.Cut(inner, "<arg_key>")
		name = strings.TrimSpace(head)
		if found {
			argsJSON, _ := parseArgKeyPairs(rest)
			var fields map[string]any
			if json.Unmarshal([]byte(argsJSON), &fields) == nil {
				args = fields
			}
		}
	}
	if name == "" {
		return traeCall{}, unreadable
	}
	argsText := "{}"
	switch v := args.(type) {
	case nil:
	case string:
		if strings.TrimSpace(v) != "" {
			argsText = v
		}
	default:
		if raw, err := json.Marshal(v); err == nil {
			argsText = string(raw)
		}
	}
	if !json.Valid([]byte(argsText)) {
		argsText = "{}"
	}
	return traeCall{ID: randomCallID(), Name: toolNamed(name, tools), Args: argsText}, ""
}
