package parsers

import (
	"testing"

	"github.com/ollama/ollama/api"
)

func TestNemoChonkParser(t *testing.T) {
	p := ParserForName("nemochonk")
	if p == nil || !p.HasToolSupport() || !p.HasThinkingSupport() {
		t.Fatal("nemochonk parser must support tools and thinking")
	}
	tools := []api.Tool{{Function: api.ToolFunction{Name: "get_weather"}}}
	p.Init(tools, nil, &api.ThinkValue{Value: "high"})

	var content, thinking string
	var calls []api.ToolCall
	// The model opens its own reasoning block; tags arrive split across chunks.
	for _, chunk := range []string{"[THI", "NK]Need the", " weather.[/TH", "INK]Let me check.", "[TOOL_CALLS]get_weather[AR", `GS]{"city": "Pa`, `ris"}`} {
		c, th, tc, err := p.Add(chunk, false)
		if err != nil {
			t.Fatal(err)
		}
		content += c
		thinking += th
		calls = append(calls, tc...)
	}
	if thinking != "Need the weather." {
		t.Errorf("thinking = %q", thinking)
	}
	if content != "Let me check." {
		t.Errorf("content = %q", content)
	}
	if len(calls) != 1 || calls[0].Function.Name != "get_weather" {
		t.Fatalf("calls = %+v", calls)
	}
	if city, _ := calls[0].Function.Arguments.Get("city"); city != "Paris" {
		t.Errorf("city = %v", city)
	}
}

func TestNemoChonkParserAnswerWithoutReasoning(t *testing.T) {
	p := ParserForName("nemochonk")
	p.Init(nil, nil, nil)
	content, thinking, _, err := p.Add("Just an answer.", true)
	if err != nil {
		t.Fatal(err)
	}
	if content != "Just an answer." || thinking != "" {
		t.Errorf("content %q thinking %q", content, thinking)
	}
}
