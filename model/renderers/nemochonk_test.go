package renderers

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func nemoChonkWeatherTool() api.Tool {
	props := api.NewToolPropertiesMap()
	props.Set("city", api.ToolProperty{Type: api.PropertyType{"string"}})
	return api.Tool{Type: "function", Function: api.ToolFunction{
		Name:        "get_weather",
		Description: "Get weather",
		Parameters:  api.ToolFunctionParameters{Type: "object", Required: []string{"city"}, Properties: props},
	}}
}

func nemoChonkCall(name string, kv ...any) api.ToolCall {
	args := api.NewToolCallFunctionArguments()
	for i := 0; i < len(kv); i += 2 {
		args.Set(kv[i].(string), kv[i+1])
	}
	return api.ToolCall{Function: api.ToolCallFunction{Name: name, Arguments: args}}
}

// The expected prompts are mistral_common 2.0.0rc1's v15 encodings of the
// same conversations, except that Ollama writes a tool's "required" before
// its "properties".
func TestNemoChonkRenderer(t *testing.T) {
	const tools = `[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string"}}}}}][/AVAILABLE_TOOLS]`
	cases := []struct {
		name     string
		messages []api.Message
		tools    []api.Tool
		think    *api.ThinkValue
		want     string
	}{
		{
			name:     "default effort",
			messages: []api.Message{{Role: "user", Content: "Hi"}},
			want:     `<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]`,
		},
		{
			name:     "system prompts and low effort",
			messages: []api.Message{{Role: "system", Content: "S1"}, {Role: "system", Content: "S2"}, {Role: "user", Content: "Hi"}},
			think:    &api.ThinkValue{Value: "low"},
			want:     `<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][SYSTEM_PROMPT]S2[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Hi[/INST]`,
		},
		{
			name: "tool calls and results",
			messages: []api.Message{
				{Role: "user", Content: "Weather in Paris and Rome?"},
				{Role: "assistant", Content: "Checking.", ToolCalls: []api.ToolCall{nemoChonkCall("get_weather", "city", "Paris", "n", []any{1, 2}), nemoChonkCall("get_weather", "city", "Rome")}},
				{Role: "tool", Content: "Sunny"},
				{Role: "tool", Content: "Rain"},
				{Role: "assistant", Content: "Paris sunny, Rome rain."},
				{Role: "user", Content: "Thanks"},
			},
			tools: []api.Tool{nemoChonkWeatherTool()},
			think: &api.ThinkValue{Value: "max"},
			want: `<s>` + tools + `[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]Weather in Paris and Rome?[/INST]Checking.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "n": [1, 2]}[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}</s>` +
				`[TOOL_RESULTS]Sunny[/TOOL_RESULTS][TOOL_RESULTS]Rain[/TOOL_RESULTS]Paris sunny, Rome rain.</s>[INST]Thanks[/INST]`,
		},
		{
			name: "earlier reasoning is kept",
			messages: []api.Message{
				{Role: "user", Content: "Q"},
				{Role: "assistant", Thinking: "plan", ToolCalls: []api.ToolCall{nemoChonkCall("get_weather")}},
				{Role: "tool", Content: "x"},
			},
			tools: []api.Tool{nemoChonkWeatherTool()},
			want:  `<s>` + tools + `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Q[/INST][THINK]plan[/THINK][TOOL_CALLS]get_weather[ARGS]{}</s>[TOOL_RESULTS]x[/TOOL_RESULTS]`,
		},
		{
			name:     "thinking in a finished turn",
			messages: []api.Message{{Role: "user", Content: "A"}, {Role: "assistant", Thinking: "hmm", Content: "B"}, {Role: "user", Content: "C"}},
			want:     `<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]A[/INST][THINK]hmm[/THINK]B</s>[INST]C[/INST]`,
		},
		{
			name:     "prefill",
			messages: []api.Message{{Role: "user", Content: "Hi"}, {Role: "assistant", Content: "Hel"}},
			think:    &api.ThinkValue{Value: true},
			want:     `<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]Hel`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := (&NemoChonkRenderer{}).Render(tc.messages, tc.tools, tc.think)
			if err != nil {
				t.Fatal(err)
			}
			if got != tc.want {
				t.Errorf("Render =\n%s\nwant\n%s", got, tc.want)
			}
		})
	}
}

func TestNemoChonkRendererEffort(t *testing.T) {
	r := &NemoChonkRenderer{}
	if !r.Thinking().Valid() {
		t.Fatal("thinking descriptor is invalid")
	}
	for _, bad := range []any{false, "medium", "xhigh"} {
		if _, err := r.Render([]api.Message{{Role: "user", Content: "Hi"}}, nil, &api.ThinkValue{Value: bad}); err == nil {
			t.Errorf("effort %v rendered", bad)
		}
	}
	if _, err := r.Render([]api.Message{{Role: "user", Content: "Hi", Images: []api.ImageData{{1}}}}, nil, nil); err == nil {
		t.Error("image rendered")
	}
}

func TestNemoChonkRendererResolvedEffort(t *testing.T) {
	r := &NemoChonkRenderer{}
	for _, c := range []struct {
		think *api.ThinkValue
		want  string
	}{
		{nil, "high"},
		{&api.ThinkValue{Value: false}, "low"},
		{&api.ThinkValue{Value: true}, "high"},
		{&api.ThinkValue{Value: "low"}, "low"},
		{&api.ThinkValue{Value: "max"}, "max"},
		{&api.ThinkValue{Value: "medium"}, "high"},
	} {
		got, err := r.Render([]api.Message{{Role: "user", Content: "Hi"}}, nil, ResolveThinking(c.think, r.Thinking()))
		if err != nil {
			t.Fatalf("think %v: %v", c.think, err)
		}
		if want := `[MODEL_SETTINGS]{"reasoning_effort": "` + c.want + `"}[/MODEL_SETTINGS]`; !strings.Contains(got, want) {
			t.Errorf("think %v rendered %q, want %s", c.think, got, want)
		}
	}
}
