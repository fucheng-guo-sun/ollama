package renderers

import (
	"fmt"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

// NemoChonkRenderer renders Mistral's v15 instruct format (tekken) for
// NemoChonk (Mistral 5), as mistral_common encodes it: system prompts, the
// tool list and the reasoning effort lead the conversation, and earlier
// reasoning stays in assistant turns.
type NemoChonkRenderer struct{}

func (*NemoChonkRenderer) LeadingBOS() string { return "<s>" }

// The model always reasons; its effort is low, high (the default) or max.
// "low" comes first so a request that turns thinking off gets the least.
func (*NemoChonkRenderer) Thinking() *model.Thinking {
	return &model.Thinking{Values: []any{"low", true, "high", "max"}, Default: "high"}
}

func nemoChonkEffort(think *api.ThinkValue) (string, error) {
	if think == nil || think.Value == nil {
		return "high", nil
	}
	switch v := think.Value.(type) {
	case bool:
		if v {
			return "high", nil
		}
		return "", fmt.Errorf("nemochonk: reasoning cannot be disabled; use the low reasoning effort")
	case string:
		switch v {
		case "low", "high", "max":
			return v, nil
		}
	}
	return "", fmt.Errorf("nemochonk: unknown reasoning effort %v (want low, high or max)", think.Value)
}

func (*NemoChonkRenderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	effort, err := nemoChonkEffort(think)
	if err != nil {
		return "", err
	}
	var b strings.Builder
	b.WriteString("<s>")
	first := 0
	for ; first < len(messages) && messages[first].Role == "system"; first++ {
		b.WriteString("[SYSTEM_PROMPT]" + messages[first].Content + "[/SYSTEM_PROMPT]")
	}
	if len(tools) > 0 {
		encoded, err := PythonJSON(tools, 0)
		if err != nil {
			return "", err
		}
		b.WriteString("[AVAILABLE_TOOLS]" + encoded + "[/AVAILABLE_TOOLS]")
	}
	b.WriteString(`[MODEL_SETTINGS]{"reasoning_effort": "` + effort + `"}[/MODEL_SETTINGS]`)

	for i, message := range messages[first:] {
		if len(message.Images) > 0 {
			return "", fmt.Errorf("nemochonk: image input is not supported yet")
		}
		last := first+i == len(messages)-1
		switch message.Role {
		case "system":
			b.WriteString("[SYSTEM_PROMPT]" + message.Content + "[/SYSTEM_PROMPT]")
		case "user":
			b.WriteString("[INST]" + message.Content + "[/INST]")
		case "assistant":
			if message.Thinking != "" {
				b.WriteString("[THINK]" + message.Thinking + "[/THINK]")
			}
			b.WriteString(message.Content)
			for _, call := range message.ToolCalls {
				args, err := PythonJSON(call.Function.Arguments, 0)
				if err != nil {
					return "", err
				}
				b.WriteString("[TOOL_CALLS]" + call.Function.Name + "[ARGS]" + args)
			}
			// A final assistant message is a prefill the model continues.
			if !last || len(message.ToolCalls) > 0 {
				b.WriteString("</s>")
			}
		case "tool":
			b.WriteString("[TOOL_RESULTS]" + message.Content + "[/TOOL_RESULTS]")
		default:
			return "", fmt.Errorf("nemochonk: unsupported role %q", message.Role)
		}
	}
	return b.String(), nil
}
