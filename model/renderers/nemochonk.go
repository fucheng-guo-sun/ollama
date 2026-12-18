package renderers

import (
	"fmt"
	"slices"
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

	// Like mistral_common's v15 normalizer, consecutive messages of one role
	// form one turn, and a turn's tool results follow its calls' order.
	var callIDs []string
	for i := first; i < len(messages); {
		j := i
		for j < len(messages) && messages[j].Role == messages[i].Role {
			if len(messages[j].Images) > 0 {
				return "", fmt.Errorf("nemochonk: image input is not supported yet")
			}
			j++
		}
		turn := messages[i:j]
		switch messages[i].Role {
		case "system":
			for _, m := range turn {
				b.WriteString("[SYSTEM_PROMPT]" + m.Content + "[/SYSTEM_PROMPT]")
			}
		case "user":
			var texts []string
			for _, m := range turn {
				if m.Content != "" {
					texts = append(texts, m.Content)
				}
			}
			b.WriteString("[INST]" + strings.Join(texts, "\n\n") + "[/INST]")
		case "assistant":
			var calls []api.ToolCall
			text := false // the turn's last chunk is text, so the next text is a new paragraph
			for _, m := range turn {
				if m.Thinking != "" {
					b.WriteString("[THINK]" + m.Thinking + "[/THINK]")
					text = false
				}
				if m.Content != "" {
					if text {
						b.WriteString("\n\n")
					}
					b.WriteString(m.Content)
					text = true
				}
				calls = append(calls, m.ToolCalls...)
			}
			for _, call := range calls {
				args, err := PythonJSON(call.Function.Arguments, 0)
				if err != nil {
					return "", err
				}
				b.WriteString("[TOOL_CALLS]" + call.Function.Name + "[ARGS]" + args)
				callIDs = append(callIDs, call.ID)
			}
			// A final assistant turn is a prefill the model continues.
			if j < len(messages) || len(calls) > 0 {
				b.WriteString("</s>")
			}
		case "tool":
			// The format carries no call IDs, so results must follow the calls'
			// order. Results with an unknown ID keep their order, after the rest.
			order := make(map[string]int, len(callIDs))
			for k, id := range callIDs {
				if id != "" {
					order[id] = k
				}
			}
			rank := func(m api.Message) int {
				if k, ok := order[m.ToolCallID]; ok && m.ToolCallID != "" {
					return k
				}
				return len(callIDs)
			}
			results := slices.Clone(turn)
			slices.SortStableFunc(results, func(x, y api.Message) int { return rank(x) - rank(y) })
			for _, m := range results {
				b.WriteString("[TOOL_RESULTS]" + m.Content + "[/TOOL_RESULTS]")
			}
			callIDs = nil
		default:
			return "", fmt.Errorf("nemochonk: unsupported role %q", messages[i].Role)
		}
		i = j
	}
	return b.String(), nil
}
