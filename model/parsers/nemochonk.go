package parsers

// NemoChonkParser parses NemoChonk (Mistral 5) output. It shares Mistral's
// [THINK] and [TOOL_CALLS]name[ARGS]{...} markup with Ministral, but the
// model always reasons, opening its own [THINK] block, so parsing starts in
// content and follows the model's tags.
type NemoChonkParser struct {
	MinistralParser
}

func (p *NemoChonkParser) HasThinkingSupport() bool { return true }
