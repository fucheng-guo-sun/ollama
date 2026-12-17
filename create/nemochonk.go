package create

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

const nemoChonkArchitecture = "NemoChonkForCausalLM"

// Mistral publishes NemoChonk (Mistral 5) only in its native format:
// params.json, tekken.json and consolidated-*.safetensors.
func isMistralNativeDir(dir string) bool {
	_, configErr := os.Stat(filepath.Join(dir, "config.json"))
	_, paramsErr := os.Stat(filepath.Join(dir, "params.json"))
	return os.IsNotExist(configErr) && paramsErr == nil
}

// readMistralNativeConfig keeps params.json verbatim as the model config and
// adds the descriptor Ollama dispatches on, plus the tekken control tokens.
func readMistralNativeConfig(dir string) (sourceModelConfig, json.RawMessage, error) {
	data, err := os.ReadFile(filepath.Join(dir, "params.json"))
	if err != nil {
		return sourceModelConfig{}, nil, err
	}
	var params map[string]any
	if err := json.Unmarshal(data, &params); err != nil {
		return sourceModelConfig{}, nil, fmt.Errorf("parse params.json: %w", err)
	}
	if params["hybrid_layer_pattern"] == nil || params["gdp"] == nil {
		return sourceModelConfig{}, nil, fmt.Errorf("unsupported Mistral-format checkpoint: only NemoChonk (hybrid_layer_pattern with gdp) is supported")
	}
	cfg := sourceModelConfig{ModelType: "nemochonk", Architectures: []string{nemoChonkArchitecture}}
	params["architectures"] = cfg.Architectures
	params["model_type"] = cfg.ModelType
	// tekken's <s> and </s>.
	params["bos_token_id"] = 1
	params["eos_token_id"] = 2
	raw, err := json.Marshal(params)
	return cfg, raw, err
}

// mistralNativeShards lists consolidated*.safetensors, the native shards, for
// a directory without an index.
func mistralNativeShards(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var files []string
	for _, entry := range entries {
		name := entry.Name()
		if !entry.IsDir() && strings.HasPrefix(name, "consolidated") && strings.HasSuffix(name, ".safetensors") {
			files = append(files, name)
		}
	}
	return files, nil
}

// nemoChonkSkipped reports tensors the text model does not use: the vision
// tower and adapter. FP8 block scales are consumed with their weights.
func nemoChonkSkipped(name string) bool {
	for _, prefix := range []string{"vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm."} {
		if strings.HasPrefix(name, prefix) {
			return true
		}
	}
	return false
}

// planNemoChonk keeps every text tensor under its Mistral name. Weights with
// FP8 block scales move onto that grid as MXFP8, and the routed experts: each layer's per-expert MXFP4 weights (U8 E2M1 nibble pairs
// and U8 E8M0 block-32 scales) are stacked into one MXFP4 bank per
// projection, the nibbles relabeled as U32 words.
func planNemoChonk(inv Inventory) ([]BlobSpec, error) {
	// Banks are keyed by "<group>.<proj>", e.g. layers.3.experts.w1.
	banks := make(map[string]map[int]SourceTensor)
	var specs []BlobSpec
	for _, name := range sortedTensorNames(inv) {
		t := inv.Tensors[name]
		if nemoChonkSkipped(name) || strings.HasSuffix(name, ".weight_scale") {
			continue
		}
		if group, idx, proj, ok := nemoChonkExpertName(name); ok {
			if t.Dtype != "U8" || len(t.Shape) != 2 || t.Shape[1]%4 != 0 {
				return nil, fmt.Errorf("NemoChonk expert %s is not packed MXFP4 (%s %v)", name, t.Dtype, t.Shape)
			}
			scale, ok := inv.Tensors[strings.TrimSuffix(name, ".weight")+".weight_scale"]
			if !ok || scale.Dtype != "U8" || len(scale.Shape) != 2 || scale.Shape[0] != t.Shape[0] || scale.Shape[1]*16 != t.Shape[1] {
				return nil, fmt.Errorf("NemoChonk expert %s has no matching E8M0 block-32 scale", name)
			}
			key := group + "." + proj
			if banks[key] == nil {
				banks[key] = make(map[int]SourceTensor)
			}
			banks[key][idx] = t
			continue
		}
		if strings.HasSuffix(name, ".qscale_weight") {
			continue
		}
		// Trunk weights published in BF16 with an FP8 block scale run on that
		// FP8 grid in the reference: import them as MXFP8 on the same grid.
		if scale, ok := inv.Tensors[strings.TrimSuffix(name, ".weight")+".qscale_weight"]; ok && strings.HasSuffix(name, ".weight") {
			if t.Dtype != "BF16" || len(t.Shape) != 2 || t.Shape[1]%32 != 0 || scale.Dtype != "F32" ||
				!slices.Equal(scale.Shape, []int32{t.Shape[0], t.Shape[1] / 32}) {
				return nil, fmt.Errorf("NemoChonk weight %s (%s %v) has an unsupported FP8 block scale %s %v", name, t.Dtype, t.Shape, scale.Dtype, scale.Shape)
			}
			specs = append(specs, BlobSpec{
				Name:     name,
				Metadata: map[string]string{"quant_type": "mxfp8", "group_size": "32"},
				Tensors: []TensorSpec{
					{Name: name, Sources: []SourceTensor{t, scale}, Transform: TransformGridE4M3, OutDtype: "U32", OutShape: []int32{t.Shape[0], t.Shape[1] / 4}},
					{Name: name + ".scale", Sources: []SourceTensor{scale}, Transform: TransformE8M0FromF32, OutDtype: "U8", OutShape: scale.Shape},
				},
			})
			continue
		}
		switch t.Dtype {
		case "BF16", "F16", "F32":
			specs = append(specs, BlobSpec{Name: name, Tensors: []TensorSpec{{Name: name, Sources: []SourceTensor{t}}}})
		default:
			return nil, fmt.Errorf("NemoChonk tensor %s has unexpected dtype %s", name, t.Dtype)
		}
	}

	for _, key := range sortedKeys(banks) {
		experts := banks[key]
		count := len(experts)
		weights := make([]SourceTensor, count)
		scales := make([]SourceTensor, count)
		for i := range count {
			w, ok := experts[i]
			if !ok {
				return nil, fmt.Errorf("NemoChonk expert bank %s lacks expert %d", key, i)
			}
			s := inv.Tensors[strings.TrimSuffix(w.Name, ".weight")+".weight_scale"]
			if i > 0 && (!slices.Equal(w.Shape, weights[0].Shape) || !slices.Equal(s.Shape, scales[0].Shape)) {
				return nil, fmt.Errorf("NemoChonk expert bank %s has mismatched expert shapes", key)
			}
			weights[i], scales[i] = w, s
		}
		base := key + ".weight"
		specs = append(specs, BlobSpec{
			Name:     base,
			Metadata: map[string]string{"quant_type": "mxfp4", "group_size": "32"},
			Tensors: []TensorSpec{
				{Name: base, Sources: weights, Transform: TransformStackExperts, OutDtype: "U32", OutShape: []int32{int32(count), weights[0].Shape[0], weights[0].Shape[1] / 4}},
				{Name: base + ".scale", Sources: scales, Transform: TransformStackExperts, OutDtype: "U8", OutShape: []int32{int32(count), scales[0].Shape[0], scales[0].Shape[1]}},
			},
		})
	}
	return specs, nil
}

// nemoChonkExpertName parses [mtp_]layers.<n>.experts.<e>.<proj>.weight into
// the bank [mtp_]layers.<n>.experts, expert e and projection proj.
func nemoChonkExpertName(name string) (group string, idx int, proj string, ok bool) {
	root := "layers."
	if strings.HasPrefix(name, "mtp_layers.") {
		root = "mtp_layers."
	}
	rest, found := strings.CutPrefix(name, root)
	if !found {
		return "", 0, "", false
	}
	layer, rest, found := strings.Cut(rest, ".experts.")
	if !found {
		return "", 0, "", false
	}
	expert, rest, found := strings.Cut(rest, ".")
	if !found {
		return "", 0, "", false
	}
	proj, found = strings.CutSuffix(rest, ".weight")
	if !found || strings.Contains(proj, ".") {
		return "", 0, "", false
	}
	if _, err := strconv.Atoi(layer); err != nil {
		return "", 0, "", false
	}
	idx, err := strconv.Atoi(expert)
	if err != nil || idx < 0 {
		return "", 0, "", false
	}
	return root + layer + ".experts", idx, proj, true
}
