package nemochonk

import (
	"encoding/json"
	"maps"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
)

func TestParsePattern(t *testing.T) {
	blocks, err := parsePattern("M-M*EM*-")
	if err != nil {
		t.Fatal(err)
	}
	want := []BlockSpec{
		{Mixer: 'M', FFN: '-', MixerIdx: 0, FFNIdx: 1},
		{Mixer: 'M', MixerIdx: 2, FFNIdx: -1},
		{Mixer: '*', FFN: 'E', MixerIdx: 3, FFNIdx: 4},
		{Mixer: 'M', MixerIdx: 5, FFNIdx: -1},
		{Mixer: '*', FFN: '-', MixerIdx: 6, FFNIdx: 7},
	}
	if len(blocks) != len(want) {
		t.Fatalf("got %d blocks, want %d", len(blocks), len(want))
	}
	for i := range want {
		if blocks[i] != want[i] {
			t.Errorf("block %d = %+v, want %+v", i, blocks[i], want[i])
		}
	}
	for _, bad := range []string{"-M", "MEE", "M?", ""} {
		if _, err := parsePattern(bad); err == nil {
			t.Errorf("parsePattern(%q) succeeded", bad)
		}
	}
}

// TestReferenceLogits compares the forward with the PyTorch reference on a
// tiny random checkpoint. OLLAMA_TEST_NEMOCHONK_TINY names a directory with
// params.json, runner.safetensors (the importer's tensor layout) and ref.json
// (token IDs and the reference's FP32 logits).
func TestReferenceLogits(t *testing.T) {
	dir := os.Getenv("OLLAMA_TEST_NEMOCHONK_TINY")
	if dir == "" {
		t.Skip("set OLLAMA_TEST_NEMOCHONK_TINY")
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		data, err := os.ReadFile(filepath.Join(dir, "params.json"))
		if err != nil {
			t.Fatal(err)
		}
		cfg, err := parseConfig(data)
		if err != nil {
			t.Fatal(err)
		}
		var ref struct {
			IDs       []int32     `json:"ids"`
			Logits    [][]float32 `json:"logits"`
			MTPLogits [][]float32 `json:"mtp_logits"`
		}
		raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, &ref); err != nil {
			t.Fatal(err)
		}

		tensors := make(map[string]*mlx.Array)
		for name, arr := range mlx.Load(filepath.Join(dir, "runner.safetensors")) {
			tensors[name] = arr
		}
		m := &Model{cfg: cfg, quant: quantization{tensors: map[string]*model.TensorQuantInfo{}}}
		for name := range tensors {
			if filepath.Ext(name) == ".weight_scale" {
				m.quant.tensors[name[:len(name)-len("_scale")]] = &model.TensorQuantInfo{QuantType: "mxfp4", GroupSize: 32}
			}
		}
		if err := m.LoadWeights(tensors); err != nil {
			t.Fatal(err)
		}

		forward := func(ids []int32, offset int, caches []cache.Cache) *mlx.Array {
			b := &batch.Batch{
				InputIDs:     mlx.NewArrayInt32(ids, []int32{1, int32(len(ids))}),
				SeqOffsets:   []int32{int32(offset)},
				SeqQueryLens: []int32{int32(len(ids))},
			}
			var layers []cache.Layer
			if caches != nil {
				var err error
				layers, err = cache.Batch([][]cache.Cache{caches})
				if err != nil {
					t.Fatal(err)
				}
			}
			hidden, _ := m.Forward(b, layers)
			return m.Unembed(hidden).AsType(mlx.DTypeFloat32)
		}
		checkRows := func(name string, got *mlx.Array, rows [][]float32, from int) {
			mlx.Eval(got)
			values := got.Floats()
			vocab := len(rows[0])
			worst := 0.0
			for i := range got.Dim(1) {
				want := rows[from+i]
				row := values[i*vocab : (i+1)*vocab]
				argmax, refArgmax := 0, 0
				for j := range vocab {
					worst = max(worst, math.Abs(float64(row[j]-want[j])))
					if row[j] > row[argmax] {
						argmax = j
					}
					if want[j] > want[refArgmax] {
						refArgmax = j
					}
				}
				// A different argmax is only wrong when the reference itself
				// separates the two tokens by more than the bf16 tolerance.
				if margin := want[refArgmax] - want[argmax]; margin > 0.1 {
					t.Errorf("%s: position %d argmax %d, reference %d by %.3f", name, from+i, argmax, refArgmax, margin)
				}
			}
			t.Logf("%s: max |logit diff| %.4f", name, worst)
			if worst > 0.15 {
				t.Errorf("%s: max |logit diff| %.4f exceeds 0.15", name, worst)
			}
		}

		check := func(name string, got *mlx.Array, from int) { checkRows(name, got, ref.Logits, from) }
		check("full", forward(ref.IDs, 0, nil), 0)

		// Ranking one query per index block must select the same keys.
		budget := indexScoreBytes
		indexScoreBytes = 1
		check("full, one query per index block", forward(ref.IDs, 0, nil), 0)
		indexScoreBytes = budget

		// A missing GDP convolution is a load error, not a panic.
		for name := range tensors {
			if strings.HasSuffix(name, ".attention.q_conv1d.weight") {
				broken := maps.Clone(tensors)
				delete(broken, name)
				if err := (&Model{cfg: cfg, quant: m.quant}).LoadWeights(broken); err == nil || !strings.Contains(err.Error(), "q_conv1d") {
					t.Errorf("load without %s: %v", name, err)
				}
				break
			}
		}

		// The MTP head's first draft step over the shifted sequence: token i+1
		// with the target's hidden at i, from the reference's hidden states.
		if m.MTP == nil {
			t.Fatal("MTP head not loaded")
		}
		var refHidden *mlx.Array
		for _, arr := range mlx.Load(filepath.Join(dir, "hidden.safetensors")) {
			refHidden = arr
		}
		n := int32(len(ref.IDs) - 1)
		draftCaches := m.SelfDraft().NewCaches()
		layers, err := cache.Batch([][]cache.Cache{draftCaches})
		if err != nil {
			t.Fatal(err)
		}
		hidden, _ := m.SelfDraft().Forward(&batch.Batch{
			InputIDs:     mlx.NewArrayInt32(ref.IDs[1:], []int32{1, n}),
			Hidden:       mlx.SliceStartStop(refHidden, []int32{0, 0, 0}, []int32{1, n, cfg.Dim}),
			SeqOffsets:   []int32{0},
			SeqQueryLens: []int32{n},
		}, nil, layers)
		checkRows("mtp", m.Unembed(hidden).AsType(mlx.DTypeFloat32), ref.MTPLogits, 0)
		for _, c := range draftCaches {
			c.Free()
		}

		caches := m.NewCaches()
		defer func() {
			for _, c := range caches {
				c.Free()
			}
		}()
		check("prefill", forward(ref.IDs[:8], 0, caches), 0)
		for i := 8; i < len(ref.IDs); i++ {
			check("decode", forward(ref.IDs[i:i+1], i, caches), i)
		}
	})
}
