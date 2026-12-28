package tokenizer

import (
	"reflect"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/gguftest"
	"overgo/internal/testcheck"
)

func TestByteCodecRoundTrip(t *testing.T) {
	input := []byte{0, '\n', ' ', '!', 0xa0, 0xff}
	encoded := encodeBytes(input)
	decoded := testcheck.Must(decodeBytes(encoded))(t)
	if !reflect.DeepEqual(decoded, input) {
		t.Fatalf("decoded = %v, want %v", decoded, input)
	}
	if encoded != "ĀĊĠ!łÿ" {
		t.Fatalf("encoded = %q, want %q", encoded, "ĀĊĠ!łÿ")
	}
}

func TestEndOfGenerationUsesDeclaredTokenIDs(t *testing.T) {
	vocab := &Vocab{
		Tokens: []Token{{Text: "ordinary"}, {Text: "<eos>"}, {Text: "<end_of_turn>"}},
		EOS:    1,
		EOT:    2,
		EOM:    NullToken,
		FIMPad: NullToken,
		FIMRep: NullToken,
		FIMSep: NullToken,
	}
	if vocab.IsEOG(0) || !vocab.IsEOG(1) || !vocab.IsEOG(2) {
		t.Fatalf("unexpected EOG classification: %v", vocab.EOGTokens())
	}
	if want := []TokenID{1, 2}; !reflect.DeepEqual(vocab.EOGTokens(), want) {
		t.Fatalf("EOG tokens = %v, want %v", vocab.EOGTokens(), want)
	}
}

// TestQwen4PreTokenizerMatchesPublishedSplit checks the split before byte
// encoding in Qwen/Qwen4-35B-A3B c93e56b8 tokenizer-compat/tokenizer.json.
func TestQwen4PreTokenizerMatchesPublishedSplit(t *testing.T) {
	if !supportedPreTokenizer("qwen4") {
		t.Fatal("missing published pre-tokenizer")
	}
	got := preTokenizeFor("qwen4", "WE'RE Cafe\u0301 12345!\r\n  今天")
	want := []string{"WE", "'RE", " Cafe\u0301", " ", "1", "2", "3", "4", "5", "!\r\n", " ", " 今天"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestPreTokenizeQwen2(t *testing.T) {
	tests := []struct {
		text string
		want []string
	}{
		{"Hello world!", []string{"Hello", " world", "!"}},
		{"WE'RE ready", []string{"WE", "'RE", " ready"}},
		{"123", []string{"1", "2", "3"}},
		{"foo  bar", []string{"foo", " ", " bar"}},
		{"a \n  b", []string{"a", " \n", " ", " b"}},
		{"你好，world", []string{"你好", "，world"}},
	}
	for _, test := range tests {
		if got := preTokenizeQwen2(test.text); !reflect.DeepEqual(got, test.want) {
			t.Errorf("preTokenizeQwen2(%q) = %#v, want %#v", test.text, got, test.want)
		}
	}
}

func TestBailingPreTokenizersUseQwen2Segmentation(t *testing.T) {
	for _, pre := range []string{"bailingmoe", "bailingmoe2"} {
		if got, want := preTokenizeFor(pre, "123"), preTokenizeQwen2("123"); !reflect.DeepEqual(got, want) {
			t.Fatalf("pre-tokenizer %q is not mapped to Bailing segmentation", pre)
		}
	}
}

func TestDBRXPreTokenizerUsesLlama3Segmentation(t *testing.T) {
	text := "Hello'S 1234"
	if got, want := preTokenizeFor("dbrx", text), preTokenizeLlama3(text); !reflect.DeepEqual(got, want) {
		t.Fatal("DBRX pre-tokenizer is not mapped to Llama 3 segmentation")
	}
}

// The Llama 3 expression with \p{N}+ takes a number run whole where \p{N}{1,3} takes it three digits at a time, and
// splits every other span as Llama 3 does.
func TestNumberRunsSplitTakesARunWhole(t *testing.T) {
	t.Parallel()
	split, complete, err := CompileBPESplit(bpePatternNumberRuns)
	if err != nil || !complete {
		t.Fatalf("compile = (%v, %v)", complete, err)
	}
	text := "Hello'S 12345678 x9\n\n  ok"
	if got, want := split(text), []string{"Hello", "'S", " ", "12345678", " x", "9", "\n\n", " ", " ok"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("split = %q, want %q", got, want)
	}
	if got, want := preTokenizeLlama3(text), []string{"Hello", "'S", " ", "123", "456", "78", " x", "9", "\n\n", " ", " ok"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Llama 3 split = %q, want %q", got, want)
	}
}

func TestLlama4PreTokenizerUsesGPT4OSegmentation(t *testing.T) {
	got := preTokenizeFor("llama4", "Hello'S 1234!!\n next")
	want := []string{"Hello'S", " ", "123", "4", "!!\n", " next"}
	if len(got) != len(want) {
		t.Fatalf("segments = %q, want %q", got, want)
	}
	for index := range want {
		if got[index] != want[index] {
			t.Fatalf("segment %d = %q, want %q", index, got[index], want[index])
		}
	}
}

func TestPreTokenizeDeepSeekLLM(t *testing.T) {
	tests := []struct {
		text string
		want []string
	}{
		{"Hello world!", []string{"Hello", " world", "!"}},
		{"foo  bar", []string{"foo", " ", " bar"}},
		{"a\n b", []string{"a", "\n", " b"}},
		{"我想在apple工作1314151天～", []string{"我想在", "apple", "工作", "1314151", "天", "～"}},
		{"Cửa Việt", []string{"C", "ử", "a", " Vi", "ệ", "t"}},
		{"x  ", []string{"x", "  "}},
	}
	for _, test := range tests {
		if got := preTokenizeDeepSeekLLM(test.text); !reflect.DeepEqual(got, test.want) {
			t.Errorf("preTokenizeDeepSeekLLM(%q) = %#v, want %#v", test.text, got, test.want)
		}
	}
}

func TestPreTokenizeGPT2(t *testing.T) {
	tests := []struct {
		text string
		want []string
	}{
		{"Hello world!", []string{"Hello", " world", "!"}},
		{"we're 123", []string{"we", "'re", " 123"}},
		{"foo  bar", []string{"foo", " ", " bar"}},
	}
	for _, test := range tests {
		if got := preTokenizeGPT2(test.text); !reflect.DeepEqual(got, test.want) {
			t.Errorf("preTokenizeGPT2(%q) = %#v, want %#v", test.text, got, test.want)
		}
	}
}

func TestLoadEncodeDecodeAndSpecialTokens(t *testing.T) {
	t.Parallel()
	file := &gguf.File{Metadata: []gguf.Metadata{
		scalar("tokenizer.ggml.model", gguf.ValueTypeString, "gpt2"),
		scalar("tokenizer.ggml.pre", gguf.ValueTypeString, "qwen2"),
		array("tokenizer.ggml.tokens", gguf.ValueTypeString, []string{
			"h", "e", "l", "o", "he", "hel", "hell", "hello", "<eos>", "1",
		}),
		array("tokenizer.ggml.token_type", gguf.ValueTypeInt32, []int32{
			1, 1, 1, 1, 1, 1, 1, 1, 3, 1,
		}),
		array("tokenizer.ggml.merges", gguf.ValueTypeString, []string{
			"h e", "he l", "hel l", "hell o",
		}),
		scalar("tokenizer.ggml.eos_token_id", gguf.ValueTypeUint32, uint32(8)),
		scalar("tokenizer.ggml.add_eos_token", gguf.ValueTypeBool, true),
	}}
	vocab := testcheck.Must(Load(file))(t)
	if vocab.Len() != 10 || len(vocab.mergeRank) != 4 {
		t.Fatalf("vocab sizes = %d/%d, want 10/4", vocab.Len(), len(vocab.mergeRank))
	}

	ids := testcheck.Must(vocab.Encode("hello", EncodeOptions{AddSpecial: true}))(t)
	if want := []TokenID{7, 8}; !reflect.DeepEqual(ids, want) {
		t.Fatalf("Encode = %v, want %v", ids, want)
	}
	decoded := testcheck.Must(vocab.Decode(ids, false))(t)
	if decoded != "hello" {
		t.Fatalf("Decode = %q, want hello", decoded)
	}

	ids = testcheck.Must(vocab.Encode("<eos>hello", EncodeOptions{ParseSpecial: true}))(t)
	if want := []TokenID{8, 7}; !reflect.DeepEqual(ids, want) {
		t.Fatalf("special Encode = %v, want %v", ids, want)
	}
}

func TestDecodeDeclaredDNAExtension(t *testing.T) {
	file := &gguf.File{Metadata: []gguf.Metadata{
		scalar("tokenizer.ggml.model", gguf.ValueTypeString, "gpt2"),
		scalar("tokenizer.ggml.pre", gguf.ValueTypeString, "default"),
		array("tokenizer.ggml.tokens", gguf.ValueTypeString, []string{
			"x", "[PAD1]", "[PAD2]", "[PAD3]", "[PAD4]", "[PAD5]", "[PAD6]", "[PAD7]", "[PAD8]", "[PAD9]",
		}),
		array("tokenizer.ggml.token_type", gguf.ValueTypeInt32, []int32{1, 5, 5, 5, 5, 5, 5, 5, 5, 5}),
		array("tokenizer.ggml.merges", gguf.ValueTypeString, []string{}),
		scalar(MetadataDNAK, gguf.ValueTypeUint32, uint32(1)),
		scalar(MetadataDNAStartID, gguf.ValueTypeUint32, uint32(1)),
		scalar(MetadataDNAVocabulary, gguf.ValueTypeUint32, uint32(9)),
		array(MetadataDNASpecialTokens, gguf.ValueTypeString, []string{"<dna>", "</dna>", "<oov>"}),
		scalar(MetadataDNAAutoTags, gguf.ValueTypeBool, false),
	}}
	vocab := testcheck.Must(Load(file))(t)
	decoded := testcheck.Must(vocab.Decode([]TokenID{1, 2, 3, 4, 5, 6, 7, 8, 9}, false))(t)
	if decoded != "<dna></dna><oov>ATCG" {
		t.Fatalf("DNA extension decode = %q", decoded)
	}
}

func TestGemma4RawBPEAndNewlines(t *testing.T) {
	file := &gguf.File{Metadata: []gguf.Metadata{
		scalar("tokenizer.ggml.model", gguf.ValueTypeString, "gemma4"),
		array("tokenizer.ggml.tokens", gguf.ValueTypeString, []string{
			"<bos>", "\u2581", "h", "i", "\u2581hi", "\n\n", "<0xC3>", "<0xA9>", "<turn|>",
		}),
		array("tokenizer.ggml.token_type", gguf.ValueTypeInt32, []int32{
			3, 1, 1, 1, 1, 1, 6, 6, 3,
		}),
		array("tokenizer.ggml.merges", gguf.ValueTypeString, []string{
			"\u2581 h", "\u2581h i",
		}),
		scalar("tokenizer.ggml.bos_token_id", gguf.ValueTypeUint32, uint32(0)),
		scalar("tokenizer.ggml.add_bos_token", gguf.ValueTypeBool, true),
		scalar("tokenizer.ggml.eot_token_id", gguf.ValueTypeUint32, uint32(8)),
	}}
	vocab := testcheck.Must(Load(file))(t)
	ids := testcheck.Must(vocab.Encode(" hi\n\né", EncodeOptions{AddSpecial: true}))(t)
	if want := []TokenID{0, 4, 5, 6, 7}; !reflect.DeepEqual(ids, want) {
		t.Fatalf("Gemma 4 Encode = %v, want %v", ids, want)
	}
	decoded := testcheck.Must(vocab.Decode(ids, false))(t)
	if decoded != " hi\n\né" {
		t.Fatalf("Gemma 4 Decode = %q", decoded)
	}
	if !vocab.IsEOG(8) {
		t.Fatal("Gemma 4 turn token is not EOG")
	}
}

func TestLoadRejectsDuplicateTokens(t *testing.T) {
	file := &gguf.File{Metadata: []gguf.Metadata{
		scalar("tokenizer.ggml.model", gguf.ValueTypeString, "gpt2"),
		scalar("tokenizer.ggml.pre", gguf.ValueTypeString, "default"),
		array("tokenizer.ggml.tokens", gguf.ValueTypeString, []string{"x", "x"}),
		array("tokenizer.ggml.merges", gguf.ValueTypeString, []string{"x x"}),
	}}
	if _, err := Load(file); err == nil {
		t.Fatal("Load accepted duplicate tokens")
	}
}

func TestLoadDeclaredFIMMetadata(t *testing.T) {
	file := &gguf.File{Metadata: []gguf.Metadata{
		scalar("tokenizer.ggml.model", gguf.ValueTypeString, "gpt2"),
		scalar("tokenizer.ggml.pre", gguf.ValueTypeString, "default"),
		array("tokenizer.ggml.tokens", gguf.ValueTypeString, []string{
			"x",
			"<|fim_prefix|>",
			"<|fim_suffix|>",
			"<|fim_middle|>",
			"<|fim_pad|>",
			"<|fim_repo|>",
			"<|file_sep|>",
			"<legacy-prefix>",
		}),
		array("tokenizer.ggml.token_type", gguf.ValueTypeInt32, []int32{
			1, 1, 1, 1, 1, 1, 1, 1,
		}),
		array("tokenizer.ggml.merges", gguf.ValueTypeString, []string{}),
		scalar("tokenizer.ggml.fim_pre_token_id", gguf.ValueTypeUint32, uint32(1)),
		scalar("tokenizer.ggml.fim_suf_token_id", gguf.ValueTypeUint32, uint32(2)),
		scalar("tokenizer.ggml.fim_mid_token_id", gguf.ValueTypeUint32, uint32(3)),
		scalar("tokenizer.ggml.fim_pad_token_id", gguf.ValueTypeUint32, uint32(4)),
		scalar("tokenizer.ggml.fim_rep_token_id", gguf.ValueTypeUint32, uint32(5)),
		scalar("tokenizer.ggml.fim_sep_token_id", gguf.ValueTypeUint32, uint32(6)),
	}}
	vocab := testcheck.Must(Load(file))(t)
	if vocab.FIMPre != 1 ||
		vocab.FIMSuf != 2 ||
		vocab.FIMMid != 3 ||
		vocab.FIMPad != 4 ||
		vocab.FIMRep != 5 ||
		vocab.FIMSep != 6 {
		t.Fatalf(
			"FIM IDs = pre:%d suf:%d mid:%d pad:%d rep:%d sep:%d",
			vocab.FIMPre,
			vocab.FIMSuf,
			vocab.FIMMid,
			vocab.FIMPad,
			vocab.FIMRep,
			vocab.FIMSep,
		)
	}
	if !vocab.IsEOG(4) || !vocab.IsEOG(5) || !vocab.IsEOG(6) {
		t.Fatal("FIM pad/repository/separator tokens were not promoted to EOG")
	}
}

func scalar(key string, kind gguf.ValueType, data any) gguf.Metadata {
	return gguftest.Metadata(key, kind, data)
}

func array(key string, kind gguf.ValueType, data any) gguf.Metadata {
	return gguftest.Array(key, kind, data)
}

func TestTekkenSplit(t *testing.T) {
	for _, name := range []string{"pixtral", "tekken"} {
		policy := preTokenizers[name]
		if !policy.addBOS || !policy.ignoreMerges {
			t.Fatalf("%s lost the default BOS or whole-piece lookup", name)
		}
		got := policy.split("HTTPServer camelCase WE'RE 1234!!\r\n/ café\u0301")
		want := []string{"HTTPServer", " camel", "Case", " WE", "'RE", " ", "1", "2", "3", "4", "!!\r\n/", " café\u0301"}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("%s split %q, want %q", name, got, want)
		}
	}
}
