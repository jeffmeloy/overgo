package tokenizer

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestSharedMemoryAddressesAgreeAcrossTokenizersAndChunkBoundaries checks
// the actual encoders and decoders at every visible prefix, including byte
// fragments, then forks a partially decoded prefix and replays both suffixes.
func TestSharedMemoryAddressesAgreeAcrossTokenizersAndChunkBoundaries(t *testing.T) {
	t.Parallel()
	const text = "Cafe\u0301 北京 Foo_bar42(x)かな한"
	prefix := func(visible string, end bool) []MemoryKey {
		var stream MemoryPrefix
		var keys []MemoryKey
		testcheck.NoError(t, stream.Scan(visible, end, func(k MemoryKey) { keys = append(keys, k) }))
		return keys
	}
	full := prefix(text, true)
	terms := []string{"café", "北", "京", "foo_bar42", "x", "か", "な", "한"}
	var want []string
	for i := range terms {
		for n := 1; n <= min(3, i+1); n++ {
			want = append(want, strings.Join(terms[i+1-n:i+1], " "))
		}
	}
	if len(full) != len(want) {
		t.Fatalf("got %v, want %v", full, want)
	}
	for i, k := range full {
		if k.Text != want[i] || k.Order != strings.Count(want[i], " ")+1 || k.Start < 0 || k.End > len(text) || k.Start >= k.End {
			t.Fatalf("key %d: %+v, want %q", i, k, want[i])
		}
	}
	// b2sum -l 256 over 32 zero bytes, order 3, head 0..3 and UTF-8 "café 北 京".
	if k := full[5]; text[k.Start:k.End] != "Cafe\u0301 北京" || k.Hashes([32]byte{}) != [4]uint64{0xbf8432f73c29af0a, 0xd8cc6f7bf6065d69, 0xbd47fe49b4a5eeba, 0x8540861a500e4fa7} {
		t.Fatalf("trigram %+v hashes %x", k, k.Hashes([32]byte{}))
	}
	if len(prefix("Cafe\u0301", false)) != 0 || !slices.Equal(prefix("CAFÉ ", false), []MemoryKey{{0, 5, 1, "café"}}) {
		t.Fatal("word appeared early or lost its accent")
	}
	bpe := &Vocab{Model: "gpt2", Pre: "qwen2", tokenToID: map[string]TokenID{}, mergeRank: map[pair]int{{"C", "a"}: 0}}
	spm := &Vocab{Model: "llama", AddPrefix: true, tokenToID: map[string]TokenID{}}
	add := func(v *Vocab, s string) {
		if _, ok := v.tokenToID[s]; !ok {
			v.tokenToID[s] = TokenID(len(v.Tokens))
			v.Tokens = append(v.Tokens, Token{Text: s, Type: TokenNormal})
		}
	}
	for _, r := range encodeBytes([]byte(text)) {
		add(bpe, string(r))
	}
	add(bpe, "Ca")
	for _, r := range strings.ReplaceAll(text, " ", "▁") {
		add(spm, string(r))
	}
	add(spm, "▁北")
	var lengths []int
	for _, v := range []*Vocab{bpe, spm} {
		ids := testcheck.Must(v.Encode(text, EncodeOptions{}))(t)
		lengths = append(lengths, len(ids))
		var state MemoryPrefix
		var got []MemoryKey
		emit := func(k MemoryKey) { got = append(got, k) }
		for i := range ids {
			visible := testcheck.Must(v.Decode(ids[:i+1], false))(t)
			if !strings.HasPrefix(text, visible) {
				t.Fatalf("%s: %q is not a visible prefix", v.Model, visible)
			}
			testcheck.NoError(t, state.Scan(visible, false, emit))
			if !slices.Equal(got, prefix(visible, false)) {
				t.Fatalf("%s at %q: %v", v.Model, visible, got)
			}
		}
		testcheck.NoError(t, state.Scan(text, true, emit))
		if testcheck.Must(v.Decode(ids, false))(t) != text || !slices.Equal(got, full) {
			t.Fatalf("%s: %v", v.Model, got)
		}
	}
	if lengths[0] == lengths[1] {
		t.Fatal("expected different segmentations")
	}
	for i := 0; i <= len(text); i++ {
		var state MemoryPrefix
		var got []MemoryKey
		emit := func(k MemoryKey) { got = append(got, k) }
		testcheck.NoError(t, state.Scan(text[:i], false, emit))
		saved, n := state, len(got)
		testcheck.NoError(t, state.Scan(text+" ignored", true, emit))
		state, got = saved, got[:n]
		testcheck.NoError(t, state.Scan(text, true, emit))
		if !slices.Equal(got, full) {
			t.Fatalf("rollback at byte %d: %v", i, got)
		}
	}
	var state MemoryPrefix
	var separated []MemoryKey
	emit := func(k MemoryKey) { separated = append(separated, k) }
	for _, visible := range []string{"foo", "foobar", "foobar", "foobarbaz"} {
		testcheck.NoError(t, state.Scan(visible, true, emit))
	}
	if !slices.Equal(separated, []MemoryKey{{0, 3, 1, "foo"}, {3, 6, 1, "bar"}, {6, 9, 1, "baz"}}) {
		t.Fatalf("special or media boundary leaked: %v", separated)
	}
	for _, bad := range []string{"", "foobarbaz\xff", "foobarbaz\xe2"} {
		if state.Scan(bad, true, emit) == nil {
			t.Fatalf("accepted shortened or invalid text %q", bad)
		}
	}
}
