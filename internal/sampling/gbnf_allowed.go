package sampling

import (
	"cmp"
	"encoding/binary"
	"slices"
	"unicode/utf8"
)

// maxGBNFPlaces bounds what gbnfPlaces keeps for a grammar that never comes back to a place, a list nested ever deeper.
const maxGBNFPlaces = 2048

// maxGBNFPlaceKeys bounds the bytes of the keys gbnfPlaces keeps, and with them the stacks they spell, which a place
// holds too at about three times the bytes: a place of a list nested thousands deep holds stacks that long, so their
// number alone let 552 places hold 925 MB. It keeps the stacks near what maxGBNFPlaces lets the answers take.
const maxGBNFPlaceKeys = 16 << 20

// gbnfPrefix is one beginning that a vocabulary's pieces share: the character it adds to a shorter one, how many it has,
// where the longer ones that go on from it end, and the first of the pieces it spells whole.
type gbnfPrefix struct {
	value             rune
	depth, end, first int32
}

// gbnfPiece is a token whose piece spells characters, and how many bytes the piece ends on that only begin another.
type gbnfPiece struct{ token, partial int32 }

// gbnfPrefixes lists the beginnings that a vocabulary's pieces share, each before those that go on from it, and the pieces
// in the same order.
type gbnfPrefixes struct {
	list   []gbnfPrefix
	pieces []gbnfPiece
}

// prefixesOf reads the pieces of a vocabulary. One that is empty or no text is left out: a grammar only allows it where it
// goes on with a character begun before it, or where it ends the text.
func prefixesOf(pieces [][]byte, eos []bool) *gbnfPrefixes {
	type spelled struct {
		gbnfPiece
		runes []rune
	}
	var sorted []spelled
	for token, piece := range pieces {
		if runes, partial, ok := decodeGBNFTokenPiece(nil, piece); ok && len(piece) > 0 && !eos[token] {
			sorted = append(sorted, spelled{gbnfPiece{int32(token), int32(len(partial))}, runes})
		}
	}
	slices.SortFunc(sorted, func(a, b spelled) int {
		return cmp.Or(slices.Compare(a.runes, b.runes), cmp.Compare(a.token, b.token))
	})
	result := &gbnfPrefixes{list: []gbnfPrefix{{}}, pieces: make([]gbnfPiece, len(sorted))}
	open := []int{0} // the beginnings of the last piece, by their length
	keep := func(depth int) {
		for _, index := range open[depth:] {
			result.list[index].end = int32(len(result.list))
		}
		open = open[:depth]
	}
	var last []rune
	for at, piece := range sorted {
		shared := 0
		for shared < len(last) && shared < len(piece.runes) && last[shared] == piece.runes[shared] {
			shared++
		}
		keep(shared + 1)
		for _, value := range piece.runes[shared:] {
			result.list = append(result.list, gbnfPrefix{value: value, depth: int32(len(open)), first: int32(at)})
			open = append(open, len(result.list)-1)
		}
		result.pieces[at] = piece.gbnfPiece
		last = piece.runes
	}
	keep(0)
	return result
}

// whole are the pieces the beginning at index spells whole.
func (p *gbnfPrefixes) whole(index int) []gbnfPiece {
	if index+1 < len(p.list) {
		return p.pieces[p.list[index].first:p.list[index+1].first]
	}
	return p.pieces[p.list[index].first:]
}

// gbnfPlace is a place in a grammar: what may follow there, and where each character leads. The characters between two
// bounds of the ranges that may follow all lead to one place.
type gbnfPlace struct {
	stacks  [][]gbnfSymbol
	from    []rune // where each run of characters that lead alike begins
	next    []*gbnfPlace
	known   []bool
	allowed []uint64 // the tokens the place allows, a bit each, once asked
}

// gbnfPlaces are the places of a grammar one sampler has met. A text comes back to few of them over and over, the inside of
// a string for one, so what a place allows is worked out once.
type gbnfPlaces struct {
	grammar *GBNFGrammar
	met     map[string]*gbnfPlace
	keys    int // the bytes of met's keys
}

// at is the place of these stacks, which are normalized.
func (p *gbnfPlaces) at(stacks [][]gbnfSymbol) *gbnfPlace {
	var key []byte
	for _, stack := range stacks {
		key = binary.LittleEndian.AppendUint32(key, uint32(len(stack)))
		key = append(key, gbnfStackKey(stack)...)
	}
	if place, met := p.met[string(key)]; met {
		return place
	}
	from := []rune{0}
	for _, stack := range stacks {
		if len(stack) == 0 || stack[0].kind != gbnfTerminalSymbol {
			continue
		}
		for _, item := range p.grammar.terminals[stack[0].index].ranges {
			from = append(from, item.low, item.high+1)
		}
	}
	slices.Sort(from)
	from = slices.Compact(from)
	place := &gbnfPlace{stacks: stacks, from: from, next: make([]*gbnfPlace, len(from)), known: make([]bool, len(from))}
	p.met[string(key)] = place
	p.keys += len(key)
	return place
}

// after is where a character leads from a place, nil where the grammar refuses it.
func (p *gbnfPlaces) after(place *gbnfPlace, value rune) (*gbnfPlace, error) {
	run, begins := slices.BinarySearch(place.from, value)
	if !begins {
		run--
	}
	if !place.known[run] {
		stacks, err := p.grammar.acceptRune(place.stacks, value)
		if err != nil {
			return nil, err
		}
		if len(stacks) > 0 {
			place.next[run] = p.at(stacks)
		}
		place.known[run] = true
	}
	return place.next[run], nil
}

// allowed marks the tokens the grammar allows after state, a bit each: those advanceToken takes.
func (p *gbnfPlaces) allowed(state gbnfState) ([]uint64, error) {
	if len(p.met) > maxGBNFPlaces || p.keys > maxGBNFPlaceKeys {
		clear(p.met)
		p.keys = 0
	}
	place := p.at(state.stacks)
	if len(state.partial) == 0 && place.allowed != nil {
		return place.allowed, nil
	}
	allowed := make([]uint64, (len(p.grammar.tokenPieces)+63)/64)
	ask := func(token int) error {
		_, ok, err := p.grammar.advanceToken(state, token)
		if ok {
			allowed[token/64] |= 1 << (token % 64)
		}
		return err
	}
	if len(state.partial) > 0 || slices.ContainsFunc(state.stacks, namesToken) {
		// A character is half spelled, or a token is named here by its number: what a piece spells does not say whether it is
		// allowed. Only a piece that goes on with the character can follow the first.
		for token, piece := range p.grammar.tokenPieces {
			if len(state.partial) > 0 && !p.grammar.eos[token] && (len(piece) == 0 || utf8.RuneStart(piece[0])) {
				continue
			}
			if err := ask(token); err != nil {
				return nil, err
			}
		}
	} else if err := p.walk(place, allowed, ask); err != nil {
		return nil, err
	}
	if len(state.partial) == 0 {
		place.allowed = allowed
	}
	return allowed, nil
}

// namesToken says whether a stack goes on with a token named by its number.
func namesToken(stack []gbnfSymbol) bool {
	return len(stack) > 0 && (stack[0].kind == gbnfTokenSymbol || stack[0].kind == gbnfTokenNotSymbol)
}

// walk marks what the grammar allows from a place, reading each beginning that pieces share once and nothing beyond one it
// refuses.
func (p *gbnfPlaces) walk(place *gbnfPlace, allowed []uint64, ask func(int) error) error {
	for token, ends := range p.grammar.eos {
		if ends {
			if err := ask(token); err != nil {
				return err
			}
		}
	}
	prefixes := p.grammar.prefixes()
	reached := []*gbnfPlace{place} // by how many characters were read
	for index := 0; index < len(prefixes.list); index++ {
		prefix := prefixes.list[index]
		if prefix.depth > 0 {
			next, err := p.after(reached[prefix.depth-1], prefix.value)
			if err != nil {
				return err
			}
			if next == nil {
				index = int(prefix.end) - 1
				continue
			}
			reached = append(reached[:prefix.depth], next)
		}
		for _, piece := range prefixes.whole(index) {
			if piece.partial > 0 {
				spelled := p.grammar.tokenPieces[piece.token]
				if !p.grammar.partialCanMatch(reached[prefix.depth].stacks, spelled[len(spelled)-int(piece.partial):]) {
					continue
				}
			}
			allowed[piece.token/64] |= 1 << (piece.token % 64)
		}
	}
	return nil
}
