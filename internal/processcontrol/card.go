package processcontrol

import (
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"overgo/internal/envsetting"
)

// CardClaimEnvironment carries, to a process and the processes it starts, the card memory in bytes the process
// claims while it holds the card: its recorded peak (card-shared/do). A taker of the card that states a claim holds
// the card beside others while their claims fit it, and when no other run holds parts it can grow up to the whole card.
// A run that is timed, or whose peak nobody has recorded, states none and holds the card alone, which is how its peak
// comes to be measured. A legacy holder running without the parts protocol holds the card's turn until it exits, so
// newer takers wait on the turn while it runs.
const CardClaimEnvironment = "OVERGO_CARD_CLAIM"

// ShareSetting is the setting, for the environment of a process to be started, by which the process shares the card:
// the least claim, which holds the least of the card's parts. A share grows with what its process loads
// (HoldCardMemory), so a starter that knows no peak of the process states this one.
func ShareSetting() string { return CardClaimEnvironment + "=1" }

// cardUnits is how many parts a shared card's memory is held in, each a lock of the system's that its holder's end
// gives back: a claim is held as whole parts, and the card alone as all of them. It is under the 64 locks the system
// waits on at once.
const cardUnits = 48

// cardNeed is the parts of a card of capacity bytes a taker holds: its claim in whole parts and one to spare, and
// every part where it claims nothing, where the card's size is not known, or where the claim leaves none.
func cardNeed(claim, capacity uint64) int {
	unit := capacity / cardUnits
	if claim == 0 || unit == 0 || (claim-1)/unit+2 >= cardUnits {
		return cardUnits
	}
	return int((claim-1)/unit) + 2
}

// sharedCards are the cards this process holds a place on through TakeCard that it would give up, by their turns'
// names: a share's holder holds no turn, and reads from them whether a run waits for parts it holds (TurnWaited).
func sharedCards() []string {
	cardMu.Lock()
	defer cardMu.Unlock()
	var names []string
	for name, hold := range cardHolds {
		if hold.took() && hold.give != nil {
			names = append(names, name)
		}
	}
	return names
}

// cardClaim reads the claim this process states (CardClaimEnvironment), none where it states none.
func cardClaim() (uint64, error) {
	stated := envsetting.Neutral(CardClaimEnvironment, "states the card memory a run holds, by which runs share the card: what a run computes is as it was")
	if stated == "" {
		return 0, nil
	}
	claim, err := strconv.ParseUint(stated, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("processcontrol: %s is %q, want a count of bytes", CardClaimEnvironment, stated)
	}
	return claim, nil
}

// cardPlace is a process's place on a card (takeCardPlace).
type cardPlace struct {
	// give gives the place up, and is nil where the place is the holder's that started this process.
	give func() error
	// parts are the parts of the card the process holds itself, nil where it holds none.
	parts *cardParts
	// shared says the place is a share, the process's own or its starter's, so the process's memory is held to the
	// parts it holds itself (HoldCardMemory).
	shared bool
	// carry is the parts a delegating share holder (TakeCardShare) holds on the card strictly for its child processes,
	// credited toward a child's HoldCardMemory demand so a lone child can use all cardUnits parts on an idle card.
	carry int
	// refused says whether a process under the share was refused memory since it was last asked, and is nil where
	// the place is no share of the process's own (CardRefused).
	refused func() (bool, error)
}

// cardHold is this process's hold of a card it takes through TakeCard: the holds taken on it, its place, and the
// card's size as its taker gave it.
type cardHold struct {
	holds    int
	taken    chan struct{}
	err      error
	capacity uint64
	// memory orders the takings of parts for the process's memory and the giving up of its place.
	memory   sync.Mutex
	gone     bool
	released func()
	cardPlace
}

// giveUp gives the hold's parts back and then its place up.
func (hold *cardHold) giveUp() error {
	hold.memory.Lock()
	defer hold.memory.Unlock()
	hold.gone = true
	var result error
	if hold.parts != nil {
		result = hold.parts.release()
	}
	if hold.give != nil {
		result = errors.Join(result, hold.give())
	}
	if result == nil && hold.released != nil {
		hold.released()
	}
	return result
}

// cardParts are the parts of a card one process holds, on the thread that took them (holdCardParts).
type cardParts struct {
	asks    chan cardAsk
	leaving chan struct{}
	// release gives every part back.
	release func() error
}

// cardAsk asks the thread that holds a process's parts to hold want of them in all, and cardAnswer is how many it
// holds once it has taken those that were free.
type (
	cardAsk struct {
		want   int
		answer chan cardAnswer
	}
	cardAnswer struct {
		held int
		err  error
	}
)

// hold takes the free parts the process lacks of want, at once and with no wait, and answers how many it holds: want
// or more, or as many as before where those it lacks are other runs', since it takes all it lacks or none.
func (parts *cardParts) hold(want int) (int, error) {
	answer := make(chan cardAnswer, 1)
	select {
	case parts.asks <- cardAsk{want: want, answer: answer}:
		got := <-answer
		return got.held, got.err
	case <-parts.leaving:
		return 0, errors.New("processcontrol: the parts of the card were given back")
	}
}

// ErrCardShare is the refusal of memory past a share of the card: the parts it would take are other runs'.
var ErrCardShare = errors.New("the card's other runs hold the memory")

// HoldCardMemory holds this process's place on the card named to live bytes of the card's memory, before the process
// allocates up to them (card-held/grow). A process that holds a share, or that a share's holder started, holds live in
// whole parts and one to spare: it takes the free parts it lacks at once, with no wait, and is refused (ErrCardShare)
// and takes none where they are other runs', so no share takes memory another counts on and no claim has to be right.
// The parts stay the process's own until it gives its place up, so what it reached once it can reach again. A process
// that holds the whole card, or rides its holder's place, is held to nothing here.
func HoldCardMemory(name string, live uint64) error {
	cardMu.Lock()
	hold := cardHolds[name]
	cardMu.Unlock()
	if hold == nil {
		return nil
	}
	select {
	case <-hold.taken:
	default:
		return nil
	}
	unit := hold.capacity / cardUnits
	if hold.err != nil || !hold.shared || unit == 0 || live == 0 {
		return nil
	}
	want := cardUnits
	if whole := (live-1)/unit + 2; whole < cardUnits {
		want = int(whole)
	}
	need := max(0, want-hold.carry)
	if need == 0 {
		return nil
	}
	hold.memory.Lock()
	defer hold.memory.Unlock()
	if hold.gone {
		return nil
	}
	if hold.parts == nil {
		// A process its share's holder started takes the first parts of its own.
		parts, err := holdCardParts(name, 0, io.Discard)
		if err != nil {
			return err
		}
		hold.parts = parts
	}
	held, err := hold.parts.hold(need)
	if err != nil {
		return err
	}
	if held < need {
		// The share's holder reads the refusal: it is of memory another run holds, and says nothing of the work.
		return errors.Join(fmt.Errorf("%d bytes of the card %s are %d of its %d parts and this process holds %d: %w", live, name, want, cardUnits, held+hold.carry, ErrCardShare),
			NoteCardRefusal(name))
	}
	return nil
}

var (
	cardMu    sync.Mutex
	cardHolds = map[string]*cardHold{}
)

// TakeCard takes the turn named, a graphics card's (driver.CardTurn), for a process whose card holds capacity bytes;
// a capacity of none asks for the card alone. A turn that is no card's is taken as TakeTurn takes it. A card's turn is
// the gate every taker passes in order, and the card's memory is held in parts beside it: a taker holds the turn while it takes its parts, waiting there for the runs that hold them to end,
// so the takers behind it wait their turn; one that takes the whole card keeps the turn with every part to its end,
// as it kept the turn alone; one that takes a share gives the turn back for the next and keeps its parts, so shares
// that fit run together and a taker of the whole card behind them waits for them all and holds off those after it.
// A process its holder started rides its place, as with TakeTurn, and later holds in one process share its place.
func TakeCard(name string, capacity uint64, purpose string, output io.Writer) (func() error, error) {
	return (TurnRequest{Purpose: purpose, Output: output}).TakeCard(name, capacity)
}

// TakeCard holds the card for the request, checking it before queueing for a new turn.
func (r TurnRequest) TakeCard(name string, capacity uint64) (func() error, error) {
	if !strings.HasPrefix(name, CardTurnPrefix) {
		return r.takeTurn(name)
	}
	claim, err := cardClaim()
	if err != nil {
		return nil, err
	}
	release, _, err := r.holdCard(name, capacity, cardNeed(claim, capacity), false, cardRecord())
	return release, err
}

// leastParts are the parts of the card held by a taker that states the least claim (ShareSetting), and by a holder
// whose work runs in processes it starts (TakeCardShare): each of those holds what it loads in parts of its own.
const leastParts = 2

// TakeCardShare takes a share of the card named for a holder whose work on it nothing times and runs in processes it
// starts, a commit's tests on the card (card-held/lanes): it holds the least of the card's parts for its children, and
// each process it starts holds any further memory it loads in parts of its own (HoldCardMemory), so the work runs
// beside a served model and beside another commit's tests while another GPU user is active, and grows freely up to the
// whole card when no other run holds parts. Timed or exclusive runs hold the card's turn and all parts alone. Where its
// own starter holds the card it rides that place. It says whether the place is a share of its own: the holder of one
// reads whether a process under it was refused memory (CardRefused), which says nothing of the work, and runs the work
// again with the whole card.
func (r TurnRequest) TakeCardShare(name string) (release func() error, shared bool, err error) {
	if !strings.HasPrefix(name, CardTurnPrefix) {
		release, err := r.takeTurn(name)
		return release, false, err
	}
	return r.holdCard(name, 0, leastParts, true, cardRecord())
}

func cardRecord() string {
	if testing.Testing() {
		return ""
	}
	return cardUsePath()
}

// heldCard is this process's hold of the card named once it is taken, nil where it holds none.
func heldCard(name string) *cardHold {
	cardMu.Lock()
	hold := cardHolds[name]
	cardMu.Unlock()
	if hold == nil || !hold.took() {
		return nil
	}
	return hold
}

// took says the hold's taking has ended and took the card: one whose taking failed holds nothing, and its takers were
// given the failure as they waited for it.
func (hold *cardHold) took() bool {
	select {
	case <-hold.taken:
		return hold.err == nil
	default:
		return false
	}
}

// CardRefused says whether a process under the share of the card named that this process holds was refused memory
// since it was last asked: the share's own process or one it started (NoteCardRefusal). A process that holds the
// whole card, or no place of its own, reads none.
func CardRefused(name string) (bool, error) {
	hold := heldCard(name)
	if hold == nil || hold.refused == nil {
		return false, nil
	}
	return hold.refused()
}

// NoteCardRefusal says, to the holder of the share of the card named that this process is under, that the process
// was refused memory of the card: its own share's, or the share's of the holder that started it, and why it could
// not. A process under no share says nothing.
func NoteCardRefusal(name string) error {
	hold := heldCard(name)
	if hold == nil || !hold.shared {
		return nil
	}
	holder := uint32(os.Getpid())
	if hold.give == nil {
		holder = heldTurns()[name]
	}
	if holder == 0 {
		return nil
	}
	return sayRefused(name, holder)
}

// holdCard takes this process's place on the card named, need of its parts where the place is its own, and says
// whether the place is a share of its own.
func (r TurnRequest) holdCard(name string, capacity uint64, need int, carry bool, record string) (release func() error, shared bool, err error) {
	cardMu.Lock()
	hold, placed := cardHolds[name]
	if !placed {
		hold = &cardHold{taken: make(chan struct{})}
		cardHolds[name] = hold
	}
	hold.holds++
	cardMu.Unlock()
	if !placed {
		hold.capacity = capacity
		hold.cardPlace, hold.err = r.takeCardPlace(name, need, carry)
		// One interval per owner, after queueing and acquiring all requested parts.
		// A child riding that place has no give, and nested takes share the last release.
		if hold.err == nil && hold.give != nil && !r.Check && record != "" {
			hold.released = recordCardUse(record, name)
		}
		close(hold.taken)
	}
	<-hold.taken
	leave := func() (last bool) {
		cardMu.Lock()
		defer cardMu.Unlock()
		if hold.holds--; hold.holds > 0 {
			return false
		}
		if cardHolds[name] == hold {
			delete(cardHolds, name)
		}
		return true
	}
	if hold.err != nil {
		leave()
		return nil, false, hold.err
	}
	return sync.OnceValue(func() error {
		if !leave() {
			return nil
		}
		return hold.giveUp()
	}), hold.shared && hold.give != nil, nil
}

// shareTurn names, among the turns a process hands to those it starts (envsetting.TurnEnvironment), that its place on
// the card named is a share: a process that rides the place reads so that its memory is held to parts it takes itself,
// where one that rides a holder of the whole card is held to nothing.
func shareTurn(name string) string { return name + "#share" }

// shareCarryTurn names, among the turns a delegating share holder (TakeCardShare) hands to its children, that the
// holder itself allocates no device memory and its leastParts reservation is credited toward its child's demand.
func shareCarryTurn(name string) string { return name + "#carry" }

// takeCardPlace gives this process its place on a card: its holder's, where the holder started it, and
// nothing to give up, else need parts of the card, taken while it holds the turn.
func (r TurnRequest) takeCardPlace(name string, need int, carry bool) (cardPlace, error) {
	if rides, err := ridesTurn(name); err != nil || rides {
		held := heldTurns()
		shared := rides && held[shareTurn(name)] == held[name]
		carried := 0
		if shared && held[shareCarryTurn(name)] == held[name] {
			carried = leastParts
		}
		return cardPlace{shared: shared, carry: carried}, err
	}
	gate, err := r.takeTurn(name)
	if err != nil {
		return cardPlace{}, err
	}
	parts, err := holdCardParts(name, need, r.Output)
	if err != nil {
		return cardPlace{}, errors.Join(err, gate())
	}
	if need >= cardUnits {
		return cardPlace{give: gate, parts: parts}, nil
	}
	// A share gives the turn back and stays on record where the turn's holder is: its children ride it, and a reader
	// of the card's holders finds it.
	if err := gate(); err != nil {
		return cardPlace{}, errors.Join(err, parts.release())
	}
	record := turnRecord{Name: name, Process: uint32(os.Getpid()), Purpose: r.Purpose + ", sharing the card", Since: time.Now()}
	_, unrecord, err := recordTurn(name, record)
	if err != nil {
		return cardPlace{}, errors.Join(err, parts.release())
	}
	// The share's holder reads whether a process under it was refused memory, its own or one it started.
	refused, closed, err := openRefusals(name)
	if err != nil {
		return cardPlace{}, errors.Join(err, unrecord(), parts.release())
	}
	give := func() error {
		var carryErr error
		if carry {
			carryErr = setHeldTurn(shareCarryTurn(name), false)
		}
		return errors.Join(carryErr, setHeldTurn(shareTurn(name), false), setHeldTurn(name, false), unrecord(), closed())
	}
	var setCarry error
	if carry {
		setCarry = setHeldTurn(shareCarryTurn(name), true)
	}
	if err := errors.Join(setHeldTurn(name, true), setHeldTurn(shareTurn(name), true), setCarry); err != nil {
		return cardPlace{}, errors.Join(err, give(), parts.release())
	}
	return cardPlace{give: give, parts: parts, shared: true, refused: refused}, nil
}
