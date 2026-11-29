package processcontrol

import (
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"overgo/internal/envsetting"
)

// CardClaimEnvironment carries, to a process and the processes it starts, the card memory in bytes the process
// claims while it holds the card: its recorded peak (card-shared/do). A taker of the card that states a claim holds
// the card beside others while their claims fit it. A run that is timed, or whose peak nobody has recorded, states
// none and holds the card alone, which is how its peak comes to be measured. Whether a taker shares depends on its
// claim alone and on no setting of the taking: every taker holds its parts of the card, the whole card's among them,
// so two programs of this code never hold the card at odds. A program from before this code holds the turn and no
// part, and would stand beside a share; so nothing states a claim until every checkout that uses the card holds this
// code (card-claims).
const CardClaimEnvironment = "OVERGO_CARD_CLAIM"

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
		select {
		case <-hold.taken:
			if hold.err == nil && hold.give != nil {
				names = append(names, name)
			}
		default:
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

// cardHold is this process's hold of a card it takes through TakeCard: the holds taken on it and how the place is
// given up once none is left.
type cardHold struct {
	holds int
	taken chan struct{}
	give  func() error
	err   error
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
	if !strings.HasPrefix(name, CardTurnPrefix) {
		return TakeTurn(name, purpose, output)
	}
	claim, err := cardClaim()
	if err != nil {
		return nil, err
	}
	cardMu.Lock()
	hold, placed := cardHolds[name]
	if !placed {
		hold = &cardHold{taken: make(chan struct{})}
		cardHolds[name] = hold
	}
	hold.holds++
	cardMu.Unlock()
	if !placed {
		hold.give, hold.err = takeCardPlace(name, cardNeed(claim, capacity), purpose, output)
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
		return nil, hold.err
	}
	return sync.OnceValue(func() error {
		if !leave() || hold.give == nil {
			return nil
		}
		return hold.give()
	}), nil
}

// takeCardPlace gives this process its place on a card: its holder's, where the holder started it, and
// nothing to give up, else need parts of the card, taken while it holds the turn.
func takeCardPlace(name string, need int, purpose string, output io.Writer) (give func() error, err error) {
	if rides, err := ridesTurn(name); err != nil || rides {
		return nil, err
	}
	gate, err := TakeTurn(name, purpose, output)
	if err != nil {
		return nil, err
	}
	parts, err := holdCardParts(name, need, output)
	if err != nil {
		return nil, errors.Join(err, gate())
	}
	if need >= cardUnits {
		return func() error { return errors.Join(parts(), gate()) }, nil
	}
	// A share gives the turn back and stays on record where the turn's holder is: its children ride it, and a reader
	// of the card's holders finds it.
	if err := gate(); err != nil {
		return nil, errors.Join(err, parts())
	}
	record := turnRecord{Name: name, Process: uint32(os.Getpid()), Purpose: purpose + ", sharing the card", Since: time.Now()}
	_, unrecord, err := recordTurn(name, record)
	if err != nil {
		return nil, errors.Join(err, parts())
	}
	if err := setHeldTurn(name, true); err != nil {
		return nil, errors.Join(err, unrecord(), parts())
	}
	return func() error { return errors.Join(setHeldTurn(name, false), unrecord(), parts()) }, nil
}
