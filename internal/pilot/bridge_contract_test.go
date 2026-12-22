package pilot

import (
	"bytes"
	"testing"

	"overgo/internal/binaryschema"
	"overgo/internal/evaluation"
	"overgo/internal/testcheck"
)

// The last sealed inventory (9fffd786) has ten independent MOSS families.
// Score both questions on both directions. Neither the second direction
// nor the photo answer increases the spatial sample size. A different
// recipe needs its own unspent families, never the MOSS answers.
const bridgeFamilies = 10

// bridgeTieBreak applies separately against native and the frozen server.
// The cost arguments are matched readings relative to the control, with
// zero inside repeat noise, negative better. Cold load and peak device
// bytes have equal priority. Warm time breaks a tie only if both tie.
func bridgeTieBreak(spatial, photo, reverse evaluation.PresetVerdict, noise [2]uint64, cold, peak, warm int) bool {
	for i, v := range []evaluation.PresetVerdict{spatial, photo} {
		if v.Media != bridgeFamilies || v.Wins+v.Losses+v.Ties != 2*bridgeFamilies || !v.Admitted || v.Losses > noise[i] {
			return false
		}
	}
	// Compare correct captions against deliberately reversed ones. The
	// photo question is unchanged. A blind judge cannot qualify a bridge.
	if reverse.Media != bridgeFamilies || reverse.Wins+reverse.Losses+reverse.Ties != 2*bridgeFamilies || !reverse.Gained() {
		return false
	}
	if cold > 0 || peak > 0 || warm > 0 {
		return false
	}
	return cold < 0 || peak < 0 || warm < 0
}

func TestEncoderBridgeRule7AndCacheContract(t *testing.T) {
	t.Parallel()
	// Freeze separate minimum detectable strict-win effects before any draw.
	for _, name := range []string{"spatial", "photo"} {
		p := evaluation.SignPower(bridgeFamilies)
		if p.Wins != 9 {
			t.Fatalf("%s: changed family power %+v", name, p)
		}
		t.Logf("%s: %d families, %d wins, excess win probability %.5f at power %.2f, alpha %.2f", name, p.Pairs, p.Wins, p.MDE, p.Power, p.Alpha)
	}
	same := map[string]int64{}
	sensitive := map[string]int64{}
	for _, family := range []string{"a", "b", "c", "d", "e", "f", "g", "h", "i", "j"} {
		same[family] = 0
		sensitive[family] = 2
	}
	tie := evaluation.GroupedPresetVerdict("tie", 0, 0, 2*bridgeFamilies, same)
	reverse := evaluation.GroupedPresetVerdict("correct vs swapped", 2*bridgeFamilies, 0, 0, sensitive)
	loss := tie
	loss.Losses++
	loss.Ties--
	var quiet [2]uint64
	if !bridgeTieBreak(tie, tie, reverse, quiet, -1, 0, 0) || !bridgeTieBreak(tie, tie, reverse, quiet, 0, -1, 0) || !bridgeTieBreak(tie, tie, reverse, quiet, 0, 0, -1) ||
		bridgeTieBreak(tie, tie, reverse, quiet, 0, 0, 0) || bridgeTieBreak(tie, tie, reverse, quiet, 1, 0, -1) || bridgeTieBreak(tie, tie, tie, quiet, -1, -1, -1) ||
		bridgeTieBreak(tie, loss, reverse, [2]uint64{1, 0}, -1, -1, -1) || bridgeTieBreak(loss, tie, reverse, [2]uint64{0, 1}, -1, -1, -1) {
		t.Fatal("cost erased an answer loss, absent sensitivity or a primary regression, or a real efficiency win was missed")
	}
	// Exercise the actual template crossing. The suffix token is identical,
	// but its hidden row follows different prompts and must remain projected.
	_, requests := pilotFixture(t)
	data := pilotData{requests: requests}
	data.native.Cost.Width = 1
	rows := binaryschema.LittleEndian.Float32s
	for i := range 1 + len(requests.Fit) + len(requests.Development) {
		data.native.Matrices = append(data.native.Matrices, rows([]float32{1, float32(i), -float32(i)}))
	}
	projected := [][]byte{rows([]float32{0, 0, 0}), rows([]float32{0, 5, 6})}
	got := testcheck.Must(data.cachedNative(projected))(t)
	if !bytes.Equal(got[1], rows([]float32{1, 5, 6})) {
		t.Fatal("cache replaced a contextual row")
	}
	data.native.Matrices[2][0] ^= 1
	if _, err := data.cachedNative(projected); err == nil {
		t.Fatal("cached a varying prefix")
	}
}
