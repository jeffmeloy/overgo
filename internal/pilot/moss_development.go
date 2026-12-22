package pilot

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/strictjson"
)

// MOSSDevelopment binds the population before the native baseline has been judged.
// Only development questions can be rendered. The other roles contribute digests.
type MOSSDevelopment struct {
	ID         artifact.ID       `json:"id"`
	Native     SliceModel        `json:"native"`
	Kernels    artifact.ID       `json:"kernels"`
	Families   map[string]int    `json:"families"`
	Draws      []DevelopmentDraw `json:"draws"`
	inputs     ControlSliceInputs
	comparison []DevelopmentDraw
}

// DevelopmentDraw uses the same noise on opposite relations and separate noise from either search.
type DevelopmentDraw struct {
	Family string              `json:"family"`
	Seed   uint64              `json:"seed"`
	Item   evaluation.TIFAItem `json:"item"`
}

// PrepareMOSSDevelopment checks the exact local TIFA v1.0 source before reading any caption.
// Yushi-Hu/tifa's benchmark instructions and root Apache-2.0 licence at the
// pinned revision cover this local benchmark. No original pictures are used.
func PrepareMOSSDevelopment(path string, roots dataroot.Roots) (MOSSDevelopment, error) {
	panel, err := loadMOSSDevelopment(path, roots)
	// Neither a renderer nor its caller receives non-development cases.
	panel.inputs.Cases = nil
	panel.comparison = nil
	return panel, err
}

// loadMOSSDevelopment reconstructs the private input for a freeze from its approved source.
func loadMOSSDevelopment(path string, roots dataroot.Roots) (MOSSDevelopment, error) {
	in, rows, err := approvedTIFA(path, roots)
	if err != nil {
		return MOSSDevelopment{}, err
	}
	// A live MOSS freeze binds the current kernels. Counting historical
	// exclusions only needs the original control identity and source.
	const manifest = "kernels/manifest.json"
	if id, err := artifact.IdentifyFile(artifact.KindFile, manifest); err != nil || id != in.Kernels {
		return MOSSDevelopment{}, errors.Join(fmt.Errorf("evaluation: changed control input %s", manifest), err)
	}
	return pairMOSSDevelopment(in, rows)
}

func approvedTIFA(path string, roots dataroot.Roots) (ControlSliceInputs, []evaluation.TIFARow, error) {
	var in ControlSliceInputs
	if err := strictjson.DecodeBytes(mossControlSliceJSON, &in); err != nil {
		return in, nil, err
	}
	if len(in.Sources) != 1 || in.Sources[0].Name != evaluation.TIFASource {
		return in, nil, errors.New("evaluation: missing TIFA source")
	}
	src := in.Sources[0]
	data, err := os.ReadFile(dataroot.ReadPath(path))
	if err != nil {
		return in, nil, err
	}
	if src.Content.Kind() != artifact.KindFile || src.Content.DigestHex() != artifact.SHA256Hex(data) {
		return in, nil, errors.New("evaluation: TIFA content differs from approved source")
	}
	license := roots.References("tifa", src.Revision, "LICENSE")
	if id, err := artifact.IdentifyFile(artifact.KindFile, license); err != nil || id != src.Licence {
		return in, nil, errors.Join(fmt.Errorf("evaluation: changed control input %s", license), err)
	}
	var rows []evaluation.TIFARow
	if err := json.Unmarshal(data, &rows); err != nil {
		return in, nil, err
	}
	return in, rows, nil
}

// oppositeTIFA keeps only source-written reversals of a single relation with
// the same alternatives. A constant answer letter cannot solve both halves.
func oppositeTIFA(a, b evaluation.TIFARow) (bool, bool) {
	if a.Answer == b.Answer || !slices.Equal(slices.Sorted(slices.Values(a.Choices)), slices.Sorted(slices.Values(b.Choices))) {
		return false, false
	}
	for _, axis := range [][2]string{{"left", "right"}, {"above", "below"}} {
		if strings.TrimSuffix(a.Answer, " to") == axis[0] && strings.TrimSuffix(b.Answer, " to") == axis[1] &&
			strings.Contains(a.Caption, " "+axis[0]+" ") && strings.Replace(a.Caption, " "+axis[0]+" ", " "+axis[1]+" ", 1) == b.Caption {
			return true, axis[0] == "above"
		}
	}
	return false, false
}

func paintSkillPair(id, caption string) string {
	objects, _, ok := strings.Cut(caption, ";")
	first, second, pair := strings.Cut(strings.TrimPrefix(objects, "a photo of "), " and ")
	if !ok || !pair || !strings.HasPrefix(id, "paintskill_") {
		return ""
	}
	return min(first, second) + " and " + max(first, second)
}

// pairMOSSDevelopment selects one opposite pair per object combination before
// splitting. Vertical reversals are protected because fewer of the pinned
// PaintSkill captions specify above or below than left or right.
func pairMOSSDevelopment(in ControlSliceInputs, rows []evaluation.TIFARow) (MOSSDevelopment, error) {
	source := in.Sources[0]
	excluded := map[string]bool{}
	for _, id := range source.Excluded {
		excluded[id] = true
	}
	photo := map[string]evaluation.TIFARow{}
	spatial := map[string][]evaluation.TIFARow{}
	used := map[string]bool{}
	for _, row := range rows {
		objects := paintSkillPair(row.ID, row.Caption)
		if objects == "" {
			continue
		}
		if excluded[row.ID] {
			used[objects] = true
		}
		if row.Question == "" || !slices.Contains(row.Choices, row.Answer) || len(row.Choices) < evaluation.TIFAMinimumChoices || len(row.Choices) > len(evaluation.TIFALetters) {
			continue
		}
		switch row.Category {
		case "attribute":
			if row.Question == "is this a photo?" && row.Answer == "yes" && slices.Contains(row.Choices, "no") {
				photo[row.ID] = row
			}
		case "spatial":
			if len(row.Choices) > evaluation.TIFAMinimumChoices {
				spatial[objects] = append(spatial[objects], row)
			}
		}
	}
	questions := map[string]evaluation.TIFAItem{}
objects:
	for _, key := range slices.Sorted(maps.Keys(spatial)) {
		if used[key] {
			continue
		}
		candidates := spatial[key]
		slices.SortFunc(candidates, func(a, b evaluation.TIFARow) int { return strings.Compare(a.ID, b.ID) })
		for _, a := range candidates {
			for _, b := range candidates {
				match, protected := oppositeTIFA(a, b)
				if !match || photo[a.ID].Caption != a.Caption || photo[b.ID].Caption != b.Caption {
					continue
				}
				// TIFA usually puts the correct direction first even in the
				// question itself. Ask both images the same source question.
				b.Question = a.Question
				for _, r := range []evaluation.TIFARow{a, b} {
					partner := b.ID
					if r.ID == b.ID {
						partner = a.ID
					}
					item := evaluation.TIFAItem{ID: r.ID, Caption: r.Caption}
					for _, q := range []evaluation.TIFARow{photo[r.ID], r} {
						choices := slices.SortedFunc(slices.Values(q.Choices), func(x, y string) int { return cmp.Compare(artifact.HashUniform(key, x), artifact.HashUniform(key, y)) })
						item.Questions = append(item.Questions, evaluation.TIFAQuestion{Question: q.Question, Choices: choices, Answer: q.Answer})
					}
					questions[r.ID] = item
					in.Cases = append(in.Cases, SliceCase{Name: r.ID, Source: source.Name, Item: r.ID, Prompt: r.Caption, Swaps: partner, Protected: protected, Categories: []string{"attribute", "spatial"}, Seed: uint64(uint32(artifact.HashUniform("search", key)))})
				}
				continue objects
			}
		}
	}
	in.Protocol.Uncertainty = evaluation.GroupedGainRule()
	// All non-result requirements must hold before spending a draw. A draft cannot authorize a fit.
	decline := checkControlInputs(in, false)
	if decline.declined() {
		return MOSSDevelopment{}, decline
	}
	groups, err := groupCases(in.Cases)
	if err != nil {
		return MOSSDevelopment{}, err
	}
	panel := MOSSDevelopment{Native: in.Native, Kernels: in.Kernels, Families: map[string]int{}}
	counts := map[composition.SliceView]*viewCount{}
	for _, role := range composition.SliceViews() {
		counts[role] = &viewCount{}
	}
	seeds := map[uint64]string{}
	for _, family := range slices.Sorted(maps.Keys(groups)) {
		cases := groups[family]
		role, err := dataset.FamilyView(family)
		if err != nil {
			return MOSSDevelopment{}, err
		}
		if len(cases) != 2 || cases[0].Swaps != cases[1].Name || cases[0].Seed != cases[1].Seed {
			return MOSSDevelopment{}, errors.New("evaluation: ambiguous relation pair")
		}
		panel.Families[role]++
		count := counts[composition.SliceView(role)]
		count.families++
		count.swapped++
		if cases[0].Protected {
			count.protected++
		}
		// Both arms keep unsigned seeds exact through the JSON number round trip.
		seed := uint64(uint32(artifact.HashUniform("native development", family)))
		for _, s := range []uint64{seed, cases[0].Seed} {
			if seeds[s] != "" {
				return MOSSDevelopment{}, errors.New("evaluation: reused control seed")
			}
			seeds[s] = family
		}
		if role == dataset.SliceViewDevelopment {
			for _, c := range cases {
				panel.Draws = append(panel.Draws, DevelopmentDraw{family, seed, questions[c.Name]})
			}
		} else if role == dataset.SliceViewComparison {
			for _, c := range cases {
				panel.comparison = append(panel.comparison, DevelopmentDraw{family, c.Seed, questions[c.Name]})
			}
		}
	}
	decline.checkCounts(counts, in.Protocol.Uncertainty)
	if decline.declined() {
		return MOSSDevelopment{}, decline
	}
	// Results are downstream of the panel. Replaying them may not change
	// the panel a previous build drew, or the seeds of either search.
	panel.inputs = in
	in.Protocol.NativeDevelopment, in.Protocol.NativeReceipt = artifact.ID{}, artifact.ID{}
	panel.ID, err = artifact.JSONID(artifact.KindProfile, struct {
		Inputs    ControlSliceInputs
		Questions map[string]evaluation.TIFAItem
		Draws     []DevelopmentDraw
	}{in, questions, panel.Draws})
	return panel, err
}
