package bookstudio

import (
	"cmp"
	"maps"
	"slices"
	"strconv"
)

// TakeObservation keeps the source of each finding visible. Missing grouping
// fields mean unknown, including shots whose script has since changed.
type TakeObservation struct {
	Shot       string        `json:"shot"`
	Take       string        `json:"take"`
	Size       string        `json:"size,omitzero"`
	Transition string        `json:"transition,omitzero"`
	Cast       string        `json:"cast_count,omitzero"`
	Pictures   string        `json:"picture_count,omitzero"`
	Replay     *ShotPictures `json:"picture_replay,omitempty"`
	Checked    []string      `json:"checked,omitzero"`
	Found      []Finding     `json:"found,omitzero"`
}

type faultCount struct {
	Findings int `json:"findings"`
	Affected int `json:"affected_takes"`
	Checked  int `json:"checked_takes"`
}

type takeGroup struct {
	Takes     int                   `json:"takes"`
	Unchecked int                   `json:"unchecked"`
	Codes     map[string]faultCount `json:"codes"`
}

// Sound warnings are for review. Until false alarms are calibrated they
// neither spend a retake nor choose a different take for the film.
var soundCodes = []string{"unexpected_speech", "extra_words", "missing_speech", "sound_unknown"}

func (t *Take) faults() int {
	n := 0
	for _, f := range t.Found {
		if !slices.Contains(soundCodes, f.Code) && eventChecks[f.Code] == "" {
			n++
		}
	}
	return n
}

// TakeReport groups one set of takes independently along each dimension.
type TakeReport struct {
	Film     string                           `json:"film"`
	Revision int                              `json:"revision,omitzero"`
	Takes    []TakeObservation                `json:"takes"`
	Groups   map[string]map[string]*takeGroup `json:"groups"`
}

// SummarizeTakes counts repeated faults separately from affected takes.
// A missing check is never a successful check.
func SummarizeTakes(film string, revision int, rows []TakeObservation) TakeReport {
	report := TakeReport{Film: film, Revision: revision, Takes: rows, Groups: map[string]map[string]*takeGroup{}}
	checksByCode := map[string]string{"jump": "frames", "still": "frames", "words": "listen", "repeats": "listen"}
	for _, code := range soundCodes {
		checksByCode[code] = "sound"
	}
	maps.Copy(checksByCode, eventChecks)
	for kind := range faults {
		checksByCode["look_"+kind] = "look"
	}
	for _, row := range rows {
		counts := map[string]int{}
		for _, f := range row.Found {
			counts[f.Code]++
		}
		group := func(field, value string) {
			if report.Groups[field] == nil {
				report.Groups[field] = map[string]*takeGroup{}
			}
			value = cmp.Or(value, "unknown")
			g := report.Groups[field][value]
			if g == nil {
				g = &takeGroup{Codes: map[string]faultCount{}}
				report.Groups[field][value] = g
			}
			g.Takes++
			if len(row.Checked) == 0 {
				g.Unchecked++
			}
			for code, check := range checksByCode {
				c := g.Codes[code]
				unknown := counts["sound_unknown"] > 0 && (check == "sound" || check == "listen") && counts[code] == 0
				if slices.Contains(row.Checked, check) && !unknown {
					c.Checked++
				}
				g.Codes[code] = c
			}
			for code, n := range counts {
				c := g.Codes[code]
				c.Findings += n
				c.Affected++
				g.Codes[code] = c
			}
		}
		group("size", row.Size)
		group("transition", row.Transition)
		group("cast_count", row.Cast)
		group("picture_count", row.Pictures)
	}
	return report
}

func (f *Film) takeReport() TakeReport {
	defer f.listing()()
	type frame struct{ size, transition, cast, asked string }
	current := map[string]frame{}
	for i := range f.Script.Scenes {
		scene := &f.Script.Scenes[i]
		for n, shot := range scene.Shots {
			if len(f.Takes[shot.ID]) == 0 {
				continue
			}
			asked, err := f.asked(scene, n)
			if err != nil || asked == "" {
				continue
			}
			transition := shot.Opens
			if scene.continues(n) {
				transition = "continuation"
			}
			current[shot.ID] = frame{scene.opening(n).Size, transition, strconv.Itoa(len(shot.Cast)), asked}
		}
	}
	rows := []TakeObservation{}
	for _, shot := range keys(f.Takes) {
		meta := current[shot]
		for _, take := range f.Takes[shot] {
			row := TakeObservation{Shot: shot, Take: take.Clip.String(), Checked: take.Checked, Found: take.Found}
			if meta.asked != "" && take.Asked == meta.asked {
				row.Size, row.Transition, row.Cast = meta.size, meta.transition, meta.cast
			}
			if take.Inputs != nil {
				row.Pictures = strconv.Itoa(len(take.Inputs.Pictures))
			}
			rows = append(rows, row)
		}
	}
	return SummarizeTakes(f.ID, f.Revision, rows)
}
