package evaluation

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/dataroot"
	"overgo/internal/dataset"
)

func (c storeCase) name() string { return fmt.Sprintf("%s/%d", c.entry, c.ordinal) }

func bbhStem(text string) string {
	// A different list of options does not make a new task instance.
	stem, _, _ := strings.Cut(text, "\nOptions:")
	return strings.Join(strings.Fields(stem), " ")
}

// Keep the report's category or task out of the unit. In particular two
// questions can be variants of one source even when their options differ.
func evidenceKeys(family string, c storeCase) ([]string, error) {
	field := map[string]string{"musr": "narrative", "math": "problem", "mmlu-pro": "question", "bbh": "input", "ifeval": "prompt", "mmlu": "question"}[family]
	text, err := caseString(c.fields, field)
	if err != nil || strings.TrimSpace(text) == "" {
		return nil, errors.Join(err, fmt.Errorf("missing %s", field))
	}
	normalized := func(s string) string { return strings.Join(strings.Fields(s), " ") }
	keys := []string{normalized(text)}
	switch family {
	case "musr":
		// Five murder-mystery pairs share the setup and the first scene,
		// then branch. The setup alone is reused by unrelated stories.
		if c.subset == "murder_mysteries" {
			if parts := strings.SplitN(text, "\n\n", 3); len(parts) == 3 {
				keys = append(keys, "scene/"+normalized(parts[0]+" "+parts[1]))
			}
		}
	case "mmlu-pro":
		src, err := caseString(c.fields, "src")
		if err != nil || strings.TrimSpace(src) == "" {
			return nil, errors.Join(err, errors.New("missing MMLU-Pro src"))
		}
		id, err := caseInt(c.fields, "question_id")
		if err != nil || id < 0 || string(c.fields["question_id"]) == "null" {
			return nil, errors.Join(err, errors.New("invalid MMLU-Pro question_id"))
		}
		keys = []string{fmt.Sprintf("source/%s/%d", src, id), "question/" + keys[0]}
	case "bbh":
		keys[0] = bbhStem(text)
	case "ifeval":
		if key := string(c.fields["key"]); key != "" && key != "null" {
			keys = append(keys, "key/"+key)
		}
	}
	return keys, nil
}

// suiteUnits links the whole import before selecting cases. The published
// tenth has priority over FamilyView, even where it contains just one of
// several related cases. Demonstrations never supply development cases.
func suiteUnits(family string, cases, shots []storeCase, development bool) (map[string]string, error) {
	if family == "dna" {
		return nil, nil
	}
	if len(cases) == 0 {
		return nil, errors.New("no suite cases")
	}
	if family == "mmlu-pro" {
		if development && len(shots) < leaderboardShots {
			return nil, errors.New("MMLU-Pro development requires the validation split")
		}
		// A legacy suite remains readable without the original source. No
		// such record can establish independence for a development draw.
		if !development && cases[0].fields["src"] == nil && cases[0].fields["question_id"] == nil {
			return nil, nil
		}
	}
	var related []dataset.RelatedRecord
	var reserved []string
	add := func(c storeCase, excluded bool) error {
		keys, err := evidenceKeys(family, c)
		if err != nil {
			return fmt.Errorf("%s: %w", c.name(), err)
		}
		related = append(related, dataset.RelatedRecord{ID: c.name(), Keys: keys})
		if development && excluded {
			reserved = append(reserved, c.name())
		}
		return nil
	}
	for _, c := range cases {
		if err := add(c, !c.undrawn); err != nil {
			return nil, err
		}
	}
	if development {
		for _, s := range shots {
			if err := add(s, true); err != nil {
				return nil, err
			}
		}
		if family == "bbh" {
			groups, err := compiledNativeBBH()
			if err != nil {
				return nil, err
			}
			for task, g := range groups {
				for i, shot := range g.Examples {
					name := fmt.Sprintf("demo/%s/%d", task, i)
					related = append(related, dataset.RelatedRecord{ID: name, Keys: []string{bbhStem(shot.Input)}})
					reserved = append(reserved, name)
				}
			}
		}
	}
	units, err := dataset.EvidenceUnits(related)
	if err != nil || !development {
		return units, err
	}
	blocked := map[string]bool{}
	for _, name := range reserved {
		blocked[units[name]] = true
	}
	selected := 0
	for i, c := range cases {
		unit := units[c.name()]
		view, err := dataset.FamilyView(unit)
		if err != nil {
			return nil, err
		}
		cases[i].undrawn = blocked[unit] || view != dataset.SliceViewDevelopment
		if !cases[i].undrawn {
			selected++
		}
	}
	if selected == 0 {
		return nil, errors.New("no independent development cases outside the scored draw and demonstrations")
	}
	return units, nil
}

// Bind exactly the cases the assembler kept, including its omissions of
// unmapped instructions and solutions without a boxed answer. The separate
// membership leaves existing dataset, plan and answer identities untouched.
func (s *CompiledSuite) bindUnits(source any, units map[string]string, development bool) error {
	if len(units) == 0 {
		return nil
	}
	var records []dataset.Record
	add := func(name string) {
		records = append(records, dataset.Record{ID: name, Group: units[name]})
	}
	switch suite := source.(type) {
	case MultipleChoiceSuite:
		for _, c := range suite.Cases {
			add(c.Name)
		}
	case GroupedChoiceSuite:
		for _, c := range suite.Cases {
			add(c.Name)
		}
	case toolSuite:
		for _, c := range suite.Cases {
			add(c.Name)
		}
	case instructionRulesSuite:
		for _, c := range suite.Cases {
			add(c.Name)
		}
	case structuredGeneratedSuite:
		for _, c := range suite.Cases {
			add(c.Name)
		}
	}
	if uint64(len(records)) != s.descriptor.Cases {
		return errors.New("evaluation: evidence membership differs from the suite")
	}
	partition := dataset.SliceViewComparison
	if development {
		partition = dataset.SliceViewDevelopment
	}
	membership, err := dataset.NewMembership(s.descriptor.Dataset, 0, partition, records)
	if err != nil {
		return err
	}
	s.units = membership
	s.descriptor.Units = independentUnits(membership)
	s.descriptor.Partition = partition
	return nil
}

func independentUnits(membership dataset.Membership) uint64 {
	seen := map[string]bool{}
	for _, r := range membership.Records {
		seen[r.Group] = true
	}
	return uint64(len(seen))
}

// Older MMLU-Pro imports kept only the fields needed for scoring. Recover
// their source keys only from the exact Arrow bytes the import names.
func restoreMMLUProKeys(spec dataset.BenchmarkImportSpec, cases []storeCase) error {
	if spec.Format != dataset.BenchmarkFormatArrow || !filepath.IsLocal(spec.Revision) ||
		spec.Source != "mmlu-pro:default" || (spec.Split != "test" && spec.Split != "validation") ||
		len(cases) == 0 || cases[0].fields["src"] != nil || cases[0].fields["question_id"] != nil {
		return nil
	}
	root, held, err := dataroot.Held()
	if err != nil || !held {
		return err
	}
	path := root.Dataset("TIGER-Lab___mmlu-pro", "default", spec.Revision, "mmlu-pro-"+spec.Split+".arrow")
	raw, err := os.ReadFile(dataroot.ReadPath(path))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if fmt.Sprintf("%x", sha256.Sum256(raw)) != spec.SHA256 {
		return errors.New("evaluation: MMLU-Pro source digest differs from the benchmark import")
	}
	count := 0
	err = dataset.DecodeArrowStream(bytes.NewReader(raw), func(i uint64, fields map[string]json.RawMessage) error {
		if int(i) >= len(cases) || !bytes.Equal(cases[i].fields["question"], fields["question"]) {
			return fmt.Errorf("evaluation: MMLU-Pro source row %d differs", i)
		}
		cases[i].fields["src"] = fields["src"]
		cases[i].fields["question_id"] = fields["question_id"]
		count++
		return nil
	})
	if err != nil || count != len(cases) {
		return errors.Join(err, fmt.Errorf("evaluation: read %d of %d MMLU-Pro source rows", count, len(cases)))
	}
	return nil
}
