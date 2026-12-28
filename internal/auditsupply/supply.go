// Package auditsupply counts the question families no picture, judgment or
// control study has used, which is what a held-out panel can still draw from.
package auditsupply

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/englishnorm"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
)

// The held-out questions come from Yushi-Hu/tifa's v1.0 file. Its root
// Apache-2.0 licence at this revision covers local use of its questions.
const (
	tifaRevision = "8e37050f44ab4ee681e4251f3c8a9d4cc86e901e"
	tifaContent  = "file:sha256:b793c5193552dd5690c991ce8c2aaedd144799afca757a777261e242a86dfde0"
	tifaLicence  = "file:sha256:c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
	// tifaControl is the identity of the closed MOSS control panel, which every selection names.
	tifaControl = "profile:sha256:a6d3f3b506edc67c1674901e641d3f8849d18875af8cfda8d284eac91305cec4"
	paintSkill  = "paintskill_"
)

// controlPairs are the PaintSkill captions of the closed MOSS control study:
// two captions that differ only in the direction of one relation. A quarter
// of the pairs is still sealed for a final audit.
var controlPairs = [][2]int{
	{243, 319}, {54, 385}, {159, 437}, {336, 266}, {109, 374}, {305, 286}, {487, 169}, {496, 222},
	{93, 11}, {203, 8}, {123, 355}, {180, 308}, {485, 444}, {275, 47}, {317, 204}, {78, 270},
	{416, 245}, {334, 455}, {494, 447}, {261, 340}, {409, 267}, {140, 209}, {439, 493}, {65, 367},
	{352, 106}, {55, 36}, {120, 72}, {452, 438}, {126, 255}, {428, 309}, {28, 328},
}

// controlExposed are the PaintSkill captions read while that study was designed.
var controlExposed = []int{100, 144, 330, 338, 371, 381, 69}

// Schemas of the closed studies' stored documents. Nothing writes them any
// more, and their families stay spent.
const (
	weightPanelSchema  = "overgo/pilot-weight-panel/v1"
	weightAuditSchema  = "overgo/pilot-weight-audit/v1"
	sealedCasesSchema  = "overgo/composition-cases/v1"
	controlSliceSchema = "overgo/control-slice/v1"
)

// Sample identifies one ordered set of questions without printing prompts or
// answers during preparation.
type Sample struct {
	Source     artifact.ID           `json:"source"`
	Control    artifact.ID           `json:"control"`
	Population int                   `json:"usable_captions"`
	Eligible   int                   `json:"eligible_families"`
	Seed       uint64                `json:"seed"`
	Cases      int                   `json:"cases"`
	Questions  int                   `json:"questions"`
	Selection  artifact.ID           `json:"selection"`
	Items      []evaluation.TIFAItem `json:"-"`
	families   families
}

// families maps every usable caption to its connected component.
type families struct {
	fresh    []evaluation.TIFAItem
	byItem   map[string]string
	byPrompt map[string]string
	controls map[string]string
}

// TextView counts one sealed text membership without disclosing its contents.
type TextView struct {
	Membership artifact.ID `json:"membership"`
	Families   int         `json:"families"`
	Records    int         `json:"records"`
}

// Inventory distinguishes the general TIFA ceiling from the sealed views of
// the current handoff. The latter have no general-purpose audit reader.
type Inventory struct {
	unavailable map[string]bool
	Families    map[string]string `json:"-"`
	Control     artifact.ID       `json:"control,omitzero"`
	Text        TextView          `json:"text,omitzero"`
	MOSS        int               `json:"moss_sealed"`
	MOSSExposed int               `json:"moss_sealed_spent"`
	Eligible    int               `json:"eligible_tifa"`
	Spent       int               `json:"spent_tifa"`
	Weight      int               `json:"weight_spent"`
	Reserved    int               `json:"reserved_unscored"`
	Manifest    artifact.ID       `json:"family_manifest,omitzero"`
}

// Heldout picks count fresh families by seed from the pinned question file,
// leaving out every family an earlier picture or the control study used.
func Heldout(path string, roots dataroot.Roots, count int, seed uint64) (Sample, error) {
	if count <= 0 {
		return Sample{}, errors.New("auditsupply: a held-out sample needs a positive family count")
	}
	for _, input := range [][2]string{{path, tifaContent}, {roots.References("tifa", tifaRevision, "LICENSE"), tifaLicence}} {
		if id, err := artifact.IdentifyFile(artifact.KindFile, input[0]); err != nil || id.String() != input[1] {
			return Sample{}, errors.Join(fmt.Errorf("auditsupply: %s differs from the approved source", input[0]), err)
		}
	}
	data, err := os.ReadFile(dataroot.ReadPath(path))
	if err != nil {
		return Sample{}, err
	}
	var rows []evaluation.TIFARow
	if err := json.Unmarshal(data, &rows); err != nil {
		return Sample{}, err
	}
	items := evaluation.UsableTIFA(rows)
	v := Sample{Population: len(items), Seed: seed}
	if v.Source, err = artifact.ParseID(tifaContent); err != nil {
		return Sample{}, err
	}
	if v.Control, err = artifact.ParseID(tifaControl); err != nil {
		return Sample{}, err
	}
	// The Krea, SenseNova and MOSS preset suites all used the same 64
	// source captions with seed 17. The digest covers the sorted union
	// of their source IDs, one per line. Composed cases are never drawn.
	const priorCount, priorSeed = 64, 17
	previous, err := evaluation.SelectTIFA(items, path, priorCount, priorSeed)
	if err != nil {
		return Sample{}, err
	}
	used := make([]string, len(previous))
	for i, item := range previous {
		used[i] = item.ID
	}
	slices.Sort(used)
	if artifact.SHA256Hex([]byte(strings.Join(used, "\n")+"\n")) != "d9fd3893e796b1f20ab813a66ca0c7dff2e9c39867b5bc0051769c3c8be61abd" {
		return Sample{}, errors.New("auditsupply: previous TIFA exposure changed")
	}
	for _, number := range controlExposed {
		used = append(used, fmt.Sprint(paintSkill, number))
	}
	pairs := make([][2]string, len(controlPairs))
	for i, pair := range controlPairs {
		pairs[i] = [2]string{fmt.Sprint(paintSkill, pair[0]), fmt.Sprint(paintSkill, pair[1])}
	}
	if v.families, err = group(items, used, pairs); err != nil {
		return Sample{}, err
	}
	v.Eligible = len(v.families.fresh)
	selected, err := evaluation.SelectTIFA(v.families.fresh, "unexposed TIFA families", count, seed)
	if err != nil {
		return Sample{}, err
	}
	v.Items, v.Cases = slices.Clip(selected), len(selected)
	for _, item := range selected {
		v.Questions += len(item.Questions)
	}
	v.Selection, err = artifact.JSONID(artifact.KindProfile, struct {
		Control artifact.ID
		Seed    uint64
		Items   []evaluation.TIFAItem
	}{v.Control, seed, v.Items})
	return v, err
}

// promptKey relates captions that write the same words.
func promptKey(prompt string) string {
	return "words:" + strings.Join(strings.Fields(englishnorm.Text(prompt)), " ")
}

// objectsKey relates the PaintSkill captions about the same two objects.
func objectsKey(id, caption string) []string {
	objects, _, ok := strings.Cut(caption, ";")
	first, second, pair := strings.Cut(strings.TrimPrefix(objects, "a photo of "), " and ")
	if !ok || !pair || !strings.HasPrefix(id, paintSkill) {
		return nil
	}
	return []string{"objects:" + min(first, second) + " and " + max(first, second)}
}

// group leaves out the whole connected component of every used caption and
// control pair before sampling. dataset.GroupRelated emits IDs in order, so
// the first usable caption represents each fresh family whatever the input order.
func group(items []evaluation.TIFAItem, used []string, pairs [][2]string) (families, error) {
	f := families{byItem: map[string]string{}, byPrompt: map[string]string{}, controls: map[string]string{}}
	byID := make(map[string]evaluation.TIFAItem, len(items))
	related := make([]dataset.RelatedRecord, len(items))
	for i, item := range items {
		byID[item.ID] = item
		related[i] = dataset.RelatedRecord{ID: item.ID, Keys: append(objectsKey(item.ID, item.Caption), promptKey(item.Caption))}
	}
	records, err := dataset.GroupRelated(related)
	if err != nil {
		return families{}, err
	}
	for _, r := range records {
		f.byItem[r.ID] = r.Group
		f.byPrompt[promptKey(byID[r.ID].Caption)] = r.Group
	}
	taken := map[string]bool{}
	for _, id := range used {
		taken[f.byItem[id]] = true
	}
	for _, pair := range pairs {
		// A sealed family is named by its two captions alone.
		named, err := dataset.GroupRelated([]dataset.RelatedRecord{{ID: pair[0], Keys: []string{"pair"}}, {ID: pair[1], Keys: []string{"pair"}}})
		if err != nil {
			return families{}, err
		}
		f.controls[named[0].Group] = f.byItem[pair[0]]
		taken[f.byItem[pair[0]]], taken[f.byItem[pair[1]]] = true, true
	}
	if taken[""] {
		return families{}, errors.New("auditsupply: a used caption or control is missing from the questions")
	}
	for _, r := range records {
		if !taken[r.Group] {
			f.fresh = append(f.fresh, byID[r.ID])
			taken[r.Group] = true
		}
	}
	return f, nil
}

// Inventory reads exposures across all builds and judges. Map caption aliases
// to their connected component before subtracting, including the control
// study's reversals. A frozen but unfinished weight panel is unavailable to others.
func (s Sample) Inventory(ctx context.Context, store *overgodb.Store) (Inventory, error) {
	out := Inventory{Eligible: s.Eligible, Families: s.families.byItem}
	used, err := evaluation.ExposedTIFA(ctx, store)
	if err != nil {
		return out, err
	}
	spent, weight, reserved := map[string]bool{}, map[string]bool{}, map[string]bool{}
	for id := range used {
		spent[s.families.byItem[id]] = true
	}
	// An interrupted render may have stored the request but no questions.
	input := artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.image-gen-input.v1"}
	contracts := []artifact.DocumentContract{input, artifact.DocumentContract{Kind: artifact.KindProfile, MediaType: artifact.JSONMediaType, Schema: weightPanelSchema}, artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: weightAuditSchema}}
	_, err = store.VisitDocuments(ctx, overgodb.DocumentQuery{Contracts: contracts, Order: overgodb.DocumentOldestFirst}, func(v overgodb.DocumentView) error {
		var document struct {
			Prompt    string                    `json:"prompt"`
			Depth     []struct{ Family string } `json:"depth"`
			Retention []struct{ Family string } `json:"retention"`
		}
		if err := json.Unmarshal(v.Content.Data, &document); err != nil {
			return err
		}
		if v.Content.Descriptor.Schema == input.Schema {
			if group := s.families.byPrompt[promptKey(document.Prompt)]; group != "" {
				spent[group] = true
			}
			return nil
		}
		drawn := weight
		if v.Content.Descriptor.Schema == weightPanelSchema {
			drawn = reserved
		}
		for _, pair := range slices.Concat(document.Depth, document.Retention) {
			drawn[s.families.byItem[pair.Family]] = true
		}
		return nil
	})
	if err != nil {
		return out, err
	}
	if spent[""] || weight[""] || reserved[""] {
		return out, errors.New("auditsupply: unknown TIFA exposure")
	}
	maps.Copy(spent, weight)
	out.Weight = len(weight)
	for _, item := range s.families.fresh {
		f := s.families.byItem[item.ID]
		if spent[f] {
			out.Spent++
		} else if reserved[f] {
			out.Reserved++
		}
	}
	out.unavailable = maps.Clone(spent)
	maps.Copy(out.unavailable, reserved)
	if err := out.sealed(ctx, store, s); err != nil {
		return out, err
	}
	out.Manifest, err = artifact.JSONID(artifact.KindProfile, struct {
		Source, Control artifact.ID
		Inventory       Inventory
		Families        map[string]string
		Spent, Reserved map[string]bool
	}{s.Source, s.Control, out, s.families.byItem, spent, reserved})
	return out, err
}

// sealed counts the audit views the current handoff released, if one exists.
func (v *Inventory) sealed(ctx context.Context, store *overgodb.Store, s Sample) error {
	current, err := dataset.CurrentHandoff(ctx, store)
	if err != nil || current == nil {
		return err
	}
	release, found, err := dataset.Load(ctx, store, current.Release)
	if err != nil || !found || len(release.Assets) != 1 {
		return errors.Join(err, errors.New("auditsupply: unknown composition release"))
	}
	var cases struct {
		Text struct {
			Views map[string]TextView `json:"views"`
		} `json:"text"`
		Slice artifact.ID `json:"slice"`
	}
	if err := read(ctx, store, release.Assets[0].Artifact, sealedCasesSchema, &cases); err != nil {
		return err
	}
	var slice struct {
		Task    recipe.Task `json:"task"`
		Sources []struct {
			Content artifact.ID `json:"content"`
		} `json:"sources"`
		Families []struct{ Family, View string } `json:"families"`
	}
	if err := read(ctx, store, cases.Slice, controlSliceSchema, &slice); err != nil {
		return err
	}
	if slice.Task != recipe.TaskImageGen || len(slice.Sources) != 1 || slice.Sources[0].Content != s.Source || len(slice.Families) != len(s.families.controls) {
		return errors.New("auditsupply: changed control source or family manifest")
	}
	v.Text, v.Control = cases.Text.Views[dataset.SliceViewAudit], cases.Slice
	seen := map[string]bool{}
	for _, f := range slice.Families {
		group := s.families.controls[f.Family]
		role, err := dataset.FamilyView(f.Family)
		if err != nil {
			return err
		}
		if role != f.View || group == "" || seen[group] {
			return fmt.Errorf("auditsupply: inconsistent or overlapping control family in %s", cases.Slice)
		}
		seen[group] = true
		if role == dataset.SliceViewAudit {
			v.MOSS++
			if v.unavailable[group] {
				v.MOSSExposed++
			}
		}
	}
	return nil
}

func read(ctx context.Context, store artifact.Reader, id artifact.ID, schema string, into any) error {
	content, err := artifact.RequireTypedContent(ctx, store, id)
	if err != nil {
		return err
	}
	if content.Descriptor.Schema != schema {
		return fmt.Errorf("auditsupply: %s holds %s, want %s", id, content.Descriptor.Schema, schema)
	}
	return json.Unmarshal(content.Data, into)
}

// Check holds the selected families to what is still unspent, before a picture
// is drawn. Held-out requests leave the sealed control slice out and cannot claim it.
func (s Sample) Check(w io.Writer, supply Inventory, effect float64) error {
	available := map[string]bool{}
	for _, item := range s.Items {
		if group := supply.Families[item.ID]; group != "" && !supply.unavailable[group] {
			available[group] = true
		}
	}
	return evaluation.SignPower(len(s.Items)).Check(w, "held-out TIFA scorecard (no sealed control credit)", len(available), effect)
}
