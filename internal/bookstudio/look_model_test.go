//go:build modeltest

package bookstudio

import (
	"cmp"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/modelswap"
	"overgo/internal/processcontrol"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

type lookProject struct {
	ID         string
	Revision   int
	Characters []struct {
		ID, Name, Handle string
		Card             string `json:"body_image_path"`
		Variants         map[string]struct {
			Image string `json:"image_path"`
		} `json:"state_variants"`
	}
	Locations []struct {
		ID, Name, Handle string
		Image            string `json:"image_path"`
	}
	Chapters []struct {
		Scenes []struct {
			Place string `json:"location_id"`
			Shots []struct {
				ID, Camera string
				Transition string   `json:"transition_in"`
				Refs       []string `json:"asset_refs"`
				Cast       []string `json:"character_ids"`
				Action     string   `json:"visual_prompt"`
				Events     []string `json:"action_beats"`
				End        string   `json:"exit_state"`
				Selected   string   `json:"selected_attempt_id"`
				Attempts   []struct {
					ID   string
					Path string `json:"video_path"`
				}
			}
		}
	}
}

type lookCase struct {
	scene   Scene
	take    TakeObservation
	clip    []byte
	changes [2][2]Picture
}

// Bind the script, its selected video bytes and the actual cards before
// asking any question. The 25 selected takes and all 13 cards survive in
// separate exports. The last chapter has indoor places in the outdoor outfit.
func (p *lookProject) cases(t *testing.T, root string, film *Film) (map[Picture][]byte, []lookCase) {
	t.Helper()
	read := func(name string) []byte {
		return testcheck.Must(os.ReadFile(dataroot.ReadPath(filepath.Join(root, name))))(t)
	}
	project := read("full/project.json")
	if artifact.SHA256Hex(project) != "4588d7f30e550f985c7dde467093e17c105cc020954fab7b8ddb722e9f6844a3" {
		t.Fatal("v14 project changed")
	}
	testcheck.NoError(t, json.Unmarshal(project, p))
	film.ID, film.Revision = p.ID, p.Revision
	pins := map[string]string{}
	load := func(dir, path string) []byte {
		b := read(filepath.Join(dir, path))
		pins[path] = artifact.SHA256Hex(b)
		return b
	}
	cards := map[Picture][]byte{}
	outfits := map[string]Picture{}
	for _, who := range p.Characters {
		c := Character{ID: who.ID, Name: who.Name}
		cards[Picture{Of: c.ID}] = load("v2", who.Card)
		for name, variant := range who.Variants {
			key := Picture{Of: c.ID, Outfit: name}
			c.Outfits = append(c.Outfits, Outfit{Name: name})
			cards[key] = load("v2", variant.Image)
			outfits[who.Handle+":"+name] = key
		}
		film.Script.Characters = append(film.Script.Characters, c)
	}
	places := map[string]int{}
	for i, loc := range p.Locations {
		places[loc.ID] = i
		film.Script.Places = append(film.Script.Places, Place{ID: loc.ID, Name: loc.Name})
		cards[Picture{Of: loc.ID}] = load("v2", loc.Image)
	}
	// Pair wasteland/bedroom, street/stairwell, portal/hall and
	// tunnel/alley. Neither the scene nor any second named place may be the donor.
	donors := [...]int{1, 0, 4, 5, 2, 3, 7, 6}
	var cases []lookCase
	for _, chapter := range p.Chapters {
		for _, scene := range chapter.Scenes {
			i := places[scene.Place]
			from, to := p.Locations[i], p.Locations[donors[i]]
			for _, s := range scene.Shots {
				shot := Shot{ID: s.ID, Camera: s.Camera, Action: s.Action, Events: s.Events, Closes: s.End}
				var worn, other Picture
				for ref, pic := range outfits {
					if slices.Contains(s.Refs, ref) {
						worn = pic
					} else {
						other = pic
					}
				}
				if worn.Of == "" || other.Of != worn.Of || !slices.Contains(s.Cast, worn.Of) || !slices.Contains(s.Refs, from.Handle) || slices.Contains(s.Refs, to.Handle) {
					t.Fatal("ambiguous references", s.ID)
				}
				for _, id := range s.Cast {
					member := Cast{Who: id}
					if id == worn.Of {
						member.Outfit = worn.Outfit
					}
					shot.Cast = append(shot.Cast, member)
				}
				size := "other"
				if strings.Contains(strings.ToLower(s.Camera), "close-up") {
					size = "close-up"
				}
				row := TakeObservation{Shot: s.ID, Take: s.Selected, Transition: s.Transition, Size: size, Cast: strconv.Itoa(len(shot.Cast)), Pictures: strconv.Itoa(len(shot.Cast) + 1), Checked: []string{"look"}}
				for _, a := range s.Attempts {
					if a.ID == s.Selected {
						cases = append(cases, lookCase{scene: Scene{Place: scene.Place, Shots: []Shot{shot}}, take: row,
							clip: load(filepath.Join("master_rebuild_2", p.ID), a.Path), changes: [2][2]Picture{{worn, other}, {{Of: from.ID}, {Of: to.ID}}}})
					}
				}
			}
		}
	}
	var list strings.Builder
	for _, name := range slices.Sorted(maps.Keys(pins)) {
		fmt.Fprintln(&list, name, pins[name])
	}
	if len(cases) != 25 || len(cards) != 13 || artifact.SHA256Hex([]byte(list.String())) != "455cc1641da3ff0dcde19983745f16c88df0f7080fd62f1b79088454c8b856b8" {
		t.Fatal("stored takes or reference cards changed")
	}
	return cards, cases
}

// Only an alarm absent on the original is new evidence of sensitivity to
// the swap. An unchanged take is a control, not an independently clean label.
type pairedLooks struct{ Pairs, Original, Missed, New int }

func (r *pairedLooks) add(code string, original, swapped []Finding) {
	hit := func(f Finding) bool { return f.Code == code }
	before, after := slices.ContainsFunc(original, hit), slices.ContainsFunc(swapped, hit)
	r.Pairs++
	if before {
		r.Original++
	}
	if !after {
		r.Missed++
	} else if !before {
		r.New++
	}
}

func TestBookStudioLookCheckReferenceExchange(t *testing.T) {
	// Serial: use one GPU judge for all three readings of every take.
	// A repeated report counts once. An existing alarm cannot earn a new hit.
	var check pairedLooks
	known := []Finding{{Code: "look_place"}, {Code: "look_place"}}
	check.add("look_place", nil, known)
	check.add("look_place", known, known)
	check.add("look_clothes", nil, known)
	if check != (pairedLooks{Pairs: 3, Original: 1, Missed: 1, New: 1}) {
		t.Fatal(check)
	}
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	root := filepath.Join(cmp.Or(roots.Source, filepath.Dir(roots.Store)), "bookstudio", "dcc_v14_painterly")
	const model = "Qwen3.8-27B-UD-Q6_K"
	film := Film{Models: Models{Look: model}}
	var project lookProject
	cards, cases := project.cases(t, root, &film)
	private, store := activated.Root(t)
	dir := roots.ResolveModelPath(model)
	path, mm := filepath.Join(dir, model+".gguf"), filepath.Join(dir, "mmproj-BF16.gguf")
	act := activated.Inference(t, store, path, mm, dir)
	t.Log("model", act.Inference.Inventory.Manifest.ID, "projector", act.Projection.Projector.Manifest.ID)
	// Use the real serving entry point. The isolated store supplies the
	// projector and model, and holds the temporary inputs for checkLook.
	binary := filepath.Join(t.TempDir(), "overgo-server")
	build := testcheck.Must(processcontrol.Run(ctx, processcontrol.Command{Path: "go", Args: []string{"build", "-o", binary, "overgo/cmd/server"}, Stderr: os.Stderr}))(t)
	if build.ExitCode != 0 {
		t.Fatalf("build server: exit %d", build.ExitCode)
	}
	// TestMain shrinks the fake server's canvas. Use production dimensions
	// for the real model, with no parallel tests active.
	small := limitsNow
	limitsNow = func() limits { return productionLimits }
	defer func() { limitsNow = small }()
	launcher := modelswap.ServerLauncher{Binary: binary, Store: private.Store, Dir: testcheck.RepoRoot(t), MaxTokens: productionLimits.ReplyTokens.count()}
	child := testcheck.Must(launcher.Launch(ctx, modelswap.Servable{Name: model, Location: path}))(t)
	defer func() { testcheck.NoError(t, child.Stop()) }()
	testcheck.NoError(t, child.Ready(ctx))
	st := Studio{Store: store, Folder: t.TempDir(), Server: child.URL(), Client: http.DefaultClient}
	response := testcheck.Must(st.Client.Do(testcheck.Must(http.NewRequestWithContext(ctx, http.MethodGet, st.Server+"/health", nil))(t)))(t)
	defer response.Body.Close()
	var health struct {
		Model  string
		Device struct {
			Peak uint64 `json:"peak_bytes"`
		}
	}
	testcheck.NoError(t, json.NewDecoder(response.Body).Decode(&health))
	if response.StatusCode != http.StatusOK || health.Model != model || health.Device.Peak == 0 {
		t.Fatal("no device judge", health)
	}
	var rows [3][]TakeObservation
	counts := map[string]pairedLooks{}
	for _, c := range cases {
		results := st.compareLookReferences(t, film, c.scene, c.clip, cards, c.changes)
		for i, found := range results {
			row := c.take
			row.Found = found
			rows[i] = append(rows[i], row)
		}
		for i, code := range []string{"look_clothes", "look_place"} {
			for _, group := range []string{"all", c.take.Size, c.take.Transition, c.changes[0][0].Outfit, "cast=" + c.take.Cast} {
				key := code + " " + group
				r := counts[key]
				r.add(code, results[0], results[i+1])
				counts[key] = r
			}
		}
		t.Logf("%s %s original / clothes / place %v", c.take.Shot, c.take.Take, results)
	}
	for i, observations := range rows {
		report := SummarizeTakes(film.ID, film.Revision, observations)
		for j, code := range []string{"look_clothes", "look_place"} {
			if i != 0 && i != j+1 {
				continue
			}
			r := counts[code+" all"]
			want := r.Original
			if i != 0 {
				want = r.Pairs - r.Missed
			}
			var checked, affected int
			for _, g := range report.Groups["transition"] {
				checked += g.Codes[code].Checked
				affected += g.Codes[code].Affected
			}
			if checked != len(cases) || r.Pairs != checked || affected != want {
				t.Fatalf("arm %d %s: %d checked, %d flagged, pairs %+v", i, code, checked, affected, r)
			}
		}
	}
	for _, key := range slices.Sorted(maps.Keys(counts)) {
		t.Logf("%s %+v", key, counts[key])
	}
}
