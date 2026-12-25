package bookstudio

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"overgo/internal/bookstudio/director"
)

// Wishes are what a person asks of a script.
type Wishes struct {
	Title string // empty for the book's own
	Look  Look
	Notes string // what the director wants, above every rule
	Shots int    // about how many, zero for as many as the book needs
	Cuts  bool   // whether every shot opens with a cut, for an engine that cannot go on from the end of a take
}

// stretch is the paragraphs that play in one place.
type stretch struct {
	chapter    int
	place      string
	people     []string // who is there in person
	paragraphs []Paragraph
	ahead      int  // the last paragraph of the part it opens, when it is told ahead of what follows
	shots      int  // how many it is divided into
	goesOn     bool // whether it goes on where the scene before it stops
	follows    bool // whether it plays right after the scene before it, also in another place
}

// carry is somebody whom another one has in their arms.
type carry struct{ who, by string }

// change is a character putting on another outfit.
type change struct {
	paragraph int
	outfit    string
}

// outliner turns a book into a script whose shots are planned and not written yet.
type outliner struct {
	ask     Ask
	say     func(string)
	cuts    bool
	script  *Script
	changes map[string][]change // by character, in the order of the book
	carried []carry             // whom somebody holds at the end of the scene before
	anew    map[string]bool     // the scenes that do not play right after the one before them
}

// Outline casts a book, chooses its places, lists what the film has to tell, and divides it into planned shots. Write
// writes them.
func Outline(ctx context.Context, book Book, wishes Wishes, ask Ask, say func(string)) (*Script, error) {
	o := outliner{ask: ask, say: say, cuts: wishes.Cuts, changes: map[string][]change{}, anew: map[string]bool{}, script: &Script{Title: wishes.Title, Look: wishes.Look, Notes: wishes.Notes}}
	var stretches []stretch
	points := map[int][]string{}
	for i, chapter := range book.Chapters {
		o.script.Chapters = append(o.script.Chapters, chapter.Title)
		for _, part := range chapter.parts(limitsNow().WordsReadAtOnce.count()) {
			where := fmt.Sprintf("%s, paragraphs %d to %d", chapter.Title, part[0].Number, part[len(part)-1].Number)
			say(where + ": people")
			if err := o.cast(ctx, part); err != nil {
				return nil, fmt.Errorf("the people of %s: %w", where, err)
			}
			say(where + ": clothes")
			if err := o.dress(ctx, part); err != nil {
				return nil, fmt.Errorf("the clothes in %s: %w", where, err)
			}
			say(where + ": places")
			found, err := o.places(ctx, i+1, part)
			if err != nil {
				return nil, fmt.Errorf("the places of %s: %w", where, err)
			}
			stretches = append(stretches, found...)
			say(where + ": what the film has to tell")
			if err := o.points(ctx, part, points); err != nil {
				return nil, fmt.Errorf("the points of %s: %w", where, err)
			}
		}
	}
	if o.script.teller() == nil {
		return nil, errors.New("nobody tells the story")
	}
	counts := shotsFor(stretches, wishes.Shots)
	for i, whole := range stretches {
		for _, each := range whole.scenes(counts[i]) {
			// What is told ahead does not go on in the scene after it, which plays earlier.
			if each.follows = each.goesOn || i > 0 && stretches[i-1].ahead == whole.ahead; each.follows {
				each.people = o.held(each)
			}
			scene, err := o.divide(ctx, each, points)
			if err != nil {
				return nil, err
			}
			o.anew[scene.ID] = !each.follows
			if err := o.stage(ctx, scene, each); err != nil {
				return nil, err
			}
		}
	}
	return o.script, nil
}

func put[T any](ctx context.Context, o *outliner, q question[T]) (T, error) {
	q.about, q.say = o.script.notes()+q.about, o.say
	return q.put(ctx, o.ask)
}

// notes are the director's, as a question begins with them.
func (s *Script) notes() string {
	if s.Notes == "" {
		return ""
	}
	return "THE DIRECTOR'S NOTES, WHICH COME BEFORE ANY RULE:\n" + s.Notes + "\n\n"
}

// teller is the voice that tells the story.
func (s *Script) teller() *Voice { return find(s.Voices, func(v *Voice) bool { return v.Tells }) }

// free is an ID for a name that nothing in the script has yet.
func (s *Script) free(name string) string {
	id := cmp.Or(slug(name), "unnamed")
	for n, base := 2, id; s.character(id) != nil || s.voice(id) != nil || s.place(id) != nil || s.prop(id) != nil; n++ {
		id = fmt.Sprintf("%s-%d", base, n)
	}
	return id
}

type person struct {
	Name        string `json:"name" max:"60"`
	Description string `json:"description" max:"200"`
	Seen        bool   `json:"seen"`
	Speaks      bool   `json:"speaks"`
	Animal      bool   `json:"animal"`
	Tells       bool   `json:"tells"`
	Look        string `json:"look" max:"600"`
	Voice       string `json:"voice" max:"160"`
	Tone        string `json:"tone" max:"80"`
	Sample      string `json:"sample" max:"240"`
}

type peopleAnswer struct {
	Title  string   `json:"title" max:"80"`
	People []person `json:"people" max:"12"`
}

// cast adds the people of a part of the book who are new in it.
func (o *outliner) cast(ctx context.Context, part []Paragraph) error {
	s, teller := o.script, o.script.teller()
	var known strings.Builder
	for _, c := range s.Characters {
		fmt.Fprintf(&known, "- %s: %s\n", c.Name, c.Description)
	}
	for _, v := range s.Voices {
		if v.Of == "" {
			fmt.Fprintf(&known, "- %s, who is not seen: %s\n", v.Name, v.Profile)
		}
	}
	if teller != nil {
		fmt.Fprintf(&known, "%s tells the story.\n", teller.Name)
	}
	listed := func(p person) bool { return s.character(slug(p.Name)) != nil || s.voice(slug(p.Name)) != nil }
	asked := false
	answer, err := put(ctx, o, question[peopleAnswer]{
		rules: peopleRules,
		about: "KNOWN:\n" + known.String() + "\nPARAGRAPHS:\n" + numbered(part),
		check: func(a *peopleAnswer) error {
			a.People = slices.DeleteFunc(a.People, listed)
			tell := 0
			var looks []error
			for i := range a.People {
				p := &a.People[i]
				p.Look = director.Steady(p.Look)
				switch {
				case slug(p.Name) == "":
					return errors.New("a person has no name")
				case p.Seen && p.Look == "":
					return fmt.Errorf("%s is seen and has no look", p.Name)
				case (p.Speaks || p.Tells || !p.Seen) && (p.Voice == "" || p.Sample == ""):
					return fmt.Errorf("%s speaks, tells the story or is not seen: give them a voice and a sample", p.Name)
				}
				if p.Tells {
					tell++
				}
				for _, f := range s.reviewLook(p.Name, p.Look) {
					looks = append(looks, errors.New(f.String()))
				}
			}
			if teller == nil && tell != 1 {
				return fmt.Errorf("%d people tell the story: exactly one does, the person who says \"I\" or a narrator who is not seen", tell)
			}
			// The cat of a story was named in every other paragraph, and left out. Asked once, since a name can be a town's.
			var names strings.Builder
			names.WriteString(known.String())
			for _, p := range a.People {
				names.WriteString(p.Name + "\n")
			}
			if often := namedOften(part, names.String()); len(often) > 0 && !asked {
				looks = append(looks, fmt.Errorf("the paragraphs often name %s: whoever of them is a person or an animal, and is there, has an entry", strings.Join(often, ", ")))
			}
			asked = true
			if len(looks) > 0 {
				return better{errors.Join(looks...)}
			}
			return nil
		},
	})
	if err != nil {
		return err
	}
	s.Title = cmp.Or(s.Title, answer.Title)
	for _, p := range answer.People {
		if listed(p) {
			continue
		}
		id := s.free(p.Name)
		voice := Voice{ID: id, Name: p.Name, Profile: described(p.Voice), Tone: p.Tone, Sample: p.Sample, Tells: p.Tells && teller == nil}
		if p.Seen {
			voice.Of = id
			s.Characters = append(s.Characters, Character{ID: id, Name: p.Name, Description: p.Description, Look: p.Look, Animal: p.Animal})
		}
		if p.Speaks || p.Tells || !p.Seen {
			s.Voices = append(s.Voices, voice)
		}
	}
	return nil
}

type outfitAnswer struct {
	Outfits []struct {
		Name      string   `json:"name" max:"40"`
		Paragraph int      `json:"paragraph"`
		Garments  []string `json:"garments" max:"12" each:"60"`
		PutOn     []string `json:"put_on" max:"12" each:"60"`
		Look      string   `json:"look" max:"600"`
	} `json:"outfits" max:"4"`
}

// dress records when the characters of a part change clothes. It asks about each by themselves: asked about all at once,
// a small model gives one person's coat to another.
func (o *outliner) dress(ctx context.Context, part []Paragraph) error {
	s := o.script
	for i := range s.Characters {
		c := &s.Characters[i]
		teller := s.teller()
		tells := teller != nil && teller.Of == c.ID
		mentioned := slices.ContainsFunc(part, func(p Paragraph) bool {
			return clothes.MatchString(p.Text) && (tells || named(p.Text, c.Name))
		})
		if c.Animal || !mentioned {
			continue
		}
		wore := ""
		if n := len(o.changes[c.ID]); n > 0 {
			wore = o.changes[c.ID][n-1].outfit
		}
		answer, err := put(ctx, o, question[outfitAnswer]{
			rules: outfitRules,
			about: fmt.Sprintf("THE PERSON: %s: %s\nBEFORE THESE PARAGRAPHS THEY WORE: %s\n\nPARAGRAPHS:\n%s", c.Name, c.Description, cmp.Or(wore, "not known"), numbered(part)),
			check: func(a *outfitAnswer) error {
				var looks []error
				for i := range a.Outfits {
					each := &a.Outfits[i]
					each.Look = director.Steady(each.Look)
					if each.Paragraph < part[0].Number || each.Paragraph > part[len(part)-1].Number || i > 0 && each.Paragraph <= a.Outfits[i-1].Paragraph {
						return fmt.Errorf("%q starts at paragraph %d: outfits are in the order of the paragraphs, %d to %d", each.Name, each.Paragraph, part[0].Number, part[len(part)-1].Number)
					}
					if slug(each.Name) == "" || each.Look == "" || len(each.Garments) == 0 {
						return fmt.Errorf("the outfit at paragraph %d needs a name, garments and a look", each.Paragraph)
					}
					for _, later := range a.Outfits[i+1:] {
						for _, new := range later.PutOn {
							if noun := garment(new); noun != "" && slices.ContainsFunc(each.Garments, func(g string) bool { return garment(g) == noun }) {
								return better{fmt.Errorf("%q has the %s, which is put on later, in paragraph %d: leave it out of its garments and its look", each.Name, noun, later.Paragraph)}
							}
						}
					}
					for _, f := range s.reviewLook(c.Name, each.Look) {
						looks = append(looks, errors.New(f.String()))
					}
				}
				if wore == "" && len(a.Outfits) == 1 && len(a.Outfits[0].PutOn) > 0 {
					looks = append(looks, fmt.Errorf("they put on %s in paragraph %d: begin the list with an entry for what they wore until then", strings.Join(a.Outfits[0].PutOn, ", "), a.Outfits[0].Paragraph))
				}
				if len(looks) > 0 {
					return better{errors.Join(looks...)}
				}
				return nil
			},
		})
		if err != nil {
			return fmt.Errorf("%s: %w", c.Name, err)
		}
		if len(answer.Outfits) == 0 || wore == "" && len(answer.Outfits) == 1 {
			continue
		}
		// The first is what they wear when the part begins.
		answer.Outfits[0].Paragraph = part[0].Number
		for _, each := range answer.Outfits {
			name := slug(each.Name)
			if worn := c.outfit(name); worn == nil {
				c.Outfits = append(c.Outfits, Outfit{Name: name, Garments: each.Garments, Look: each.Look})
			}
			o.changes[c.ID] = append(o.changes[c.ID], change{each.Paragraph, name})
		}
	}
	return nil
}

// namedOften are the names that paragraphs have in the middle of their sentences at least so many times, the most frequent
// first, without those that share a word with a text.
func namedOften(part []Paragraph, without string) []string {
	times := map[string]int{}
	for _, p := range part {
		for _, match := range midSentence.FindAllStringSubmatch(p.Text, -1) {
			if name := strings.TrimSpace(possessive.ReplaceAllString(match[1], "")); !strings.HasPrefix(name, "I'") && !strings.HasPrefix(name, "I’") {
				times[name]++
			}
		}
	}
	now := limitsNow()
	maps.DeleteFunc(times, func(name string, n int) bool { return n < now.NamedOften.count() || named(without, name) })
	often := slices.SortedFunc(maps.Keys(times), func(a, b string) int { return cmp.Or(times[b]-times[a], strings.Compare(a, b)) })
	return often[:min(len(often), now.NamesAtOnce.count())]
}

// named reports whether a text calls someone by a word of their name.
func named(text, name string) bool {
	text, name = " "+plainWords(text)+" ", plainWords(name)
	return strings.Contains(text, " "+name+" ") || slices.ContainsFunc(strings.Fields(name), func(word string) bool {
		return len(word) > len("mrs") && strings.Contains(text, " "+word+" ")
	})
}

// calls are what a character is called by: the whole name, the first one, and the last when nobody else has it.
func (s *Script) calls(c *Character) []string {
	names := []string{onlyWords(c.Name)}
	first, rest, _ := strings.Cut(c.Name, " ")
	if !title.MatchString(first) {
		names = append(names, onlyWords(first))
		// "the visitor" is Visitor from the Harbour, as every event of a plan called him, and "the captain" is Captain
		// Stone. "the old" is not Old Tomas.
		if rest != "" && !describes.MatchString(first) {
			names = append(names, "the "+onlyWords(first))
		}
	}
	last := onlyWords(rest[strings.LastIndex(rest, " ")+1:])
	if last != "" && !slices.ContainsFunc(s.Characters, func(other Character) bool { return other.ID != c.ID && nameAt(other.Name, last) >= 0 }) {
		names = append(names, last)
	}
	return names
}

// nameAt is where a text has a name, given as onlyWords gives it, and -1 where it has none. A name of one word has its
// capital: "gray walls" are not Mr. Gray's.
func nameAt(text, name string) int {
	at := strings.Index(" "+onlyWords(text)+" ", " "+name+" ")
	if at < 0 && strings.Contains(name, " ") {
		at = strings.Index(" "+plainWords(text)+" ", " "+strings.ToLower(name)+" ")
	}
	return at
}

// part is what someone has to do with what happens in a shot: whether it names them, as "Tomas pulls Ines's sleeve" does
// both, and whether they do some of it, as Tomas does.
func (s *Script) part(shot *Shot, who string) (named, acts bool) {
	c := s.character(who)
	if c == nil {
		return false, false
	}
	for _, name := range s.calls(c) {
		for _, event := range shot.Events {
			named = named || nameAt(possessive.ReplaceAllString(event, " "), name) >= 0
			acts = acts || nameAt(event, name) == 0
		}
	}
	return named, acts
}

// wears is the outfit someone has on at a paragraph: the last one they put on by then. Empty when the book
// has said nothing of it yet, and they look as they were cast.
func (o *outliner) wears(who string, paragraph int) string {
	worn := ""
	for _, each := range o.changes[who] {
		if each.paragraph <= paragraph {
			worn = each.outfit
		}
	}
	return worn
}

type placeAnswer struct {
	Places []struct {
		Name     string   `json:"name" max:"60"`
		First    int      `json:"first"`
		Outdoors bool     `json:"outdoors"`
		Ahead    bool     `json:"ahead"`
		People   []string `json:"people" max:"12" one:"cast"`
		Look     string   `json:"look" max:"500"`
	} `json:"places" max:"8"`
}

// placeNamed is the place a model means by a name.
func (s *Script) placeNamed(name string) *Place {
	return find(s.Places, func(p *Place) bool { return slug(p.Name) == slug(name) })
}

// samePlace is the name of a place without a remark on what happens there, when that is one of the others: "The Parlour by
// Night (After the Wish)" would be drawn as another room than "The Parlour by Night". After a collapse it is another.
func samePlace(name string, others []string) string {
	plain := bracketed.ReplaceAllString(name, "")
	if inALight.MatchString(name) || wrecked.MatchString(name) || !slices.ContainsFunc(others, func(other string) bool { return slug(other) == slug(plain) }) {
		return name
	}
	return plain
}

// places divides a part of the book by where it plays.
func (o *outliner) places(ctx context.Context, chapter int, part []Paragraph) ([]stretch, error) {
	s := o.script
	first, last := part[0].Number, part[len(part)-1].Number
	var hints strings.Builder
	for _, p := range part {
		if words := jumpsBack.FindString(p.Text); words != "" {
			fmt.Fprintf(&hints, "- Paragraph %d says %q. When the story jumps back there, a place starts there, and the one before it is ahead.\n", p.Number, words)
		}
	}
	for _, p := range part[1:] {
		if words := goesOut.FindString(p.Text); words != "" {
			fmt.Fprintf(&hints, "- Paragraph %d says %q. When somebody of CAST goes out there, a place outdoors starts there.\n", p.Number, words)
		}
	}
	for _, c := range s.Characters {
		for _, each := range o.changes[c.ID] {
			if each.paragraph > first && each.paragraph <= last {
				fmt.Fprintf(&hints, "- In paragraph %d %s puts on other clothes (%s). When that is to go out, the next place starts after it.\n", each.paragraph, c.Name, each.outfit)
			}
		}
	}
	var known strings.Builder
	for _, p := range s.Places {
		fmt.Fprintf(&known, "- %s: %s\n", p.Name, p.Look)
	}
	cast, ids := s.castList(nil)
	answer, err := put(ctx, o, question[placeAnswer]{
		rules:   placeRules,
		about:   fmt.Sprintf("KNOWN:\n%s\nCAST:\n%s\n%s\nPARAGRAPHS:\n%s", known.String(), cast, hints.String(), numbered(part)),
		choices: map[string][]string{"cast": ids},
		check: func(a *placeAnswer) error {
			if len(a.Places) == 0 {
				return errors.New("there are no places")
			}
			// What comes before the first place the model names plays there too.
			a.Places[0].First = first
			var names []string
			for _, each := range a.Places {
				names = append(names, each.Name)
			}
			for _, p := range s.Places {
				names = append(names, p.Name)
			}
			for i := range a.Places {
				a.Places[i].Name = samePlace(a.Places[i].Name, names)
			}
			for i := len(a.Places) - 1; i > 0; i-- {
				before := &a.Places[i-1]
				if before.First == a.Places[i].First {
					// Someone who goes down the stairs to the parlour in one paragraph is in the parlour. Asked again, a model
					// gave the stairs that paragraph three times, and the film had no script.
					a.Places = slices.Delete(a.Places, i-1, i)
				} else if slug(before.Name) == slug(a.Places[i].Name) && before.Ahead == a.Places[i].Ahead {
					for _, who := range a.Places[i].People {
						if !slices.Contains(before.People, who) {
							before.People = append(before.People, who)
						}
					}
					a.Places = slices.Delete(a.Places, i, i+1)
				}
			}
			var looks []error
			for i := range a.Places {
				each := &a.Places[i]
				each.Look = director.Steady(each.Look)
				if i > 0 && each.First < a.Places[i-1].First || each.First > last {
					return fmt.Errorf("%q starts at paragraph %d: places are in the order of the paragraphs, %d to %d", each.Name, each.First, first, last)
				}
				if slug(each.Name) == "" || each.Look == "" {
					return fmt.Errorf("the place at paragraph %d needs a name and a look", each.First)
				}
				// The look of a place that the answer has already is not used, and may say "as before".
				again := false
				for _, before := range a.Places[:i] {
					again = again || slug(before.Name) == slug(each.Name)
				}
				if s.placeNamed(each.Name) == nil && !again {
					for _, f := range s.reviewPlace(each.Name, each.Look) {
						looks = append(looks, errors.New(f.String()))
					}
				}
			}
			if len(looks) > 0 {
				return better{errors.Join(looks...)}
			}
			for i, each := range a.Places {
				to := last
				if i+1 < len(a.Places) {
					to = a.Places[i+1].First - 1
				}
				for _, c := range s.Characters {
					if len(each.People) == 0 && slices.ContainsFunc(part[each.First-first:to-first+1], func(p Paragraph) bool { return named(p.Text, c.Name) }) {
						return better{fmt.Errorf("nobody is at %q, and its paragraphs name %s: say who is there, or leave it empty when they are only talked about", each.Name, c.Name)}
					}
				}
			}
			return nil
		},
	})
	if err != nil {
		return nil, err
	}
	var found []stretch
	for i, each := range answer.Places {
		place := s.placeNamed(each.Name)
		if place == nil {
			s.Places = append(s.Places, Place{ID: s.free(each.Name), Name: each.Name, Look: each.Look, Outdoors: each.Outdoors})
			place = &s.Places[len(s.Places)-1]
		}
		to := last + 1
		if i+1 < len(answer.Places) {
			to = answer.Places[i+1].First
		}
		here := stretch{chapter: chapter, place: place.ID, people: each.People, paragraphs: part[each.First-first : to-first]}
		if each.Ahead {
			here.ahead = last
		}
		found = append(found, here)
	}
	return found, nil
}

type pointAnswer struct {
	Points []struct {
		Paragraph int    `json:"paragraph"`
		Told      string `json:"told" one:"tellings"`
		Summary   string `json:"summary" max:"200"`
	} `json:"points" max:"16"`
}

// points lists what the film has to tell of a part, and adds each to the paragraph that has it.
func (o *outliner) points(ctx context.Context, part []Paragraph, at map[int][]string) error {
	first, last := part[0].Number, part[len(part)-1].Number
	answer, err := put(ctx, o, question[pointAnswer]{
		rules:   pointRules,
		about:   "PARAGRAPHS:\n" + numbered(part),
		choices: map[string][]string{"tellings": keys(tellings)},
		check: func(a *pointAnswer) error {
			if len(a.Points) == 0 {
				return errors.New("there are no points")
			}
			for _, p := range a.Points {
				if p.Paragraph < first || p.Paragraph > last {
					return fmt.Errorf("paragraph %d is not one of these, %d to %d", p.Paragraph, first, last)
				}
			}
			if n, most := len(a.Points), limitsNow().PointsAtOnce.count(); n >= most {
				return better{fmt.Errorf("the list was full after %d points, the last of paragraph %d: list the six to twelve that matter most of all paragraphs up to %d", n, a.Points[n-1].Paragraph, last)}
			}
			return nil
		},
	})
	if err != nil {
		return err
	}
	for _, p := range answer.Points {
		id := fmt.Sprintf("point-%d", len(o.script.Points)+1)
		o.script.Points = append(o.script.Points, StoryPoint{ID: id, Told: p.Told, Summary: p.Summary})
		at[p.Paragraph] = append(at[p.Paragraph], id)
	}
	return nil
}

// shotsFor divides shots between stretches by how much film each needs. Every one gets at least one. When a person asks
// for more than the book fills, no shot is left with less than one line's worth of it.
func shotsFor(stretches []stretch, wanted int) []int {
	now := limitsNow()
	least := now.WordsPerShot.Value
	if wanted > 0 {
		least = now.WordsPerQuote.Value
	}
	counts := make([]int, len(stretches))
	for i := range counts {
		counts[i] = 1
	}
	for total := len(stretches); wanted == 0 || total < wanted; total++ {
		neediest, most := -1, least
		for i, each := range stretches {
			if words := weight(each.paragraphs) / float64(counts[i]); words > most {
				neediest, most = i, words
			}
		}
		if neediest < 0 {
			break
		}
		counts[neediest]++
	}
	return counts
}

// scenes divides a stretch between paragraphs into scenes of a few shots each, with about as much film in each shot. One
// question about a long conversation got five shots for it, and the last of them had six points of the story and two lines.
func (each stretch) scenes(shots int) []stretch {
	most := limitsNow().ShotsPerScene.count()
	number := min((shots+most-1)/most, len(each.paragraphs))
	needed, told := weight(each.paragraphs)/float64(number), 0.0
	var found []stretch
	from := 0
	for n := range number {
		to, left := from+1, number-n-1
		told += weight(each.paragraphs[from:to])
		for to < len(each.paragraphs)-left && (left == 0 || told < needed*float64(n+1)) {
			told += weight(each.paragraphs[to : to+1])
			to++
		}
		scene := each
		scene.paragraphs, scene.goesOn = each.paragraphs[from:to], n > 0
		scene.shots = min(most, shots*(n+1)/number-shots*n/number)
		found, from = append(found, scene), to
	}
	return found
}

type shotAnswer struct {
	Title string `json:"title" max:"60"`
	Shots []struct {
		First     int      `json:"first"`
		Events    []string `json:"events" max:"8" each:"100"`
		Cast      []string `json:"cast" max:"6" one:"cast"`
		Continues bool     `json:"continues"`
		Leaves    []string `json:"leaves" max:"6" one:"cast"`
	} `json:"shots" max:"10"`
}

// castList is the characters a question may name, a line and an ID for each: those of "only", or all when it is nil.
func (s *Script) castList(only []string) (list string, ids []string) {
	var lines strings.Builder
	for _, c := range s.Characters {
		if only == nil || slices.Contains(only, c.ID) {
			ids = append(ids, c.ID)
			fmt.Fprintf(&lines, "- %s: %s, %s\n", c.ID, c.Name, c.Description)
		}
	}
	return lines.String(), ids
}

// held are the people of a stretch, and whom one of them has in their arms at the end of the scene before it: the next
// paragraphs need not name a cat that is carried through them.
func (o *outliner) held(each stretch) []string {
	people := slices.Clip(each.people)
	if n := len(o.script.Scenes); n > 0 && o.script.Scenes[n-1].Chapter == each.chapter {
		for _, c := range o.carried {
			if slices.Contains(each.people, c.by) && !slices.Contains(people, c.who) {
				people = append(people, c.who)
			}
		}
	}
	return people
}

// passes is what a shot changes in who is away from its place: who is in it is there, and who leaves in it is gone after it.
func (shot *Shot) passes(away map[string]bool) {
	for _, member := range shot.Cast {
		delete(away, member.Who)
	}
	for _, who := range shot.Leaves {
		away[who] = true
	}
}

// shows puts into a shot who is in it by an answer of the division: whom it lists, who does something, and whom it is done
// to when they are in the scene and have not left it. A cat was carried through a chapter without its picture, and a guest
// who has gone is talked about. unsure are those it lists who have left and begin none of its events: a room's people are
// offered to every scene of it, and such a guest stood by the door through two more.
func (s *Script) shows(shot *Shot, listed, people []string, away map[string]bool) (unsure []string) {
	ids := slices.Clone(listed)
	for _, c := range s.Characters {
		ids = append(ids, c.ID)
	}
	for _, who := range ids {
		named, acts := s.part(shot, who)
		if shot.has(who) || !acts && !slices.Contains(listed, who) && !(named && !away[who] && slices.Contains(people, who)) {
			continue
		}
		if shot.Cast = append(shot.Cast, Cast{Who: who}); away[who] && !acts {
			unsure = append(unsure, who)
		}
	}
	shot.passes(away)
	return unsure
}

// gone replays the scenes that play in a stretch's place right before it: where each of its people was last, and who has
// left. Without such a scene nobody was anywhere. A guest who had left stood by the door through the two scenes after it,
// with all of the room's people in the cast of each.
func (o *outliner) gone(before []Scene, each stretch) (last map[string]string, away map[string]bool) {
	away = map[string]bool{}
	n := len(before) - 1
	if !each.follows || n < 0 || before[n].Chapter != each.chapter || before[n].Place != each.place {
		return nil, away
	}
	from := n
	for from > 0 && !o.anew[before[from].ID] && before[from-1].Chapter == each.chapter && before[from-1].Place == each.place {
		from--
	}
	last = map[string]string{}
	for _, scene := range before[from:] {
		for _, shot := range scene.Shots {
			for _, at := range shot.Places {
				last[at.Who] = at.Who + ": " + at.Place
			}
			shot.passes(away)
			for _, who := range shot.Leaves {
				last[who] = who + ": has left"
			}
		}
	}
	maps.DeleteFunc(away, func(who string, _ bool) bool { return !slices.Contains(each.people, who) })
	return last, away
}

// divide makes a scene of a stretch of the book: its shots, with who is in them and what happens.
func (o *outliner) divide(ctx context.Context, each stretch, points map[int][]string) (*Scene, error) {
	s := o.script
	place := s.place(each.place)
	number := 1
	for _, earlier := range s.Scenes {
		if earlier.Chapter == each.chapter {
			number++
		}
	}
	scene := Scene{ID: fmt.Sprintf("ch%d-sc%d", each.chapter, number), Chapter: each.chapter, Place: each.place}
	before := "the film starts here"
	if n := len(s.Scenes); n > 0 {
		last := s.Scenes[n-1].Shots[len(s.Scenes[n-1].Shots)-1]
		before = strings.Join(last.Events, "; ")
		if !each.follows && each.ahead == 0 {
			before = "(told ahead of its time) " + before
		}
		// A scene that began with "said he, colouring slightly" gave the words to a guest who had gone: the husband is named
		// in the paragraph before it.
		if told := strings.Split(last.Source, "\n\n"); s.Scenes[n-1].Chapter == each.chapter && last.Source != "" {
			before += ". Its last paragraph: " + told[len(told)-1]
		}
	}
	cast, ids := s.castList(each.people)
	_, away := o.gone(s.Scenes, each)
	first, last := each.paragraphs[0].Number, each.paragraphs[len(each.paragraphs)-1].Number
	o.say(fmt.Sprintf("%s, %s: %d shots", scene.ID, place.Name, each.shots))
	asked := false
	answer, err := put(ctx, o, question[shotAnswer]{
		rules:   shotRules,
		about:   fmt.Sprintf("PLACE: %s: %s\nSHOTS: %d\nBEFORE: %s\nGONE: %s\nCAST:\n%s\nPARAGRAPHS:\n%s", place.Name, place.Look, each.shots, before, cmp.Or(strings.Join(slices.Sorted(maps.Keys(away)), ", "), "nobody"), cast, numbered(each.paragraphs)),
		choices: map[string][]string{"cast": ids},
		check: func(a *shotAnswer) error {
			if len(a.Shots) == 0 {
				return errors.New("there are no shots")
			}
			a.Shots[0].First = first
			var crowded []error
			share := weight(each.paragraphs) / float64(len(a.Shots))
			// Asked once: an answer that stays as it is says that they are there.
			var unsure []error
			still, since := maps.Clone(away), map[string]int{}
			for i, shot := range a.Shots {
				told := Shot{Events: shot.Events, Leaves: shot.Leaves}
				for _, who := range s.shows(&told, shot.Cast, each.people, still) {
					name := s.name(who)
					if n := since[who]; n > 0 {
						unsure = append(unsure, fmt.Errorf("shot %d has %s in its cast, and shot %d has them in its leaves. When they come back, begin an entry of the events of shot %d with %q; when they have gone, leave them out of its cast; when they stayed, take them out of those leaves", i+1, name, n, i+1, name))
					} else {
						unsure = append(unsure, fmt.Errorf("shot %d has %s in its cast, who left before these paragraphs. When they are there again, begin an entry of its events with %q; when they are not, leave them out of its cast", i+1, name, name))
					}
				}
				for _, who := range shot.Leaves {
					since[who] = i + 1
				}
				if i > 0 && shot.First < a.Shots[i-1].First || shot.First > last {
					return fmt.Errorf("shot %d starts at paragraph %d: shots are in the order of the paragraphs, %d to %d", i+1, shot.First, first, last)
				}
				if now := limitsNow(); float64(len(shot.Events))*now.SecondsPerEvent.Value > now.room(shot.Continues) {
					crowded = append(crowded, fmt.Errorf("shot %d shows %d events, and a clip has time for %d: divide it", i+1, len(shot.Events), int(now.room(shot.Continues)/now.SecondsPerEvent.Value)))
				}
				to := last
				if i+1 < len(a.Shots) {
					to = max(a.Shots[i+1].First-1, shot.First)
				}
				if holds := weight(each.paragraphs[shot.First-first : to-first+1]); to > shot.First && holds > share*limitsNow().ShareOfAShot.Value {
					crowded = append(crowded, fmt.Errorf("shot %d has paragraphs %d to %d, %.1f times its share: let the shots after it start earlier", i+1, shot.First, to, holds/share))
				}
			}
			if !asked && len(unsure) > 0 {
				asked, crowded = true, append(crowded, unsure...)
			}
			if len(crowded) > 0 {
				return better{errors.Join(crowded...)}
			}
			return nil
		},
	})
	if err != nil {
		return nil, fmt.Errorf("the shots of %s: %w", scene.ID, err)
	}
	scene.Title = cmp.Or(answer.Title, place.Name)
	still := maps.Clone(away)
	for i, planned := range answer.Shots {
		to := last + 1
		if i+1 < len(answer.Shots) {
			to = max(answer.Shots[i+1].First, planned.First+1)
		}
		paragraphs := each.paragraphs[planned.First-first : to-first]
		shot := Shot{ID: fmt.Sprintf("%s-sh%02d", scene.ID, i+1), Events: planned.Events, Leaves: planned.Leaves}
		var source []string
		for _, p := range paragraphs {
			source = append(source, p.Text)
			shot.Points = append(shot.Points, points[p.Number]...)
			delete(points, p.Number)
		}
		shot.Source = strings.Join(source, "\n\n")
		s.shows(&shot, planned.Cast, each.people, still)
		for n := range shot.Cast {
			shot.Cast[n].Outfit = o.wears(shot.Cast[n].Who, max(each.ahead, to-1))
		}
		scene.Shots = append(scene.Shots, shot)
		scene.Shots[i].Opens = scene.opens(i, planned.Continues && !o.cuts, number == 1, each.goesOn)
	}
	s.Scenes = append(s.Scenes, scene)
	return &s.Scenes[len(s.Scenes)-1], nil
}

// opens decides how a new shot follows the one before it. A take ends when someone in it changes clothes or is gone, and
// before faces drift.
func (sc *Scene) opens(n int, continues, chapter, goesOn bool) string {
	switch {
	case n == 0 && goesOn:
		return ByCut
	case n == 0 && chapter:
		return ByFade
	case n == 0:
		return ByDissolve
	case !continues:
		return ByCut
	}
	for _, member := range sc.Shots[n-1].Cast {
		if !slices.Contains(sc.Shots[n].Cast, member) {
			return ByCut
		}
	}
	take := 1
	for at := n - 1; sc.continues(at); at-- {
		take++
	}
	if take >= limitsNow().ShotsInATake.count() {
		return ByCut
	}
	return InTake
}

type framingAnswer struct {
	Size    string `json:"size" one:"sizes"`
	Side    string `json:"side" one:"sides"`
	Subject string `json:"subject" one:"subjects"`
}

type whereAnswer struct {
	Who    string `json:"who" one:"cast"`
	Place  string `json:"place" max:"140"`
	HeldBy string `json:"held_by" one:"cast"`
}

type stageAnswer struct {
	Landmarks []Landmark  `json:"landmarks" max:"10"`
	Light     string      `json:"light" max:"200"`
	UpAndDown string      `json:"up_and_down" max:"200"`
	Shots     []rowAnswer `json:"shots" max:"10"`
}

type rowAnswer struct {
	Camera   string        `json:"camera" max:"200"`
	Light    string        `json:"light" max:"120"`
	InView   []string      `json:"in_view" max:"10" each:"40"`
	Things   []string      `json:"things" max:"4" each:"120"`
	Opening  framingAnswer `json:"opening"`
	Closing  framingAnswer `json:"closing"`
	At       []whereAnswer `json:"at" max:"8"`
	Readable []string      `json:"readable" max:"4" each:"120"`
}

// where is what a row says of where someone is, empty when it says nothing.
func (row rowAnswer) where(who string) string {
	if at := find(row.At, func(at *whereAnswer) bool { return at.Who == who && at.Place != "" }); at != nil {
		return at.Place
	}
	return ""
}

// stage plans what the shots of a scene share, before any of them is written. Each is written and drawn without sight of
// the others, so what only one of them says is free to change in the next: also who is in the room while others speak.
func (o *outliner) stage(ctx context.Context, scene *Scene, each stretch) error {
	s := o.script
	place := s.place(scene.Place)
	last := each.paragraphs[len(each.paragraphs)-1].Number
	var here []Cast
	for _, who := range each.people {
		here = append(here, Cast{Who: who, Outfit: o.wears(who, max(each.ahead, last))})
	}
	// A couple struggled at the door in the last shot of one scene, and at the grate in the first of the next.
	were := "the scene starts with these shots"
	was, away := o.gone(s.Scenes[:len(s.Scenes)-1], each)
	if was != nil {
		before := s.Scenes[len(s.Scenes)-2]
		were = cmp.Or(strings.Join(slices.Sorted(maps.Values(was)), "; "), "nobody") + ". Then: " + strings.Join(before.Shots[len(before.Shots)-1].Events, "; ")
	}
	// A cat that was carried out of a room was given no row in the street, and was in none of its shots.
	var comes []carry
	if n := len(s.Scenes) - 2; each.follows && n >= 0 && s.Scenes[n].Chapter == scene.Chapter {
		for _, c := range o.carried {
			if slices.Contains(each.people, c.by) && slices.Contains(each.people, c.who) && !away[c.who] {
				comes = append(comes, c)
				if s.Scenes[n].Place != scene.Place {
					were += "; " + c.who + " comes carried by " + c.by
				}
			}
		}
	}
	cast, subjects := append([]string{""}, each.people...), []string{place.ID}
	var rows strings.Builder
	var absent []map[string]bool // for each shot, who has left when it begins
	for i, shot := range scene.Shots {
		var seen, also []string
		for _, member := range shot.Cast {
			seen = append(seen, member.Who)
		}
		for _, who := range each.people {
			if !slices.Contains(seen, who) && !away[who] {
				also = append(also, who)
			}
		}
		cast, subjects = append(cast, seen...), append(subjects, seen...)
		fmt.Fprintf(&rows, "SHOT %d. cast: %s. also in this scene: %s. continues: %t. events: %s\n%s\n\n", i+1, strings.Join(seen, ", "), cmp.Or(strings.Join(also, ", "), "nobody"), scene.continues(i), strings.Join(shot.Events, "; "), shot.Source)
		absent = append(absent, maps.Clone(away))
		shot.passes(away)
	}
	earlier := "no scene has played here yet"
	known := o.laidOut(place)
	if len(known) > 0 {
		var landmarks []string
		for _, l := range known {
			landmarks = append(landmarks, l.ID+": "+l.Place)
		}
		earlier = strings.Join(landmarks, "; ")
	}
	// A room that needs several scenes was lit anew by each, though one follows the other by a cut.
	light := ""
	for _, before := range s.Scenes[:len(s.Scenes)-1] {
		if before.Chapter == scene.Chapter && before.Place == scene.Place {
			light = before.Shots[len(before.Shots)-1].Light
		}
	}
	o.say(scene.ID + ": layout and camera")
	answer, err := put(ctx, o, question[stageAnswer]{
		rules:   stageRules,
		about:   fmt.Sprintf("PLACE: %s (%s): %s\nLANDMARKS SO FAR: %s\nLIGHT SO FAR: %s\nPEOPLE SO FAR: %s\n\n%s", place.Name, place.ID, place.Look, earlier, cmp.Or(light, "none yet"), were, rows.String()),
		choices: map[string][]string{"cast": cast, "subjects": subjects, "sizes": keys(framingSizes), "sides": keys(framingSides)},
		check: func(a *stageAnswer) error {
			if len(a.Shots) != len(scene.Shots) {
				return fmt.Errorf("there are %d rows for %d shots", len(a.Shots), len(scene.Shots))
			}
			var wrong []error
			for i, l := range a.Landmarks {
				l = s.fixed(l)
				same := find(known, func(was *Landmark) bool { return sameLandmark(was.ID, l.ID) })
				if same != nil {
					l = *same
				} else if who := s.sitter(l.ID); who != "" {
					wrong = append(wrong, fmt.Errorf("the landmark %q is named after %s, who is not always there: name it by what and where it is, like \"chair by the window\"", l.ID, who))
				}
				if a.Landmarks[i] = l; !isName.MatchString(l.ID) {
					wrong = append(wrong, fmt.Errorf("the landmark %q has no name: its id is what it is, like \"front door\"", l.ID))
				}
				if l.Place == "" {
					wrong = append(wrong, fmt.Errorf("say where the landmark %s is by the things around it, not by who sits there", l.ID))
				}
			}
			for i, row := range a.Shots {
				for _, member := range scene.Shots[i].Cast {
					if named, _ := s.part(&scene.Shots[i], member.Who); named && row.where(member.Who) == "" {
						wrong = append(wrong, fmt.Errorf("shot %d does not say where %s is", i+1, member.Who))
					}
				}
			}
			for _, c := range comes {
				if a.Shots[0].where(c.by) != "" && a.Shots[0].where(c.who) == "" {
					wrong = append(wrong, fmt.Errorf("shot 1 does not say where %s is, whom %s carried at the end of the scene before", c.who, c.by))
				}
			}
			planned := a.apply(s, scene, here, light, absent)
			for i := range planned.Shots {
				for _, f := range s.reviewPlan(planned, i) {
					wrong = append(wrong, fmt.Errorf("shot %d: %s", i+1, f))
				}
			}
			if len(wrong) > 0 {
				return better{errors.Join(wrong...)}
			}
			return nil
		},
	})
	if err != nil {
		return fmt.Errorf("the plan of %s: %w", scene.ID, err)
	}
	*scene = *answer.apply(s, scene, here, light, absent)
	o.carried = nil
	end := &scene.Shots[len(scene.Shots)-1]
	for _, at := range answer.Shots[len(answer.Shots)-1].At {
		if at.HeldBy != "" && at.HeldBy != at.Who && end.has(at.Who) {
			o.carried = append(o.carried, carry{who: at.Who, by: at.HeldBy})
		}
	}
	for _, l := range known {
		if !slices.ContainsFunc(answer.Landmarks, func(now Landmark) bool { return sameLandmark(now.ID, l.ID) }) {
			answer.Landmarks = append(answer.Landmarks, l)
		}
	}
	// One that was given no place in three answers gets another chance in the next scene.
	place.Landmarks = slices.DeleteFunc(answer.Landmarks, func(l Landmark) bool { return l.Place == "" })
	return nil
}

// sitter is whoever a landmark is named after. Three chairs were "chair-mr-gray", "chair-mrs-gray" and "chair-tomas",
// and every shot of the room was told so.
func (s *Script) sitter(id string) string {
	for _, c := range s.Characters {
		// A name of one word is a person's where the thing is theirs or named before them: "stone-steps" are no captain's.
		if slices.ContainsFunc(s.calls(&c), func(name string) bool {
			name = slug(name)
			owned := slug(possessive.ReplaceAllString(id, " "))
			if strings.Contains(name, "-") {
				return strings.Contains("-"+slug(id)+"-", "-"+name+"-") || strings.Contains("-"+owned+"-", "-"+name+"-")
			}
			return possessive.MatchString(id) && strings.Contains("-"+owned+"-", "-"+name+"-") || strings.HasSuffix(slug(id), "-"+name)
		}) {
			return c.Name
		}
	}
	return ""
}

// fixed is a landmark without what is said of who sits there and how it is just now. The picture of the place is drawn
// from it with nobody there, and the same room by day has it too: a chair was "occupied by Mr. Gray" in both.
func (s *Script) fixed(l Landmark) Landmark {
	words := func(text string) string { return " " + strings.TrimSpace(notLetter.ReplaceAllString(text, " ")) + " " }
	// Someone is called by the whole name or the first one. The last one alone can be a word, as in "Gray marble", and is
	// the person where a clause ends with it: "beside Stone".
	calls := func(clause string, c Character) bool {
		first, _, _ := strings.Cut(c.Name, " ")
		last := words(c.Name[strings.LastIndex(c.Name, " ")+1:])
		clause = words(clause)
		return strings.Contains(clause, words(c.Name)) || !title.MatchString(first) && strings.Contains(clause, words(first)) ||
			isName.MatchString(last) && clause != last && strings.HasSuffix(clause, last)
	}
	clauses := strings.FieldsFunc(l.Place, func(r rune) bool { return r == ',' || r == ';' })
	stays := slices.DeleteFunc(clauses, func(clause string) bool {
		return passing.MatchString(clause) && !position.MatchString(clause) || slices.ContainsFunc(s.Characters, func(c Character) bool { return calls(clause, c) })
	})
	l.Place = strings.TrimSpace(strings.Join(stays, ","))
	return l
}

// laidOut are the landmarks of a place, or of the same one in another light: "The Jetty by Day" is where "The Jetty" is.
func (o *outliner) laidOut(place *Place) []Landmark {
	if place.Landmarks != nil {
		return place.Landmarks
	}
	name := func(p *Place) string { return slug(inALight.ReplaceAllString(p.Name, "")) }
	for _, p := range slices.Backward(o.script.Places) {
		if p.Landmarks != nil && name(&p) == name(place) {
			return p.Landmarks
		}
	}
	return nil
}

// apply puts a plan into a scene that was divided into shots. Who is given a place in a shot is seen in it, also when only
// the others do something: someone who sits by the fire was gone in the next shot and back in the one after it. Who is out of
// view is not in the shot: H3 is sent the picture of everyone who is, and told to show them. Neither is who has left when
// it begins, whatever place the plan gives them: absent has them for each shot.
func (a *stageAnswer) apply(s *Script, divided *Scene, here []Cast, light string, absent []map[string]bool) *Scene {
	scene := *divided
	scene.Shots = slices.Clone(scene.Shots)
	light = cmp.Or(answered(a.Light), light)
	for i, row := range a.Shots {
		shot := &scene.Shots[i]
		shot.Cast = slices.DeleteFunc(slices.Clone(shot.Cast), func(member Cast) bool {
			at := row.where(member.Who)
			named, acts := s.part(shot, member.Who)
			return at == "" && !named || unseen(at) && !acts
		})
		// A take does not go on without someone who was in it.
		if scene.continues(i) && slices.ContainsFunc(divided.Shots[i].Cast, func(member Cast) bool { return scene.Shots[i-1].has(member.Who) && !shot.has(member.Who) }) {
			shot.Opens = ByCut
		}
		shot.Camera, shot.Readable = s.steady(row.Camera), row.Readable
		// Told anew for each shot, one firelight was dark in the first and bright in the next. A lamp that went out stays out.
		light = cmp.Or(answered(row.Light), light)
		shot.Light = light
		shot.Closing = Framing(row.Closing)
		if !scene.continues(i) {
			shot.Opening = Framing(row.Opening)
		}
		for _, at := range row.At {
			if member := find(here, func(c *Cast) bool { return c.Who == at.Who }); member != nil && at.Place != "" && !unseen(at.Place) && !shot.has(at.Who) && !(i < len(absent) && absent[i][at.Who]) {
				shot.Cast = append(shot.Cast, *member)
			}
			if shot.has(at.Who) {
				shot.Places = append(shot.Places, Position{Who: at.Who, Place: s.steady(at.Place)})
			}
		}
		shot.Layout = s.steady(a.layout(row.InView, row.Things, shot))
	}
	return &scene
}

// layout is what a shot shows of its scene, in words: the landmarks in view and the things it uses, and what is up and
// down. What is in view and no landmark, such as the floor, is named without a place, and who is
// in the shot is told elsewhere.
func (a *stageAnswer) layout(inView, things []string, shot *Shot) string {
	var said []string
	for _, l := range a.Landmarks {
		if slices.ContainsFunc(inView, func(id string) bool { return sameLandmark(l.ID, id) }) {
			said = append(said, l.says())
		}
	}
	for _, id := range inView {
		if !shot.has(slug(id)) && !slices.ContainsFunc(a.Landmarks, func(l Landmark) bool { return sameLandmark(l.ID, id) }) {
			said = append(said, strings.NewReplacer("_", " ", "-", " ").Replace(id))
		}
	}
	said = append(append(said, things...), answered(a.UpAndDown))
	for i := range said {
		if said[i] = strings.TrimSuffix(strings.TrimSpace(said[i]), "."); said[i] != "" {
			said[i] += "."
		}
	}
	return strings.Join(slices.DeleteFunc(said, func(s string) bool { return s == "" || noAnswer.MatchString(s) }), " ")
}

// answered is a light or a slope as the shots are told of it, nothing when the answer is "none".
func answered(text string) string {
	if text = director.SteadyLight(text); noAnswer.MatchString(text) {
		return ""
	}
	return text
}

// sameLandmark reports whether two ids are one, without what a model varies when it repeats one: "the neon sign" is
// "neon-signs".
func sameLandmark(a, b string) bool {
	plain := func(id string) string {
		return strings.TrimSuffix(strings.TrimPrefix(strings.ReplaceAll(slug(id), "_", "-"), "the-"), "s")
	}
	return plain(a) == plain(b)
}

func keys[V any](set map[string]V) []string { return slices.Sorted(maps.Keys(set)) }
