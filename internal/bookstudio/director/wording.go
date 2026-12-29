package director

import (
	"cmp"
	"fmt"
	"regexp"
	"strings"
	"sync"
)

var (
	dots      = regexp.MustCompile(`…|\.{2,}`)
	marks     = regexp.MustCompile(`[?!]{2,}`)
	spokenTag = regexp.MustCompile(`(?is)<d>(.*?)</d>`)
	language  = regexp.MustCompile(`^\s*\[\w+\]`)
	reference = regexp.MustCompile(`<(Picture|Subject|Audio) \d+>`)

	filler = regexp.MustCompile(`(?i)\b(trending on artstation|ultra[- ]detailed|highly detailed|hyper[- ]realistic|award[- ]winning|(best|high) quality|masterpiece|breathtaking|stunning|gorgeous|[48]k|uhd)\b`)
	// H3 runs without a negative prompt, and draws these where they are named.
	filmEffect = regexp.MustCompile(`(?i)\b(35mm|16mm|anamorphic|film grain|vignette|crackl(e|ing)|flicker(ing)?|vintage|analog|(film|lens|dust and) scratches|scratches (on|in|across) the (film|lens|image|picture|frame)|light leak|lens flare|letterbox|vhs|crt|overlay)\b`)
	negative   = regexp.MustCompile(`(?i)\b((no|without|never)\s+([\w'-]+)((\s+[\w'-]+){0,2})|not (wearing|visible|shown|given|specified|detailed|described|mentioned)|unspecified)`)
	// allowedNegative are the ones that were seen to keep a shot silent or unlettered and draw nothing.
	allowedNegative = regexp.MustCompile(`(?i)\b(no ?(one|body) (speaks|says)|no (dialogue|speech|spoken|narration|voiceover|music|score|writing|text|subtitles|captions|cuts?|jump cut|longer|more|one)|not speak|without (speaking|dialogue|sound|music|cutting|a cut|flipping|crossing|breaking))\b`)
	clause          = regexp.MustCompile(`[^.!?;\n]+`)

	// unsteady is what H3 draws as a damaged picture, and unsteadyLight is what a light or a sound does. "A smile flickers
	// across her face" is neither.
	unsteady      = regexp.MustCompile(`(?i)\b(flicker of|flickering|flicker|crackling|crackle)\b`)
	unsteadyLight = regexp.MustCompile(`(?i)\b(flickers|crackles)\b`)
	steady        = map[string]string{"flicker of": "trace of", "flickering": "steady", "flickers": "glows", "flicker": "glow", "crackling": "humming", "crackles": "hums", "crackle": "hum"}
	// absent is a sentence that only says what is not there, and absentEnd is the end of one that does. A sentence with an
	// exception says what is there, "no light but the lamp", and so does one that begins with a name, "No Entry".
	absent    = regexp.MustCompile(`(?i)(^|[.!?\n])\s*(?:none|(?:there (?:is|are) )?no(?:\s+[\w'-]+){1,8})\s*(?:[.;!?\n]|$)`)
	exception = regexp.MustCompile(`\b(but|except|only|other than|until|save for|No [A-Z][a-z]+)\b`)
	absentEnd = regexp.MustCompile(`(?i)(?:[,;]\s+(?:and |but )?(?:there (?:is|are) no|with no|without|no)|\s+(?:with no|without|and no))(?:\s+[\w'-]+){1,4}\s*([.;!?\n]|$)`)
)

// sentence is a line as H3 has to be given it: an ellipsis hurts how clearly it is said, and it ends in one mark.
func sentence(line string) string {
	line = dots.ReplaceAllString(line, ", ")
	line = marks.ReplaceAllStringFunc(line, func(run string) string {
		if strings.Contains(run, "?") {
			return "?"
		}
		return "!"
	})
	line = strings.TrimRight(strings.Join(strings.Fields(line), " "), " ,;:")
	if line != "" && !strings.ContainsAny(line[len(line)-1:], ".?!") {
		line += "."
	}
	return line
}

// Check refuses a prompt a person wrote that names a picture or a voice the shot does not send.
func Check(prompt string, pictures, voices int) error {
	sent := map[string]bool{}
	for n := range pictures {
		sent[fmt.Sprintf("<Picture %d>", n+1)], sent[fmt.Sprintf("<Subject %d>", n+1)] = true, true
	}
	for n := range voices {
		sent[fmt.Sprintf("<Audio %d>", n+1)] = true
	}
	for _, tag := range reference.FindAllString(prompt, -1) {
		if !sent[tag] {
			return fmt.Errorf("the prompt names %s, and the shot sends %d pictures and %d voices", tag, pictures, voices)
		}
	}
	return nil
}

// Finding is one piece of wording H3 is known to draw badly.
type Finding struct{ Code, Detail, Fix string }

// Review finds that wording in a text, outside its spoken lines.
func Review(text string) []Finding {
	text = spokenTag.ReplaceAllString(text, ".")
	var found []Finding
	seen := map[string]bool{}
	report := func(code, words, fix string) {
		if words = strings.ToLower(words); !seen[code+words] {
			seen[code+words] = true
			found = append(found, Finding{Code: code, Detail: fmt.Sprintf("%q", words), Fix: fix})
		}
	}
	for _, words := range filler.FindAllString(text, -1) {
		report("picture_filler", words, "Say what the light, the lens and the people do instead of how good the picture is.")
	}
	for _, words := range filmEffect.FindAllString(text, -1) {
		report("film_effect", words, "H3 draws the effect as damage to the picture: describe steady light and clean sound.")
	}
	for _, part := range clause.FindAllString(text, -1) {
		if words := negative.FindString(part); words != "" && !allowedNegative.MatchString(part) {
			report("negative_wording", words, "H3 draws what is named: say what is in the picture instead of what is not.")
		}
		words := strings.Fields(part)
		for i := 1; i < len(words); i++ {
			if word := strings.ToLower(words[i]); word == strings.ToLower(words[i-1]) && strings.Trim(word, "abcdefghijklmnopqrstuvwxyz") == "" && word != "had" && word != "that" {
				report("repeated_word", word+" "+word, "Write the word once.")
			}
		}
	}
	return found
}

// Steady cures the wording of Review whose cure is the same in every text. A language model that is asked again for it
// writes everything again, and may name what it was told to leave out: "steady light, without flicker".
func Steady(text string) string { return steadied(unsteady, text) }

func steadied(words *regexp.Regexp, text string) string {
	return words.ReplaceAllStringFunc(text, func(word string) string {
		cure := cmp.Or(steady[strings.ToLower(word)], word)
		if word[0] < 'a' {
			return strings.ToUpper(cure[:1]) + cure[1:]
		}
		return cure
	})
}

// SteadyLight cures what is said of a light or a sound. What it says is not there, "no external light", can go: nothing
// else in the text depends on it. In what a person or a place looks like it is a fact, "no shoes", and stays.
func SteadyLight(text string) string {
	for before := ""; text != before; {
		before = text
		for _, only := range []*regexp.Regexp{absent, absentEnd} {
			text = rewritten(only, text, func(match []string) string {
				if allowedNegative.MatchString(match[0]) || exception.MatchString(match[0]) {
					return match[0]
				}
				return match[1]
			})
		}
	}
	return strings.TrimSpace(steadied(unsteadyLight, Steady(text)))
}

const lightWords = `(?:(?:floating|hovering|mid-?air|holographic|translucent|transparent|shimmering|glowing|fading|flashing|cascading|small|large|soft|bright|red|crimson|cyan|gold|golden|blue|green|white|amber|and)[ -]+)*`

// lettered is light that such lettering throws: "holographic warning window reflections across her face".
var lettered = regexp.MustCompile(`(?i)\b(` + lightWords + `(?:floating|hovering|mid-?air|holographic)[ -]+` + lightWords + `)(?:[a-z]+[ -]+)?(?:interface|menu|notification|message|caption|warning|banner|panel|window|text|word|letter|tooltip|pop-?up|hud)s? (reflections?|light|glow|glare|gleam|shimmer)\b`)

// lightText match lettering made of light in the air: a word that marks it as that, the colours and motions around the
// word, at most one word more, then the surface. What a mark proves decides the surfaces it is paired with: a hovering
// window is light, a translucent one may be glass. Signs are in none.
var lightText = sync.OnceValue(func() []*regexp.Regexp {
	var surfaces []*regexp.Regexp
	for _, pair := range [][2]string{
		{`(?:floating|hovering|mid-?air|holographic)[ -]+`, `interface|menu|countdown|notification|message|caption|warning|banner|panel|window|text|word|letter`},
		{`(?:translucent|transparent)[ -]+`, `countdown|notification|message|caption|warning|banner`},
		{`(?:floating|hovering|mid-?air|holographic|translucent|transparent|shimmering|glowing|fading|flashing|cascading|small|large|soft|bright|red|crimson|cyan|gold|golden|blue|green|white|amber)[ -]+`, `tooltip|pop-?up|hud`},
	} {
		surfaces = append(surfaces, regexp.MustCompile(`(?i)\b(`+lightWords+pair[0]+lightWords+`)(?:[a-z]+[ -]+)?(?:`+pair[1]+`)(s?)(?: (?:box|window|panel|text|glow|timer|display|overlay)(e?s)?)?\b`))
	}
	return surfaces
})

// rewritten is a text with each match of a pattern replaced by what comes of its groups, as the text gave them. A pattern
// that is run again on the words of a match alone can miss them: in "aſoft tooltip", with the long s of an old book, a
// word begins at that letter only while there is another before it, and the panic ended the server.
func rewritten(pattern *regexp.Regexp, text string, to func(match []string) string) string {
	var out strings.Builder
	from := 0
	for _, at := range pattern.FindAllStringSubmatchIndex(text, -1) {
		match := make([]string, len(at)/2)
		for i := range match {
			if at[2*i] >= 0 {
				match[i] = text[at[2*i]:at[2*i+1]]
			}
		}
		out.WriteString(text[from:at[0]])
		out.WriteString(to(match))
		from = at[1]
	}
	out.WriteString(text[from:])
	return out.String()
}

// withoutUnreadableText replaces lettering made of light with plain frames of light: H3 writes garbled letters on every
// surface it is told carries text, and the words are drawn over the finished clip instead. Spoken lines are left alone.
func withoutUnreadableText(text string) string {
	var out strings.Builder
	from := 0
	replace := func(part string) {
		part = lettered.ReplaceAllString(part, "$1$2")
		for _, surface := range lightText() {
			part = rewritten(surface, part, func(match []string) string {
				frame := "light frame"
				if match[2] != "" || match[3] != "" {
					frame = "light frames"
				}
				return match[1] + frame + " with abstract glowing bars and no legible text or letters"
			})
		}
		out.WriteString(part)
	}
	for _, tag := range spokenTag.FindAllStringIndex(text, -1) {
		replace(text[from:tag[0]])
		out.WriteString(text[tag[0]:tag[1]])
		from = tag[1]
	}
	replace(text[from:])
	return out.String()
}

func withoutThe(name string) string {
	if len(name) > len("the ") && strings.EqualFold(name[:len("the ")], "the ") {
		return name[len("the "):]
	}
	return name
}

// Do not carry the background of a character sheet into the scene.
var portraitSetting = regexp.MustCompile(`(?i)(?:single figure )?(?:on a )?(?:(?:clean )?neutral gr[ae]y studio backdrop|clean studio backdrop|plain neutral studio background|character turnaround sheet|isolated on (?:a )?white background)\b`)
