package bookstudio

import (
	"regexp"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

// The English a book and a script are read by. No phrase here belongs to one story.
// properName is a name as a book writes one: "Mr. Gray", "Ines", "Harbour-Master Stone".
const properName = `(?:(?:Mr|Mrs|Ms|Miss|Dr|Sir|Lady)\.?\s+)?[A-Z][\w'’-]+(?:\s+[A-Z][\w'’-]+)*`

// epithet is a definite-article role or description a book uses to attribute speech: "the boy", "the old man", "the sergeant-major".
const epithet = `[Tt]he\s+[a-z]+(?:-[a-z]+)*(?:\s+[a-z]+(?:-[a-z]+)*){0,2}`

// In “Tomas told Ines”, the name after told is the listener.
const invertedSpeech = `(?:said|asked|agreed|explained|yelled|shouted|bawled|muttered|replied|called|whispered|cried|gasped|exclaimed|groaned|snapped|growled|mumbled|screamed|murmured|announced|declared|continued|added|answered|inquired|repeated)`

const speechVerb = `(?:told|` + invertedSpeech + `)`

const speechSubject = `(?:` + properName + `|he|she|they|I|(?:the|his|her) [a-z-]+)`

// notVisible is said of who is not in the picture; "barely visible" is in it.
const notVisible = `\b(not|no longer|never)( yet)? visible\b|n['’]t visible\b`

// amount is one word of a number or of the money it counts.
const amount = `([£$€]?\d[\d,.:]*(st|nd|rd|th|s)?\b|\b((twen|thir|for|fif|six|seven|eigh|nine)ty|(thir|four|fif|six|seven|eigh|nine)teen|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|hundred|thousand|million|pounds?|shillings?|pence|dollars?|cents?|euros?)\b)`

var (
	heading    = regexp.MustCompile(`(?i)^(#+\s+\S.*|((chapter|part|act|section|book)\s+(\d+|[ivxlc]+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|the\s+\w+)|prologue|epilogue)\b([.:]?|.{0,80}[^.!?,;:"”])|[ivxlc]{1,7}[.:]?)$`)
	thoughtTag = regexp.MustCompile(`(?i)<\s*/?\s*think\s*>`)
	// Printed emphasis and footnote signs in Gutenberg dialogue are silent.
	printedEmphasis = regexp.MustCompile(`(^|[^\pL\pN_])_([^_\n]+)_($|[^\pL\pN_])`)
	// A speech that goes on in the next paragraph is not closed in this one.
	quoted = regexp.MustCompile(`(?m)["“][^"”\n]{2,}(["”]|$)`)
	// Only a speech tag and manner of delivery may remain between
	// lines. An action such as "she said, lifting the glass" needs a writer.
	speechTag    = regexp.MustCompile(`^(?:(` + speechVerb + `) ` + speechSubject + `|` + speechSubject + ` (` + speechVerb + `))(?:,? ([a-z-]+ly|with (?:[a-z-]+ )*(?:force|emphasis|violence|anger|surprise|delight)))?$`)
	castFields   = regexp.MustCompile(`(?i)(?:^|[,;.]\s*)(?:seen|speaks|animal|tells):\s*(?:true|false)\b`)
	voiceFields  = regexp.MustCompile(`(?i)(?:^|\s+)(?:tone|sample):\s*`)
	innerThought = regexp.MustCompile(`(?:^|[,?!.]\s+)(?:he|she|they|` + epithet + `|` + properName + `)\s+thought\b`)
	firstPerson  = regexp.MustCompile(`(?i)\b(i|me|my|mine|myself|we|us|our|ours|ourselves)\b`)
	// A lowercase quotation used as part of a noun phrase or indirect
	// statement can be a term in the prose, as in "made for ‘speed’".
	termPrefix = regexp.MustCompile(`(?i)\b(?:a|an|the|and|or|but|for|of|to|from|in|on|with|by|as|that|he|she|it|they|we|you|i)\s+$`)
	termStart  = regexp.MustCompile(`^["“]['’]?\p{Ll}`)
	// An illustration may have a quoted caption. Neither is part of the dialogue.
	illustration = regexp.MustCompile(`(?i)^\[\s*illustration\s*(:[^\]]*)?\]$`)
	// A story sets a machine's or a loudspeaker's words apart by a label ("Warning!", "Quest updated:"), by marks around
	// the whole paragraph, by capitals (inCapitals), or by how public notices speak.
	noticeLabel = regexp.MustCompile(`(?i)^\W*((new|quest|level|system|task|mission)\s+)?(achievement|notification|notice|warning|alert|attention|announcement|quest|mission|reward|update|updated|unlocked|level\s+up|message|status|error)\b[^.!:\n]{0,40}[!:]`)
	noticeMarks = regexp.MustCompile(`^(\[[^\]]+\]|<[^>]+>|\*{1,3}[^*]+\*{1,3}|_[^_]+_)$`)
	noticeSpeak = regexp.MustCompile(`(?i)\b(take\s+note|be\s+advised|attention,?\s+(all|please|everyone|passengers|citizens|residents)|this\s+is\s+(a\s+(public|recorded|final|general)|an\s+(automated|official|emergency))\b)`)
	machine     = regexp.MustCompile(`(?i)\b((voice|speakers?|loudspeakers?|tannoy|intercom)\s+(boomed|announced|echoed|crackled|blared|droned)|(metallic|synthesi[sz]ed|recorded|automated|disembodied)\s+voice|over\s+the\s+(intercom|loudspeaker|tannoy|speakers?|pa)|the\s+system\s+(said|announced|replied|warned|chimed))\b`)
	clothes     = regexp.MustCompile(`(?i)\b(wear(s|ing)?|wore|cloth(es|ing)|undress(ed)?|dress(ed|es)?|naked|barefoot|(put|puts|putting|pulled|pulls|pulling|slipped|slips|threw|shrugged|jammed)\s+on|took\s+off|pyjamas|pajamas|underwear|boxers|pants|trousers|jeans|shirt(less)?|sweater|hoodie|jacket|coat|suit|robe|bathrobe|towel|uniform|armou?r|hat|cap|scarf|gloves|boots|shoes|sandals|slippers)\b`)
	// midSentence is a name after a small letter or a comma, where a capital is no sentence's first.
	midSentence = regexp.MustCompile(`[a-z,;]\s+(` + properName + `)`)
	possessive  = regexp.MustCompile(`['’](s\b|\s|$)`)
	// goesOut is somebody who leaves a room for the outdoors in one sentence, which is easily read over.
	goesOut    = regexp.MustCompile(`(?i)\b(jump(s|ed)?|ran|runs?|rush(es|ed)?|went|go(es)?|step(s|ped)?|walk(s|ed)?|climb(s|ed)?|hurr(y|ies|ied)|storm(s|ed)?)\s+(\w+\s+){0,2}(outside|outdoors|((on|in)?to|up|down|along) the (street|road|path|garden|yard|sidewalk|pavement))\b`)
	wakes      = regexp.MustCompile(`(?i)\b(awoke|woke|awakes|wakes up|awakened)\b`)
	lightShift = regexp.MustCompile(`(?i)\b(the sun (was|went|had gone) down|went to bed in the dark|no light on the table|in the dark(ness)?|by moonlight|before (daylight|dawn)|the next (morning|day|evening|night)|at (sunset|dusk|dawn|nightfall|midnight)|dreamed of [A-Z]\w*)\b`)
	jumpsBack  = regexp.MustCompile(`(?i)\b((let me|let's|i'll|i should|i need to|i have to) back up|(minutes|hours?|days|weeks|months|years) earlier|earlier that (night|evening|day|morning|afternoon)|before (all )?(this|that) (started|began|happened))\b`)

	// attribution is the book's "I shouted, turning round" after a closing quotation mark, up to the next quotation. Without
	// the mark the same words are narration ("So I called her up").
	attribution     = regexp.MustCompile(`(?i)(["”]|[.,!?]['’])\s*,?\s*(?:I|he|she|they)\s+(?:said|asked|yelled|shouted|muttered|replied|called|whispered|cried|gasped|exclaimed|groaned|snapped|growled|mumbled|screamed|thought|blurted|commanded|ordered|murmured|announced|declared|recalled|continued|added|answered)\b(?:\w['’]\w|[^"“”'‘’])*`)
	saidBy          = regexp.MustCompile(`^\s*(?:` + invertedSpeech + `\s+(?:the ([a-z]+-[a-z]+)|(` + properName + `)|(` + epithet + `))|(` + properName + `|` + epithet + `)\s+` + speechVerb + `)\b`)
	saidByPronoun   = regexp.MustCompile(`^\s*(?:(?i:he|she|they|I)\s+` + speechVerb + `|` + speechVerb + `\s+(?i:he|she|they|I))\b`)
	introducesQuote = regexp.MustCompile(`^\s*[:,]\s*["“]`)
	saysNext        = regexp.MustCompile(`\b(?:(?:Then|Finally|But|And)\s+)?(` + properName + `|` + epithet + `)\s+` + speechVerb + `\s*[:,]\s*$`)
	saidInside      = regexp.MustCompile(`(?i),\s*(I|he|she|they)\s+(said|asked|yelled|shouted|muttered|replied|answered|whispered|repeated|cried|screamed|gasped)\b`)
	// quotation is something the person says, put into the description of their voice: a sentence, or some words at its end.
	// A "surfer" drawl and a '50s announcer are descriptions.
	quotation   = regexp.MustCompile(`[\s;:,.]*(^|\s)(["“]([^"“”]*[.!?…]["”]|([^"“”\s]+\s+){3}[^"“”]*["”]?\s*$)|['‘](.*[.!?…]['’]|([^\s]+\s+){3}.*['’]\s*$))`)
	speakerName = regexp.MustCompile(`(?i)^(narrator|(\w+\s+){0,2}(ai|announcer))\s*:\s*`)
	// A subtitle ends with a sentence, and "Mr." ends none.
	sentenceEnd = regexp.MustCompile(`[.!?…]["'”’)]*$`)
	titleEnd    = regexp.MustCompile(`\b(Mr|Mrs|Ms|Dr|St)\.$`)
	noAnswer    = regexp.MustCompile(`(?i)^\W*(none|nothing|n/?a|not applicable)\W*$`)
	// A reference alone adds no lighting information. A change such as
	// "as before, but the lamp is out" must still reach the shot.
	sameLight = regexp.MustCompile(`(?i)^\s*(unchanged|same|as before|(same as|as in|unchanged from) (the )?((previous|last) (shot|scene)|(shot|scene) before))[.\s]*$`)
	noLine    = regexp.MustCompile(`(?i)^[(\[\s]*(no\s+(dialogue|line|speech)|none|silent|silence|n/?a|\.\.\.)[)\]\s.]*$`)

	closer        = regexp.MustCompile(`(?i)\b(push(es|ing)?|zoom(s|ing)?|doll(y|ies|ying)|creep(s|ing)?|eas(e|es|ing)|drift(s|ing)?|camera( slowly| smoothly| steadily)? mov(es|ing))[ -]+((very|a|slowly|smoothly|steadily|gently|slightly|subtly|little|fraction) )*(in|closer|tighter)\b`)
	negatedCloser = regexp.MustCompile(`(?i)\b(never|not|does\s+not|doesn['’]t|do\s+not|don['’]t|without)\s+(?:camera\s+)?$`)
	fixedCamera   = regexp.MustCompile(`(?i)\b(?:static|locked[- ]off|still camera|fixed camera)\b|(?:^|,)\s*still\.?\s*$`)
	bracketed     = regexp.MustCompile(`\s*\([^)]*\)$`)
	wrecked       = regexp.MustCompile(`(?i)\b(ruin|collaps|destr[ou]|wreck|burn|flood|broken|explo|damag|rubble)`)
	// inALight ends the name of a place that is drawn again in another light: "The Jetty by Day".
	inALight = regexp.MustCompile(`(?i)[\s,(]+((by|at|in|before|after)\s+(the\s+)?)?(day(light|time|break)?|night(fall|time)?|dawn|dusk|sunrise|sunset|noon|morning|evening|afternoon|twilight|moonlight|lamplight|firelight|sun(light|shine)?|rain|snow|fog|storm|darkness|dark)\)?$`)
	// wentDark ends the name of a place whose light has gone out: "The Jetty in the Dark".
	wentDark  = regexp.MustCompile(`(?i)\bdark(ness)?\)?$`)
	dressing  = regexp.MustCompile(`(?i)\b(grab(s|bing)?|snatch(es|ing)?|(put|putt|pull|slip|shrug|throw)(s|ing|ping|ging)?\s+(on|off|into)|slid(es|ing)\s+into|squeez(es|ing)\s+into|tak(es|ing)\s+off|undress(es|ing)?|dress(es|ing))\b`)
	leaves    = regexp.MustCompile(`(?i)\b(leav(es|ing)|exit(s|ing)?|depart(s|ing)?|walk(s|ing)? (out|away|off)|run(s|ning)? (out|away|off|from)|disappear(s|ing)?|vanish(es|ing)?|out of (sight|frame|view)|gone|falls? away|clos(es|ing) the door behind)\b`)
	mouth     = regexp.MustCompile(`(?i)\b(lips?|mouths?)\b`)
	bareFeet  = regexp.MustCompile(`(?i)\b(barefoot|bare\s+feet)\b`)
	footwear  = regexp.MustCompile(`(?i)\b(shoes|boots|sandals|slippers|sneakers|trainers|heels|clogs|crocs|loafers|wellingtons)\b`)
	busy      = regexp.MustCompile(`(?i)\b(holding|carrying|cradling|clutching|hugging|leaning (on|out|against)|sitting|seated|kneeling|knitting|sewing|(reading|writing|playing|eating|drinking|smoking) (an?|the|his|her|their|at|by|in))\b`)
	notLetter = regexp.MustCompile(`[^\pL\pN]+`)
	// passing is what a thing is for a while: who has it, what burns in it, whether it is seen. position is where it is.
	passing  = regexp.MustCompile(`(?i)\b(occupied|taken|seated|sitting|burning|burns|lit|unlit|glow(s|ing)?|dark|dim|bright(ly)?|open|shut|closed|ajar|visible)\b`)
	position = regexp.MustCompile(`(?i)\b(walls?|left|right|middle|cent(er|re)|corner|end|beside|behind|above|below|under|over|opposite|near|between|against|next to|in front of|facing|leading|leads)\b`)
	// outOfView is said of who the camera does not see, or of a row that only says that they are not there. They are seen
	// all the same when arrives or comesBack says that they come in, when ownPart right before it says that it is a part of
	// them or of the room ("legs out of frame", "the stairs, which rise out of frame"), and when lookedAt says that it is
	// what they look at or speak to, somebody else, or where they go ("watching the door out of frame", "by the hearth; Tomas
	// off-screen", "walks out of frame"). whereAt makes a place of a part: "at the foot of the stairs", "on her knees by the bed".
	outOfView = regexp.MustCompile(`(?i)\bout[ -]of[ -](the |this )?(camera(['’]s)? )?(view|sight|frame|picture|shot|scene)\b|\b(outside (of )?|beyond |hidden from )(the |this )?(camera(['’]s)? )?(view|sight|frame|shot|scene)\b|\b(not|no longer|never)( yet)? (in|on)[ -]?(the |this )?(camera(['’]s)? )?(view|sight|frame|picture|shot|scene|room|screen)\b|\b(not|no longer|not yet) (present|seen|shown|here|there|arrived|entered)\b|\boff[ -]?(screen|camera|frame|stage)\b|\bhidden from (the )?camera\b|\bbehind the camera\b|\bunseen\b|^\W*(absent|none|n/?a|((has|have) )?(left|gone|exited)( (the room|upstairs|to bed|home|out))?)\W*$|` + notVisible)
	ownPart   = regexp.MustCompile(`(?i)((^|[\s,;(])(legs?|feet|foot|hands?|arms?|head|face|features|shoulders?|knees?|tail|body|(his|her|their|its) back|half of|rest of (him|her|them|it)|himself|herself) ([\w-]+ ){0,4}|(^|[\s,;(])(half|partly|partially) |(^|[,;(] ?)back |\b(which|that) ([\w-]+ ){0,3}(rise|lead|run|go|continue|extend|climb|stretch)e?s? ([\w-]+ ){0,3})$`)
	whereAt   = regexp.MustCompile(`(?i) (of|by|on|behind|in|at) (the|a|an|his|her|their|its) | behind (?-i:[A-Z])`)
	lookedAt  = regexp.MustCompile(`(?i)(\b(look(s|ed|ing)?|gaz(e|es|ed|ing)|star(e|es|ed|ing)|glanc(e|es|ed|ing)|peer(s|ed|ing)?|point(s|ed|ing)?|fac(es|ing)|eyes) ([\w.'’-]+,? ){0,4}\(?|\bwatch(es|ing)? (the|a|an|his|her|their|someone|something|(?-i:[A-Z])[\w'’-]*),? ([\w-]+,? ){0,3}\(?|\b(listen|talk|speak|turn)\w* (to|toward|towards|with) (([\w.'’-]+,? ){1,3}(\(|who (is|are) )|(someone|something|somebody) )|\breach(es|ing)? for ([\w-]+ ){1,3}|[,;:(] ?(?-i:[A-Z][\w'’-]+),? (is )?|\b(go(es|ing)|walk(s|ing)|step(s|ping)|run(s|ning)|mov(es|ing)|head(s|ing)|later|then) )$`)
	notSeen   = regexp.MustCompile(`(?i)` + notVisible)
	arrives   = regexp.MustCompile(`(?i)\b(enter(s|ing)?|com(es|ing) in(to)?|step(s|ping)? in(to)?|initially|at first|until|visible)\b`)
	comesBack = regexp.MustCompile(`(?i)\b((com(e|es|ing)|step(s|ping)?) back in(to)?|walk(s|ing) back in|(com(e|es|ing)|walk(s|ing)|step(s|ping)?) (back )?in (from|through|at)|com(es|ing) through|return(s|ing) from|arriv(es|ing))\b`)
	// outside is where somebody is that no room has. inRoom makes a room of it, "in the garden room", and looksOut is
	// somebody who only sees it: "at the window, watching the children in the yard".
	outside  = regexp.MustCompile(`(?i)\b(on|in|along) (the |a )?([\w-]+ )?(sidewalk|pavement|street|road|garden|yard|lane)\b`)
	looksOut = regexp.MustCompile(`(?i)\b(look|watch|gaz|star|fac|peer|overlook|open|point|eyes|view|window)\w*( \w+){0,3} $`)
	// A camera "positioned on the sidewalk" is outdoors as well.
	camOut     = regexp.MustCompile(`(?i)\b(on|from) the ([\w-]+ )?(sidewalk|pavement|street|road)\b`)
	inRoom     = regexp.MustCompile(`(?i)^[ -](room|side|door\w*|window|map|level|floor)\b`)
	refersBack = regexp.MustCompile(`(?i)\bas( it was)? (before|above|earlier|previously)\b|\b(same as|identical to|unchanged from) (before\b|above\b|earlier\b|previously\b|(the )?((previous|earlier|last|first|other)\b|(?-i:[A-Z])\w*))|\b(same as|identical to|unchanged from|as (in|at|for)) (the )?((previous|earlier|last|first|other) )?(chapter|scene|paragraph|shot)s?\b|\bas (previously|already|earlier) described\b|\bas described( (above|before|earlier|previously|in|for)\b|[.,;:)]|$)|^(see|(the )?same as|identical to|unchanged)\b`)
	// seat holds one person: "in the armchair by the fire", "in armchair-left".
	seat   = regexp.MustCompile(`(?i)\bin (the ([\w-]+ )?)?(arm)?chair\b[^,;.]*`)
	isName = regexp.MustCompile(`\pL{3}`)
	// describes is a first word of a name that says what somebody is like: "Old Tomas", "Little Ines".
	describes = regexp.MustCompile(`(?i)^(old|young|little|big|great|poor|dear|good|mad|fat|tall|blind|black|white|red|gr[ae]y|green|blue|brown)$`)
	title     = regexp.MustCompile(`^(Mr|Mrs|Ms|Miss|Dr|Sir|Lady|The|An?)\b`)
	hyphened  = regexp.MustCompile(`\pL+(-\pL+)+`)
	// inFigures is an amount, which a speech recogniser may write in figures: "a hundred pounds" and "£100" are one each.
	inFigures = regexp.MustCompile(`(?i)(\ban?\s+)?` + amount + `([\s-]+(and\s+)?` + amount + `)*`)
	// apostrophe is one within a word: "he'd" is one word, and the same one with a curly mark.
	apostrophe = regexp.MustCompile(`\b['’]\b`)
)

// wordings are phrases a video model is known to draw or say wrongly in the text of a shot.
var wordings = []struct {
	code   string
	words  *regexp.Regexp
	reason string
	fix    string
}{
	{"asks_for_readable_text", regexp.MustCompile(`(?i)\b(countdown|timer|subtitle text|text panel|tooltip window|(notification|achievement|hovering) (banner|window|notification)s?|fading (red |golden )?words|letter(ed|ing)|(sign|screen|panel|window|board|poster|label|banner)[^.;]{0,60} ((reading|reads|says|saying|the words?) (["'“‘]|(?-i:[A-Z0-9]))|(displaying|showing) (["'“‘]|(?-i:[A-Z0-9]{2}))))\w*`),
		"H3 writes garbled letters", "Give the surface its shape, colour and light, and list its words as readable."},
	{"light_on_a_body", regexp.MustCompile(`(?i)\b(ember|flame|fire|cigarette|torch|laser)\s+on\s+\S+\s+(bare\s+)?(chest|face|skin|arm|shoulder|back)\b`),
		"H3 sets the body on fire", "Write the light it throws: \"ember glow across his chest\"."},
	{"cut_inside_a_shot", regexp.MustCompile(`(?i)\b(cut(s|ting)?\s+(back\s+)?to|jump\s+cut|frames?\s+\d+(\s*[-–]\s*\d+)?\s*:)`),
		"a shot is one take", "Move the camera there, or make it two shots."},
	{"voice_in_the_picture", regexp.MustCompile(`(?i)\b(voice-?over|narrat(or|ion|es|ing)|monologue|(disembodied|robotic)\s+voice)\b`),
		"H3 makes a voice say something", "Describe only what is seen and the sounds of the place; the narrated line belongs to a beat."},
	{"reasoning_leaked", regexp.MustCompile(`(?i)<\s*/?\s*think\s*>|\bthinking\s+process\s*:|\blet['’]s\s+(carefully\s+)?(analyze|think\s+step\s+by\s+step)\b`),
		"model reasoning leaked into the script text", "Keep only the visible action or spoken line, without reasoning notes."},
}

func inCapitals(s string) bool {
	return len(strings.Fields(s)) >= 3 && strings.ToUpper(s) == s && strings.ToLower(s) != s
}

// isNotice reports whether a story sets words apart as a machine's, a loudspeaker's or a printed notice's.
func isNotice(words string) bool {
	words = strings.Trim(strings.TrimSpace(words), `"“”`)
	return noticeLabel.MatchString(words) || noticeMarks.MatchString(words) || noticeSpeak.MatchString(words) || inCapitals(words)
}

// unseen reports whether someone is where the camera does not see them.
func unseen(place string) bool {
	if arrives.MatchString(notSeen.ReplaceAllString(place, "")) || comesBack.MatchString(place) {
		return false
	}
	return slices.ContainsFunc(outOfView.FindAllStringIndex(place, -1), func(at []int) bool {
		before := place[:at[0]]
		part := ownPart.FindString(before)
		for part != "" && whereAt.MatchString(part) {
			_, rest, _ := strings.Cut(strings.TrimLeft(part, " ,;("), " ")
			part = ownPart.FindString(rest)
		}
		// Who looks "from" there is there.
		looks := lookedAt.FindString(before)
		return part == "" && (looks == "" || strings.HasSuffix(looks, " from "))
	})
}

// outdoors reports whether a place is one that no room has: "standing on the snowy sidewalk".
func outdoors(place string) bool {
	at := outside.FindStringIndex(place)
	return at != nil && !inRoom.MatchString(place[at[1]:]) && !looksOut.MatchString(place[:at[0]]) && !arrives.MatchString(place)
}

// described is what a voice is like, without a line of its own that a model adds to it.
func described(voice string) string {
	if at := voiceFields.FindStringIndex(voice); at != nil && at[0] > 0 {
		voice = voice[:at[0]]
	}
	return strings.Trim(strings.Join(strings.Fields(quotation.ReplaceAllString(voice, ". ")), " "), " .")
}

// spokenLine is a line as it is to be said: without quotation marks, the book's "he said", or the name of who says it, and
// ended where the book's comma stood.
func spokenLine(line string) string {
	line = strings.TrimSpace(strings.ReplaceAll(line, "[*]", ""))
	for printedEmphasis.MatchString(line) {
		line = printedEmphasis.ReplaceAllString(line, "$1$2$3")
	}
	if noLine.MatchString(line) {
		return ""
	}
	line = attribution.ReplaceAllString(line, "$1 ")
	line = speakerName.ReplaceAllString(strings.Trim(line, "\"“” "), "")
	line = strings.Join(strings.Fields(strings.NewReplacer(`"`, " ", "“", " ", "”", " ").Replace(line)), " ")
	torn := strings.TrimRight(line, ",;: ")
	if last, _ := utf8.DecodeLastRuneInString(torn); unicode.IsLetter(last) || unicode.IsDigit(last) {
		return torn + "."
	}
	return line
}

// onlyWords are the words of a text with one space between them.
func onlyWords(s string) string {
	return strings.TrimSpace(notLetter.ReplaceAllString(apostrophe.ReplaceAllString(s, ""), " "))
}

// plainWords are the words of a text in lower case with one space between them, for comparing lines.
func plainWords(s string) string { return onlyWords(strings.ToLower(s)) }

// slug is a name as an ID.
func slug(name string) string {
	return strings.ReplaceAll(plainWords(name), " ", "-")
}

// garment is the word that names a piece of clothing in a phrase that describes it, empty when the phrase says that
// something is bare.
func garment(described string) string {
	low := strings.ToLower(strings.TrimSpace(described))
	if strings.HasPrefix(low, "bare") || strings.HasPrefix(low, "shirtless") {
		return ""
	}
	for _, more := range []string{" with ", " over ", " under ", " worn ", " in ", ",", "("} {
		low, _, _ = strings.Cut(low, more)
	}
	words := strings.Fields(low)
	if len(words) == 0 {
		return ""
	}
	return strings.Trim(words[len(words)-1], ".;:!'\"")
}

// wears reports whether a text puts a garment on someone: "wearing his heavy yellow raincoat".
func wears(text, noun string) bool {
	return noun != "" && regexp.MustCompile(`(?i)\b(wearing|dressed in|in|with)\s+((an?|the|his|her|their|pair of|and)\s+)*([\w-]+\s+){0,3}`+regexp.QuoteMeta(noun)+`\b`).MatchString(text)
}
