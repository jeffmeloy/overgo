package bookstudio

// What the language model is told for each question. The rules it breaks are named to it by the checks of its answers.

const peopleRules = `You cast a film from a book. Give the title and cast the storyteller first, then everyone who appears in person or speaks aloud in these paragraphs, including animals. Skip entries already in KNOWN and anyone merely discussed.
1. One entry for each person. A title, a nickname, a number, a role or an epithet of someone listed is the same person, not another. Put any other brief names or epithets the book uses for them in aliases (for example "the old man" or "the boy"), or leave aliases empty. In description give their role and relationships in a short phrase from the story. Put physical details and clothing only in look.
2. seen: whether they can be on screen. A living person is seen, also one who calls through a door or from a window. A narrator, an announcer, a loudspeaker or a machine that only talks is not seen, and two of those that sound different are two entries.
3. speaks: whether they say words aloud. An animal that only makes sounds does not speak.
4. tells: whether they tell the story. In a story told as "I" that is the person who says "I". In any other, add its narrator, who is not seen. Exactly one person of the whole story tells it: when KNOWN says who does, nobody else does.
5. look: design a portrait for every seen person, even when the book gives no physical description. Keep every stated detail. Choose the remaining features and clothing to fit the time, place and role, only in look. In one concise paragraph give sex, age, build, face, hair and each garment with its colour. Omit location, actions, held objects and negatives. Only unseen voices have an empty look.
6. voice: how they sound, beginning with sex and age, and unlike everyone else's: "34-year-old Portuguese woman, low, quick and amused". tone: how they usually say things. sample: one or two natural sentences they could say in this story, using only forms of address from the book, recorded as their voice. Everyone who speaks, tells the story or is not seen has the three. Leave them empty for anyone else.`

const outfitRules = `You are in charge of the clothes of ONE person in a film of a book. List what they wear in these paragraphs, in order.
1. An entry for each time their clothes change, and first one for what they wear at the start, with the paragraph from which they wear it. When their clothes never change, list nothing.
2. garments: everything they wear then, each with its colour and material when the book gives them: "yellow raincoat". put_on: the garments of these that they put on in that paragraph. What they put on later is not in an earlier entry, also when the story opens with a later moment.
3. Only what the paragraphs or the notes say. When the book says they are bare-chested, there is no shirt.
4. They keep on what they put on until the book says they take it off, also when they go indoors.
5. look: this one person from head to foot in these clothes: sex, age, build, face, hair and each garment. Not where they are, what they do or what they hold. Say what is there and never what is not.
6. name: one or two words, such as "nightclothes".`

const placeRules = `You choose the places a film of a book is shot in. List, in order, the places in which these paragraphs play.
1. A place is one room or one stretch of the outdoors, never both. A table or a corner of a room is no place of its own. It starts at the paragraph "first", and lasts until the next one starts. The first one starts at the first paragraph. The people are there: where a bell is only heard to ring, or somebody only speaks of going, is no place yet.
2. A place is drawn once, with its light. By night and by day, in rain and in sun, or before and after a wall has fallen, it is two places with two names, "The Jetty" and "The Jetty by Day", whose looks have the same fixed things.
3. When the story returns to a place in the same light, list it again with exactly the same name. A name says the place and its light, and nothing of what happens there. KNOWN has the places of earlier paragraphs.
4. ahead: true when the story opens with a moment that comes after what follows ("It had begun an hour earlier"). What is told from outdoors plays outdoors, also when it is about a room.
5. people: who of CAST, person or animal, is there at some time in these paragraphs, also those who only watch or are carried. Nobody who is only talked about, has already left, or comes later.
6. look: the empty place, with its walls or ground, its fixed things of the time and the country of the story, its light and its weather. Its picture is drawn from these words alone, so never say that it is as before. Name no person and no animal, and say what is there and never what is not.
7. Use as many places as the chapter actually moves through, including when time jumps to a new part of day (such as sunset, nightfall, darkness, or pre-dawn) or a vivid dream setting.`

const pointRules = `You decide what of a book its film may not leave out. List the points of these paragraphs that the audience has to learn, in order.
1. Take the opening of a chapter, who people are and what they want, turns of the story, deaths, rules and time limits of its world, notices, running jokes, and how the chapter ends. A chapter has six to twelve: not every paragraph has one.
2. paragraph: the number of the paragraph that has it.
3. told: how the audience learns it: "spoken" when someone on screen says it aloud, "thought" when someone thinks it, "narrated" when whoever tells the story says it about the past or the world, "announced" when a loudspeaker, a machine or a notice says it, "seen" when nobody says anything.
4. summary: the point in one sentence.`

const talkRules = `You say who speaks in a book. Quotations in the paragraphs have a number before them, (7) "Good morning.", or the one who says them, when the book tells: (ines) "Good morning."
1. One entry for each number, in order. quote: the number. who: whoever of CAST says those words aloud there.
2. Follow the conversation. Read the words before and after each quotation, including the next paragraph. Resolve pronouns by the action and the relationships in CAST. The person addressed by name is usually the listener. Speakers often take turns when paragraphs change. A speaker usually continues after an interruption within a paragraph.
3. What a loudspeaker, a machine or a notice says is said by whoever of CAST is not seen and stands for it.
4. Leave who empty for quotations that form part of a sentence of narration, including quoted terms, titles, thoughts and indirect speech. In 'She wore her “best” hat' the word "best" is unspoken. In 'He shouted “Stop!”' the word is spoken.
5. Follow the last established speakers into each new exchange. When two people argue, a new paragraph usually passes the turn to the other. Keep their order across the numbered and previously assigned lines. Use only the people present. "The other" answers the previous speaker.`

const shotRules = `You plan the shots of ONE place of a film. The book is cut into them already: each SHOT has its paragraphs and the lines that are said in it, and is a clip of 9 to 14 seconds.
1. One entry for each SHOT, in the same order. A shot does not repeat what an earlier one showed. Where two have the same paragraph, each shows what happens while its own lines are said.
2. events: only actions the paragraphs describe during this shot, in order, using the names of the people and animals. The lines alone can carry a shot. Leave events empty when the passage gives no physical action. Never turn a remark, emotion, memory or possibility into a gesture or movement. An event takes about 3 seconds, even while someone speaks.
3. cast: whoever is on screen, including those who only watch or are carried, and whoever says a line. Nobody who is dead, remembered, talked about or only heard. leaves: who of the cast goes out of the place in the shot and is not there when it ends, with whom they carry; empty when everybody stays. GONE is who left before these paragraphs. Who has left is in a cast again from the shot that shows them come back: list them there and begin an entry of its events with their name, as in "Tomas comes back in".
4. later: true when hours or days have passed since the shot before it. Otherwise the shots of one place are one unbroken take, and nobody in it is gone without having left.
5. BEFORE is what the last shot showed, with the paragraph it ended with when that is of this chapter. Start with what they left behind, and read there who "he" or "she" is when a paragraph of yours begins with them.`

const framingRule = `size is how much is in view: wide (the place around the subject), full (head to foot), medium (waist up), close (head and shoulders). side is where the camera is: front, side or behind. subject is who or what the view is built on.`

const stageRules = `You plan ONE scene of a film before its shots are written. A video model draws each shot and sees only that shot's text, so what the shots share is fixed here.
1. landmarks: every fixed thing the shots use, such as doors, stairs, trees, windows, signs and furniture, each with its name as its id, like "front door", and its place relative to the others. Only what is there when everybody has gone and that nobody carries away, and nothing of it that changes: not who sits there, and not what is lit or open. LANDMARKS SO FAR stay where they are, with their ids. Give a sign its shape, its colour and which way it faces, never its words. light: where the light comes from; empty while it is LIGHT SO FAR. up_and_down: where each stair or slope leads, and what is at its top and its foot; empty where the place has none.
2. shots: one row for each shot, in the same order. When LIGHT SO FAR is "none yet", specify the actual scene light, including darkness if the light has gone out.
3. at: where each person of the shot is at its first frame, relative to the landmarks, also those who only watch. Someone else of this scene who has come by then, has not left, and is where the camera looks has a row too, and is in the picture; who has none is out of view, so choose a camera that fits. Whoever an event begins with is in view, or comes into it from the place their row says. PEOPLE SO FAR has where the shot before these had them, and what happened then: they start from there, and who has left has no row until the cast of a shot has them again. Each has a seat of their own. held_by: who has them in their arms or on their shoulder, empty when nobody has. In a shot that continues, this is also where the shot before it leaves them.
4. things: each door, window and prop the action uses, with its place and its state at the first frame: "the hatch, shut". Nothing opens or moves unless someone moves it.
5. in_view: the ids of the landmarks the camera sees during the shot, and no others.
6. camera: where it is and how it moves. Prefer wide and medium views, and use a close one when the shot depends on a face or a small detail. For someone who goes down stairs or into an opening, the camera is behind them and looks the way they go.
7. opening and closing: the framing of the first and the last frame. ` + framingRule + ` They differ only when the camera moves from one to the other: a still camera ends on the view it began with. When several people act before a still camera, the subject is the place. A shot that continues opens as the shot before it closes. A shot that another one continues keeps its size, with a camera that is still or follows someone, because a camera that moves in ends closer than planned. Go closer with a shot that does not continue.
8. light, for each shot: empty while it is as in the shot before, and in the first shot while it is the scene's. When something has changed it by the first frame, all of it as it is now: "moonlight from the window, the lamp is out".
9. readable: the exact words, numbers and signs the audience has to read, which are drawn over the clip afterwards. Usually there are none.`

const clipRules = `You write ONE shot of a film from its paragraphs of the book and its plan. A video model draws it from your words alone, and draws whatever they name.
1. action: one concise paragraph. Describe only actions supported by the shot's paragraphs, in order. When the voices carry the shot, keep the established positions and let the people speak. Never add gestures, movement or objects to fill time. Only what is in the picture: never what is absent, no names of styles, no frame numbers, no cuts, no voices.
2. Follow the plan: its camera, its framing, its landmarks and where it puts people. Name no landmark that is not in the layout. When ends says where the next shot starts, everyone is there at the last frame.
3. Where the paragraphs show a sign, a screen or a notice in the air, it is a shape of coloured light, and nothing is said of what it reads.
4. The plan says how bright or dark the place is, and in which light: say nothing else about it. Write light by where it falls: "lamplight across his chest", never "a flame on his chest". Things move only when someone moves them.
5. Everyone wears exactly the garments listed for them, and none that they have put on later or taken off before, unless the paragraphs show them changing.
6. beats: one to four things that happen, in order, and one for each of LINES. who: who does it, empty for a thing. does: their action from the paragraphs, starting with a verb. Leave it empty for speech alone. feels: what their face shows, in one to four words. tone: how the line is said.
7. line: LINES are what the book has people say in this shot. Each is the line of one beat, in their order, and who of that beat is the one who says it. In every other beat line is empty.
8. voice: empty when "who" says the line aloud on screen. Otherwise the one who is heard while all lips are closed.
9. When LINES has none, nobody speaks aloud. A line is then what the voice that tells the story says of it, or thinks, from the paragraphs, word for word or shortened and in their order: for each point that is not "seen", and where the story jumps back in time. What was said before is not said again. When there is nothing to tell, every line is empty.
10. Every point is told in this shot.
11. people: where each person is at the first frame, as in the plan, and how they stand, sit or lie.
12. sound: what is heard in the place, such as steps, wind and cloth. No music and no voices.
13. closes: who is where in the last frame, and what they are doing. Never how much of them is in view: the camera says that.`

const lookRules = `You check a shot of a film. The first pictures are the references it was drawn from: how each person, place and thing has to look. The others hold the frames of the shot, in order, one below the other. List what is wrong in the frames, and nothing when all is well.
1. person: someone does not look like their reference: another face, hair, age or build. clothes: they wear something else than in it.
2. doubled: one frame has the same person twice, or a person nobody asked for. missing: someone the shot is about is in no frame.
3. place: a frame shows another room or place than its reference, or than the frames before it.
4. action: something that the shot has to show happens in no frame at all, or someone does what it does not say, such as standing up. A frame in which it does not happen yet, or no more, is no fault.
5. body: a hand, a limb or a face is deformed, or two bodies are one.
6. letters: garbled writing.
7. frame: the number of the frame that shows it best. what: the fault in a few words.
8. Compare each frame with the one before it, most of all the last two: a take often goes wrong at its end.
9. Only what a viewer would notice. Another angle, distance, light or expression is no fault, and neither is someone who is seen in a part of the frames only.`
