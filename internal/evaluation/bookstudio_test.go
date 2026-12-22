package evaluation

import (
	"slices"
	"testing"
)

func TestBookStudioScreenplay(t *testing.T) {
	t.Parallel()
	const raw = `{
      "style_bible":{"detail_motifs":"Falling snow"},
      "characters":[{"id":"a","handle":"@a","state_variants":{
        "plain":{"visual_prompt":"bare chest"},
        "coat":{"visual_prompt":"hoodie and leather gloves, no cars"}}}],
      "locations":[
        {"id":"street","constraints":{"setting_kind":"exterior"}},
        {"id":"gloves","kind":"prop","name":"Black Gloves","default_prop_state":{"placement":"worn_by","holder_id":"a"}},
        {"id":"g","kind":"prop","name":"Red Gloves","visual_prompt":"sky and horizon",
         "default_prop_state":{"placement":"worn_by","holder_id":"a"}}],
      "chapters":[{"scenes":[{"id":"sc","location_id":"street",
        "scene_state":{"character_variants":{"a":"plain"}},
        "world":{"lighting_physics":"gold beam"},
        "shots":[
          {"id":"x","prop_ids":["g"],"asset_refs":["@a:COAT"],
           "lighting_state":"blue","visual_prompt":"blue and gold beam",
           "soundscape":"AI voice","exit_state":"Doors about to open"},
          {"id":"plain","prop_ids":["gloves"]},
          {"id":"held","prop_ids":["gloves"],"prop_states":{"gloves":{"placement":"held_by","holder_id":"a"}},"asset_refs":["@a:coat"]},
          {"id":"y","dialog_text":"Hey","target_seconds":12.5,
           "performance_beats":[{"actor_id":"a","dialog":"Hey","vocal_tone":"Narrator"}]}
        ]}]}]}`
	issues, err := CheckBookStudioScreenplay([]byte(raw))
	want := map[string]string{
		"per_shot_lighting_isolation": "error x", "silent_shot_voice_leak": "error x",
		"offscreen_voice_bound_to_onscreen_subject": "error y", "dual_exterior_plate_collision": "error x",
		"worn_prop_card_redundancy": "warn x", "action_duration_padding_bloat": "warn y",
		"exit_state_future_spoiler": "warn x", "wardrobe_variant_garment_delta": "warn ",
		"cfg1_negative_asset_terms": "warn ", "style_bible_scene_specific_weather": "error ",
	}
	again, _ := CheckBookStudioScreenplay([]byte(raw))
	if err == nil || !slices.Equal(issues, again) {
		t.Fatalf("unstable issues or missing failure: %v, %v", issues, err)
	}
	for _, i := range issues {
		if want[i.Code] != i.Severity+" "+i.ShotID || i.Detail == "" || (i.ShotID != "" && i.SceneID != "sc") {
			t.Fatalf("unexpected issue %+v", i)
		}
		delete(want, i.Code)
	}
	if len(want) > 0 {
		t.Fatalf("missing checks %v", want)
	}
}

func TestBookStudioScreenplayEdges(t *testing.T) {
	t.Parallel()
	for _, raw := range []string{`{}`, `null`, `{`, `{"chapters":[{"scenes":[{"beats":[{}]}]}]}`} {
		if _, err := CheckBookStudioScreenplay([]byte(raw)); err == nil {
			t.Errorf("accepted %s", raw)
		}
	}
	for _, tc := range []struct{ shot, code string }{
		{`"lighting_state":"blue","visual_prompt":"blue room"`, ""},
		{`"lighting_state":"blue","visual_prompt":"gold room"`, "per_shot_lighting_isolation"},
		{`"lighting_state":"blue","visual_prompt":"blue room","director_prompt":"GOLD glow"`, "per_shot_lighting_isolation"},
		{`"dialogue_turns":[{}],"soundscape":"speaking"`, ""},
		{`"performance_beats":[{"dialog":"Hi","actor_id":"a","voice_id":" @V ","offscreen":true,"vocal_tone":"intercom"}]`, ""},
		{`"performance_beats":[{"dialog":"Hi","actor_id":"offscreen:pa","voice_id":"v","vocal_tone":"intercom"}]`, ""},
		{`"performance_beats":[{"dialog":"Hi","actor_id":"a","voice_id":"offscreen:pa"}]`, "offscreen_voice_bound_to_onscreen_subject"},
		{`"performance_beats":[{"dialog":"Hi","actor_id":"a","voice_id":"missing"}]`, "unresolved_voice_id"},
		{`"performance_beats":[{"dialog":"Hi","actor_id":"a"}]`, ""},
		{`"dialog_text":"one two three four five six seven","target_seconds":13.2`, ""},
		{`"dialog_text":"one two three four five six seven","target_seconds":13.21`, "action_duration_padding_bloat"},
		{`"dialog_text":"hey","target_seconds":14,"measured_audio_sec":5`, ""},
		{`"dialog_text":"hey","target_seconds":3,"measured_audio_sec":12.5`, "action_duration_padding_bloat"},
		{`"dialog_text":"one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen","target_seconds":14`, ""},
		{`"dialog_text":"hey","target_seconds":14,"performance_beats":[{},{}]`, ""},
		{`"exit_state":"Moments before"`, "exit_state_future_spoiler"},
	} {
		raw := `{"config":{"style_bible":{"color_script":"falling snow"}},"voices":[{"id":"v","handle":"@v","character_id":"offscreen:pa","reference_audio_path":"pa.wav"}],
            "chapters":[{"scenes":[{"id":"sc","world":{"lighting_physics":"gold","shared_motifs":"falling snow"},"shots":[{"id":"s",` + tc.shot + `}]}]}]}`
		got, err := CheckBookStudioScreenplay([]byte(raw))
		if tc.code == "" && len(got) == 0 && err == nil {
			continue
		}
		if len(got) != 1 || got[0].Code != tc.code || (err != nil) != (got[0].Severity == "error") {
			t.Errorf("%s: got %+v, %v, want %q", tc.shot, got, err, tc.code)
		}
	}
}
