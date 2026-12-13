package evaluation

import (
	"fmt"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// TestAProtocolInputSendsOnlyMediaHeldToTheirIdentities holds a protocol input's media to the identities it records:
// a file its cases send is sent as the base64 of its bytes only when they are the identity the input holds it to, an
// input sending a file it holds to none or holding one its cases do not send is refused, and what a run reads beside
// it is the files it holds (store-pins/producers: E4B's waveform is the one the native oracle read).
func TestAProtocolInputSendsOnlyMediaHeldToTheirIdentities(t *testing.T) {
	t.Parallel()
	held := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("wave")))(t)
	input := func(media string) string {
		return `{"media":{` + media + `},"cases":[{"name":"audio","route":"/v1/chat/completions","expected":"a",` +
			`"body":{"messages":[{"content":[{"input_audio":{"data":"@base64:fixtures/a.wav"}}]}]}}]}`
	}
	parsed := testcheck.Must(ParseProtocolInput([]byte(input(fmt.Sprintf(`"fixtures/a.wav":%q`, held)))))(t)
	if files := parsed.MediaFiles(); len(files) != 1 || files[0] != "fixtures/a.wav" {
		t.Errorf("the input's run reads %q beside it; want fixtures/a.wav", files)
	}
	read := func(data string) func(string) ([]byte, error) {
		return func(string) ([]byte, error) { return []byte(data), nil }
	}
	resolved := testcheck.Must(parsed.Resolve(read("wave")))(t)
	if body := string(resolved.Cases[0].Body); !strings.Contains(body, `"data":"d2F2ZQ=="`) {
		t.Errorf("the case sends %s; want the file's bytes in base64 where it names the file", body)
	}
	if _, err := parsed.Resolve(read("waves")); err == nil {
		t.Error("a file whose bytes differ from the identity the input holds it to was sent")
	}
	for name, media := range map[string]string{
		"unheld": `"fixtures/b.wav":` + fmt.Sprintf("%q", held),
		"unsent": fmt.Sprintf(`"fixtures/a.wav":%q,"fixtures/b.wav":%q`, held, held),
	} {
		if _, err := ParseProtocolInput([]byte(input(media))); err == nil {
			t.Errorf("an input with %s media was read", name)
		}
	}
}
