package bookstudio

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"image/png"
	"net"
	"net/http"
	"net/url"
	"strings"

	"overgo/internal/artifact"
)

// DrawPeer is an operator's binding of a film model to one remote recipe.
// The credential is separate from both the film and the approval.
type DrawPeer struct {
	Name   string      `json:"name"`
	Server string      `json:"server"`
	Recipe artifact.ID `json:"recipe"`
	Key    string      `json:"-"`
}

type PeerDraw struct {
	Peer     DrawPeer       `json:"peer"`
	Film     string         `json:"film"`
	Revision int            `json:"revision"`
	Picture  Picture        `json:"picture"`
	Input    pictureRequest `json:"input"`
	Approval string         `json:"approve"`
	File     artifact.ID    `json:"file,omitzero"`
}

// DrawOnPeer previews one draw offline. Supplying the matching approval sends
// just the shown input and its references. The same approval resumes the job.
func (st *Studio) DrawOnPeer(ctx context.Context, peer DrawPeer, name, film string, pic Picture, approval string) (PeerDraw, error) {
	u, err := url.Parse(peer.Server)
	if err != nil {
		return PeerDraw{}, err
	}
	if name == "" || name != peer.Name || u.String() != peer.Server || strings.Contains(peer.Server, "#") || u.Hostname() == "" || u.User != nil || u.Path != "" || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" ||
		(u.Scheme != "https" && !(u.Scheme == "http" && net.ParseIP(u.Hostname()).IsLoopback())) {
		return PeerDraw{}, errors.New("declare a named HTTPS or loopback drawing peer")
	}
	f, head, err := st.read(ctx, film)
	if err != nil {
		return PeerDraw{}, err
	}
	if err := f.allowTransfer(); err != nil {
		return PeerDraw{}, err
	}
	c := f.Script.character(pic.Of)
	if (c == nil || len(c.Outfits) == 0) != (pic.Outfit == "") {
		return PeerDraw{}, errors.New("select an outfit only for a character with outfits")
	}
	input, err := f.pictureRequest(pic)
	if err != nil {
		return PeerDraw{}, err
	}
	if !peer.Recipe.Valid() || peer.Recipe.Kind() != artifact.KindRecipe || input.Model != peer.Recipe.String() {
		return PeerDraw{}, errors.New("the film must select the declared peer recipe")
	}
	asked, err := digest(input)
	if err != nil {
		return PeerDraw{}, err
	}
	if old := f.Made[pic.key()]; old.given() || old.Asked == asked {
		return PeerDraw{}, errors.New("the film already has this picture")
	}
	plan := PeerDraw{Peer: peer, Film: film, Revision: f.Revision, Picture: pic, Input: input}
	plan.Peer.Key = ""
	plan.Approval, err = digest(head, plan)
	if err != nil || approval == "" {
		return plan, err
	}
	if approval != plan.Approval {
		return PeerDraw{}, ErrChanged
	}
	client := http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	if st.Client != nil {
		client.Transport = st.Client.Transport
		client.Timeout = st.Client.Timeout
	}
	remote := Studio{Server: peer.Server, Key: peer.Key, Client: &client}
	for _, ref := range input.From {
		if err := st.sendReference(ctx, &remote, ref); err != nil {
			return PeerDraw{}, err
		}
	}
	data, err := remote.peerPicture(ctx, input, approval)
	if err != nil {
		return PeerDraw{}, err
	}

	// A competing edit must leave neither a new take nor a loose attachment.
	st.changing.Lock()
	defer st.changing.Unlock()
	now, at, err := st.read(ctx, film)
	if err != nil {
		return PeerDraw{}, err
	}
	if err := now.allowTransfer(); err != nil {
		return PeerDraw{}, err
	}
	if at != head {
		return PeerDraw{}, ErrChanged
	}
	content, err := st.attachment(ctx, data, "image/png")
	if err != nil {
		return PeerDraw{}, err
	}
	plan.File = content.Descriptor.ID
	now.Made[pic.key()] = Made{File: plan.File, Asked: asked}
	now.follows(at)
	if err := st.write(ctx, now, at, content); err != nil {
		return PeerDraw{}, err
	}
	return plan, nil
}

func (st *Studio) sendReference(ctx context.Context, remote *Studio, ref reference) error {
	id, err := artifact.ParseID("file:sha256:" + ref.SHA256)
	if err != nil {
		return err
	}
	data, kind, err := st.file(ctx, id)
	if err != nil {
		return err
	}
	// file uses artifact.ReadContent, which verifies the payload digest.
	if !strings.HasPrefix(kind, "image/") {
		return errors.New("invalid drawing reference")
	}
	raw, _, err := remote.send(ctx, "/artifacts/intake", kind, bytes.NewReader(data))
	if err != nil {
		return err
	}
	var reply struct {
		ID artifact.ID `json:"id"`
	}
	if err := json.Unmarshal(raw, &reply); err != nil {
		return err
	}
	if reply.ID != id {
		return errors.New("peer did not store the approved reference")
	}
	return nil
}

func (remote *Studio) peerPicture(ctx context.Context, input pictureRequest, number string) ([]byte, error) {
	job := struct {
		pictureRequest
		Request string `json:"request"`
	}{input, number}
	result, err := remote.generate(ctx, "/v1/images/generations", job)
	if err != nil {
		return nil, err
	}
	if result.recipe != input.Model || result.id.Kind() != artifact.KindOutput {
		return nil, errors.New("unexpected peer recipe or output")
	}
	// Never send a credential to a URL supplied by the response.
	data, _, err := remote.send(ctx, "/artifacts/content?id="+url.QueryEscape(result.id.String()), "", nil)
	if err != nil {
		return nil, err
	}
	id, err := artifact.IdentifyBytes(artifact.KindOutput, data)
	if err != nil {
		return nil, err
	}
	if id != result.id {
		return nil, errors.New("peer output digest mismatch")
	}
	cfg, err := png.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	if cfg.Width != input.Width || cfg.Height != input.Height {
		return nil, errors.New("peer output must be a PNG of the requested size")
	}
	if _, err := png.Decode(bytes.NewReader(data)); err != nil {
		return nil, err
	}
	return data, nil
}
