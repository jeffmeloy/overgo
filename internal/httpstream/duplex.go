// Package httpstream owns bidirectional HTTP request lifetime.
package httpstream

import (
	"context"
	"io"
	"net/http"
	"sync"
	"time"
)

type duplexBody struct {
	io.ReadCloser
	controller *http.ResponseController
	mu         sync.Mutex
	idle       time.Duration
}

func (body *duplexBody) Read(p []byte) (int, error) {
	n, err := body.ReadCloser.Read(p)
	if n > 0 && err == nil {
		err = body.renew()
	}
	return n, err
}

func (body *duplexBody) renew() error {
	body.mu.Lock()
	defer body.mu.Unlock()
	if body.idle <= 0 {
		return nil
	}
	return body.controller.SetReadDeadline(time.Now().Add(body.idle))
}

// Never let a read finishing concurrently with cancellation or release
// extend the deadline again. The blocking read itself must stay outside mu.
func (body *duplexBody) interrupt() {
	body.mu.Lock()
	defer body.mu.Unlock()
	body.idle = 0
	_ = body.controller.SetReadDeadline(time.Now())
}

// OpenDuplex permits responses before request EOF. Its release must run before
// the handler returns: it joins cancellation and closes the body while the
// handler still owns the connection, preventing a concurrent net/http drain.
func OpenDuplex(response http.ResponseWriter, request *http.Request) (func(), error) {
	controller := http.NewResponseController(response)
	if request.ProtoMajor == 1 {
		if err := controller.EnableFullDuplex(); err != nil {
			return nil, err
		}
		// Application finalization can precede request-body EOF. HTTP/1 must
		// advertise that this connection cannot carry a subsequent request;
		// otherwise a late chunk terminator can become a spurious next request.
		response.Header().Set("Connection", "close")
	}
	// Only duplex uploads use the serving server's request limit as an
	// idle limit. ResponseController targets the HTTP/2 stream or HTTP/1 connection.
	body := &duplexBody{ReadCloser: request.Body, controller: controller}
	if server, _ := request.Context().Value(http.ServerContextKey).(*http.Server); server != nil && server.ReadTimeout > 0 {
		body.idle = server.ReadTimeout
		if err := body.renew(); err != nil {
			return nil, err
		}
		request.Body = body
	}
	interrupted := make(chan struct{})
	stop := context.AfterFunc(request.Context(), func() {
		body.interrupt()
		_ = controller.SetWriteDeadline(time.Now())
		close(interrupted)
	})
	return func() {
		if stop() {
			body.interrupt()
		} else {
			<-interrupted
		}
		_ = request.Body.Close()
	}, nil
}
