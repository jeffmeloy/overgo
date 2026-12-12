package apimanifest

// HeldOpenHeader is set by a server on a response that is a subscription a page holds open for as long as it
// listens (the workbench's activity stream). A swap proxy in front of the server does not wait for such a
// response to end when it changes the model, though it keeps the child resident while it lasts.
const HeldOpenHeader = "X-Overgo-Held-Open"

// HeldAccountHeader is set by a server beside HeldOpenHeader where it keeps an account of what the subscription still
// owes its reader. Its value is an address, relative to the subscription's, whose GET answers {"written": N} once the
// server has handled every event it held for the subscription when asked: N is the bytes it has written to it. A reader
// that has received fewer has something still on its way, which nothing it does itself can tell it: a browser test
// waits for that before it calls the page idle (webuilane).
const HeldAccountHeader = "X-Overgo-Held-Account"
