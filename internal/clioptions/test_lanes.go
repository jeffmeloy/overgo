package clioptions

// WebUILaneEnvironment switches the page's browser acceptance tests on: the webui lane sets it, and a run by hand names
// it (OVERGO_WEBUI_LANE=1 go test ./internal/server -run '^TestWebUIBrowserX$'); without it they skip, since outside it
// no browser is promised.
const WebUILaneEnvironment = "OVERGO_WEBUI_LANE"

// BrowserTestPrefix names the browser acceptance tests: the webui lane runs them by this prefix, and a plan verify
// naming one without WebUILaneEnvironment is refused.
const BrowserTestPrefix = "TestWebUIBrowser"

// ModelJourneyPrefix names the browser journeys that build, serve or hash a model: the model-journey cycle lane runs
// them one by one, so the page acceptances run against retained receipts alone.
const ModelJourneyPrefix = "TestModelJourney"

// ModelJourneyEnvironment is set by the model-journey lane; a journey skips without it, since outside the lane it
// proves nothing.
const ModelJourneyEnvironment = "OVERGO_MODEL_JOURNEY"
