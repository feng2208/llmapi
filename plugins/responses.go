package plugins

import (
	"net/http"
)

// ResponsesPlugin handles upstreams with api_type: responses (OpenAI Responses API).
// It supports request body and header modifications while passing upstream responses through untouched.
type ResponsesPlugin struct {
	BasePlugin
}

func (p *ResponsesPlugin) Name() string {
	return "responses"
}

func (p *ResponsesPlugin) TransformRequest(endpoint EndpointType, rawBody []byte, req *http.Request, ctx *Context) ([]byte, string, error) {
	return TransformOpenAIJSONBody(rawBody, ctx)
}

func init() {
	Register(&ResponsesPlugin{})
}
