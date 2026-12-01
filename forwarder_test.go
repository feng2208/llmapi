package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"llmapi/plugins"
)

// 1. Test Config Loading
func TestLoadConfig(t *testing.T) {
	// Use the config-template.yaml in workspace to test
	cfg, err := LoadConfig("config-template.yaml")
	if err != nil {
		t.Fatalf("Failed to load config template: %v", err)
	}

	if cfg.Listen != "0.0.0.0:3000" {
		t.Errorf("Expected listen '0.0.0.0:3000', got %q", cfg.Listen)
	}

	if cfg.MaxBodySize != 10485760 {
		t.Errorf("Expected MaxBodySize 10485760, got %d", cfg.MaxBodySize)
	}

	if len(cfg.Models) == 0 {
		t.Fatal("Expected at least one model, got 0")
	}

	if cfg.Models[0].Name != "gemini-flash-lite" {
		t.Errorf("Expected first model to be gemini-flash-lite, got %q", cfg.Models[0].Name)
	}

	// Verify request_body configurations
	modelProv := cfg.Models[0].Providers[0]
	if len(modelProv.RequestHeaders.Delete) != 1 || modelProv.RequestHeaders.Delete[0] != "bad_header" {
		t.Errorf("Expected request_headers.delete to contain ['bad_header'], got %v", modelProv.RequestHeaders.Delete)
	}
	if len(modelProv.RequestHeaders.Extra) != 1 || modelProv.RequestHeaders.Extra[0]["Cookie"] != "mycookie=hello" {
		t.Errorf("Expected request_headers.extra to contain Cookie, got %v", modelProv.RequestHeaders.Extra)
	}

	if len(modelProv.RequestBody.Delete) == 0 {
		t.Error("Expected delete config to have items")
	}
	if len(modelProv.RequestBody.Extra) == 0 {
		t.Error("Expected extra config to have items")
	}

	if modelProv.ReasoningStart != "<thought>" || modelProv.ReasoningEnd != "</thought>" {
		t.Errorf("Expected reasoning tags '<thought>' and '</thought>', got '%s' and '%s'", modelProv.ReasoningStart, modelProv.ReasoningEnd)
	}
	if modelProv.ReasoningField != "thinking" {
		t.Errorf("Expected reasoning_field 'thinking', got %q", modelProv.ReasoningField)
	}
}

// 2. Test StateManager (Rate Limiting and 429 Lock)
func TestStateManager(t *testing.T) {
	sm := NewStateManager()

	// Test Client Rate Limiting
	// Limiter with rate of 60 per minute = 1 per second
	// Burst is 60.
	if !sm.AllowClient("client1", 60.0) {
		t.Error("Client first request should be allowed")
	}

	// Test Upstream 429 locking
	key := "test-key-1"
	if sm.IsUpstreamLocked(key) {
		t.Error("Key should not be locked initially")
	}

	// First 429: lock for 1 minute
	sm.RecordUpstreamResult(key, 429)
	if !sm.IsUpstreamLocked(key) {
		t.Error("Key should be locked after first 429")
	}

	// Simulate lock expiration
	sm.mu.Lock()
	sm.backoffStates[key].lockedUntil = time.Now().Add(-1 * time.Second) // Force expired lock
	sm.mu.Unlock()

	if sm.IsUpstreamLocked(key) {
		t.Error("Key should be unlocked after lock expiration")
	}

	sm.RecordUpstreamResult(key, 200)

	// Multiple consecutive 429s -> still lock for 1 minute, NOT next UTC 00:00
	sm.RecordUpstreamResult(key, 429)
	sm.RecordUpstreamResult(key, 429)
	sm.RecordUpstreamResult(key, 429)

	if !sm.IsUpstreamLocked(key) {
		t.Error("Key should be locked after consecutive 429s")
	}

	sm.mu.RLock()
	lockedUntil := sm.backoffStates[key].lockedUntil
	sm.mu.RUnlock()

	expectedLock := time.Now().Add(1 * time.Minute)
	if lockedUntil.Sub(expectedLock).Abs() > 2*time.Second {
		t.Errorf("Expected lockedUntil to be around %v (1 min), got %v", expectedLock, lockedUntil)
	}
}

// 3. Test Routing and Load Balancing (Sequential providers, Round Robin keys)
func TestRouter(t *testing.T) {
	// Create a custom config for testing
	cfg := &Config{
		Models: []ModelConfig{
			{
				Name: "test-model",
				Providers: []ModelProviderConfig{
					{
						Name:  "prov-1",
						Model: "upstream-model-1",
					},
					{
						Name:  "prov-2",
						Model: "upstream-model-2",
					},
				},
			},
		},
		Providers: []ProviderConf{
			{
				Name:     "prov-1",
				AuthKeys: []string{"key-1-a", "key-1-b"},
			},
			{
				Name:     "prov-2",
				AuthKeys: []string{"key-2-a"},
			},
		},
	}

	sm := NewStateManager()
	router := NewRouter(cfg, sm)

	// Step 3a: Select route first time. It should pick first key of prov-1: key-1-a.
	route, err := router.SelectRoute("test-model")
	if err != nil {
		t.Fatalf("Failed to select route: %v", err)
	}
	if route.ModelProvider.Name != "prov-1" {
		t.Errorf("Expected prov-1, got %s", route.ModelProvider.Name)
	}
	if route.AuthKey != "key-1-a" {
		t.Errorf("Expected route.AuthKey to be key-1-a, got %s", route.AuthKey)
	}

	// Step 3b: Select route second time. Under sticky mode, it should CONTINUE using key-1-a.
	route2, err := router.SelectRoute("test-model")
	if err != nil {
		t.Fatalf("Failed to select route second time: %v", err)
	}
	if route2.AuthKey != "key-1-a" {
		t.Errorf("Expected route2.AuthKey to remain sticky on key-1-a, got %s", route2.AuthKey)
	}

	// Step 3c: Select route third time. Still sticky on key-1-a.
	route3, err := router.SelectRoute("test-model")
	if err != nil {
		t.Fatalf("Failed to select route third time: %v", err)
	}
	if route3.AuthKey != "key-1-a" {
		t.Errorf("Expected route3.AuthKey to remain sticky on key-1-a, got %s", route3.AuthKey)
	}

	// Step 3d: Lock key-1-a with 429. Next selection should switch to key-1-b.
	sm.RecordUpstreamResult("key-1-a", 429)
	route4, err := router.SelectRoute("test-model")
	if err != nil {
		t.Fatalf("Failed to select route when key-1-a is locked: %v", err)
	}
	if route4.AuthKey != "key-1-b" {
		t.Errorf("Expected route4.AuthKey to switch to key-1-b, got %s", route4.AuthKey)
	}

	// Step 3e: Next selection should STAY sticky on key-1-b.
	route4b, err := router.SelectRoute("test-model")
	if err != nil {
		t.Fatalf("Failed to select route: %v", err)
	}
	if route4b.AuthKey != "key-1-b" {
		t.Errorf("Expected route4b.AuthKey to stay sticky on key-1-b, got %s", route4b.AuthKey)
	}

	// Step 3f: Expire lock on key-1-a. Route should STILL stay on key-1-b because it is sticky.
	sm.mu.Lock()
	sm.backoffStates["key-1-a"].lockedUntil = time.Now().Add(-1 * time.Second)
	sm.mu.Unlock()

	route4c, err := router.SelectRoute("test-model")
	if err != nil {
		t.Fatalf("Failed to select route: %v", err)
	}
	if route4c.AuthKey != "key-1-b" {
		t.Errorf("Expected route4c.AuthKey to remain on key-1-b even after key-1-a unlocked, got %s", route4c.AuthKey)
	}

	// Step 3g: Disable all keys of prov-1 (lock both key-1-a and key-1-b)
	sm.RecordUpstreamResult("key-1-a", 429)
	sm.RecordUpstreamResult("key-1-b", 429)

	// Selecting route now should fallback to prov-2 because all keys of prov-1 are locked
	route5, err := router.SelectRoute("test-model")
	if err != nil {
		t.Fatalf("Failed to fallback to prov-2: %v", err)
	}
	if route5.ModelProvider.Name != "prov-2" {
		t.Errorf("Expected fallback to prov-2, got %s", route5.ModelProvider.Name)
	}
	if route5.AuthKey != "key-2-a" {
		t.Errorf("Expected key-2-a, got %s", route5.AuthKey)
	}
}

// 4. Test Request Body Modification
func TestModifyRequestBody(t *testing.T) {
	rawJSON := []byte(`{
		"model": "client-model-name",
		"reasoning_effort": "high",
		"temperature": 0.7,
		"messages": [
			{"role": "user", "content": "hello"},
			{
				"role": "assistant",
				"tool_calls": [
					{
						"id": "call-1",
						"type": "function",
						"function": {"name": "test"}
					}
				]
			}
		]
	}`)

	routeGemini := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Name:  "gemini",
			Model: "upstream-gemini",
			RequestBody: RequestBodyConfig{
				Delete: []interface{}{
					"reasoning_effort",
				},
				Extra: []map[string]interface{}{
					{
						"extra_field_1": "value1",
						"extra_body": map[string]interface{}{
							"google": map[string]interface{}{
								"thinking_config": map[string]interface{}{
									"thinking_level":   "high",
									"include_thoughts": true,
								},
							},
						},
					},
				},
			},
		},
	}

	// 1. Test with Gemini provider (bypass should be injected)
	modifiedGemini, _, err := ModifyRequestBody(rawJSON, routeGemini, nil, nil, nil)
	if err != nil {
		t.Fatalf("Failed to modify body for gemini: %v", err)
	}

	var parsedGemini map[string]interface{}
	if err := json.Unmarshal(modifiedGemini, &parsedGemini); err != nil {
		t.Fatalf("Modified gemini body is invalid JSON: %v", err)
	}

	// Verify model replace
	if parsedGemini["model"] != "upstream-gemini" {
		t.Errorf("Expected model upstream-gemini, got %v", parsedGemini["model"])
	}

	// Verify delete
	if _, exists := parsedGemini["reasoning_effort"]; exists {
		t.Error("Expected reasoning_effort to be deleted, but it exists")
	}

	// Verify existing untouched fields
	if parsedGemini["temperature"] != 0.7 {
		t.Errorf("Expected temperature to remain 0.7, got %v", parsedGemini["temperature"])
	}

	// Verify extra fields
	if parsedGemini["extra_field_1"] != "value1" {
		t.Errorf("Expected extra_field_1 to be value1, got %v", parsedGemini["extra_field_1"])
	}

	// Verify deep merged fields
	extraBody, ok := parsedGemini["extra_body"].(map[string]interface{})
	if !ok {
		t.Fatal("Expected extra_body to be a map")
	}
	google, ok := extraBody["google"].(map[string]interface{})
	if !ok {
		t.Fatal("Expected extra_body.google to be a map")
	}
	thinkingConfig, ok := google["thinking_config"].(map[string]interface{})
	if !ok {
		t.Fatal("Expected google.thinking_config to be a map")
	}
	if thinkingConfig["thinking_level"] != "high" || thinkingConfig["include_thoughts"] != true {
		t.Errorf("Deep merge values incorrect: %v", thinkingConfig)
	}

	// Verify tool_call signature bypass injection (gemini channel only)
	messagesGemini, ok := parsedGemini["messages"].([]interface{})
	if !ok || len(messagesGemini) < 2 {
		t.Fatal("Expected messages list with at least 2 items")
	}
	assistantMsgGemini, ok := messagesGemini[1].(map[string]interface{})
	if !ok {
		t.Fatal("Expected second message to be a map")
	}
	toolCallsGemini, ok := assistantMsgGemini["tool_calls"].([]interface{})
	if !ok || len(toolCallsGemini) == 0 {
		t.Fatal("Expected tool_calls list")
	}
	callGemini, ok := toolCallsGemini[0].(map[string]interface{})
	if !ok {
		t.Fatal("Expected tool call to be a map")
	}
	extraContent, ok := callGemini["extra_content"].(map[string]interface{})
	if !ok {
		t.Fatal("Expected extra_content map")
	}
	googleContent, ok := extraContent["google"].(map[string]interface{})
	if !ok {
		t.Fatal("Expected google sub-map")
	}
	if googleContent["thought_signature"] != "skip_thought_signature_validator" {
		t.Errorf("Expected thought_signature skip_thought_signature_validator, got %v", googleContent["thought_signature"])
	}

	// 2. Test with Non-Gemini provider (bypass should NOT be injected)
	routeOther := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Name:  "openai",
			Model: "gpt-4o",
		},
	}

	modifiedOther, _, err := ModifyRequestBody(rawJSON, routeOther, nil, nil, nil)
	if err != nil {
		t.Fatalf("Failed to modify body for other: %v", err)
	}

	var parsedOther map[string]interface{}
	if err := json.Unmarshal(modifiedOther, &parsedOther); err != nil {
		t.Fatalf("Modified other body is invalid JSON: %v", err)
	}

	messagesOther, ok := parsedOther["messages"].([]interface{})
	if !ok || len(messagesOther) < 2 {
		t.Fatal("Expected messages list with at least 2 items")
	}
	assistantMsgOther, ok := messagesOther[1].(map[string]interface{})
	if !ok {
		t.Fatal("Expected second message to be a map")
	}
	toolCallsOther, ok := assistantMsgOther["tool_calls"].([]interface{})
	if !ok || len(toolCallsOther) == 0 {
		t.Fatal("Expected tool_calls list")
	}
	callOther, ok := toolCallsOther[0].(map[string]interface{})
	if !ok {
		t.Fatal("Expected tool call to be a map")
	}
	if _, exists := callOther["extra_content"]; exists {
		t.Error("Expected extra_content to NOT exist for non-gemini provider")
	}
}

// 5. Test JSON non-streaming reasoning extraction
func TestProcessJSONResponse(t *testing.T) {
	rawJSON := []byte(`{
		"choices": [{
			"message": {
				"role": "assistant",
				"content": "Before solving this, <thought>I am reasoning step-by-step</thought>the answer is 42."
			}
		}]
	}`)

	modified := ProcessJSONResponse(rawJSON, "<thought>", "</thought>", "")
	var obj map[string]interface{}
	if err := json.Unmarshal(modified, &obj); err != nil {
		t.Fatalf("Invalid JSON returned: %v", err)
	}

	choices := obj["choices"].([]interface{})
	choice := choices[0].(map[string]interface{})
	message := choice["message"].(map[string]interface{})

	content := message["content"].(string)
	reasoning := message["reasoning"].(string)
	reasoningContent := message["reasoning_content"].(string)

	if content != "Before solving this, the answer is 42." {
		t.Errorf("Expected stripped content, got %q", content)
	}
	if reasoning != "I am reasoning step-by-step" {
		t.Errorf("Expected reasoning field to contain the steps, got %q", reasoning)
	}
	if reasoningContent != "I am reasoning step-by-step" {
		t.Errorf("Expected reasoning_content to contain the steps, got %q", reasoningContent)
	}
}

// 6. Test Streaming reasoning extraction (SSE state machine)
func TestProcessSSELine(t *testing.T) {
	extractor := NewStreamExtractor("<thought>", "</thought>", "")

	// Simulation of consecutive incoming stream lines
	lines := [][]byte{
		[]byte("data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n"),
		[]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Hello, <th\"}}]}\n"),
		[]byte("data: {\"choices\":[{\"delta\":{\"content\":\"ought>I think therefore \"}}]}\n"),
		[]byte("data: {\"choices\":[{\"delta\":{\"content\":\"I am.</th\"}}]}\n"),
		[]byte("data: {\"choices\":[{\"delta\":{\"content\":\"ought> Nice.\"}}]}\n"),
	}

	var results []string
	for _, l := range lines {
		out := extractor.ProcessSSELine(l)
		results = append(results, string(out))
	}

	// Verify delta content is correctly split in downstream output
	// Expected parts:
	// Part 1: "Hello, " as content
	// Part 2: "I think therefore I am." as reasoning/reasoning_content
	// Part 3: " Nice." as content

	var combinedContent string
	var combinedReasoning string

	for _, r := range results {
		if !strings.HasPrefix(r, "data: ") {
			continue
		}
		trimmed := strings.TrimPrefix(r, "data: ")
		trimmed = strings.TrimSuffix(trimmed, "\n")
		trimmed = strings.TrimSuffix(trimmed, "\r")

		var obj map[string]interface{}
		if err := json.Unmarshal([]byte(trimmed), &obj); err != nil {
			continue
		}
		choices := obj["choices"].([]interface{})
		choice := choices[0].(map[string]interface{})
		delta := choice["delta"].(map[string]interface{})

		if c, exists := delta["content"]; exists {
			combinedContent += c.(string)
		}
		if rContent, exists := delta["reasoning"]; exists {
			combinedReasoning += rContent.(string)
		}
	}

	if combinedContent != "Hello,  Nice." {
		t.Errorf("Expected combinedContent 'Hello,  Nice.', got %q", combinedContent)
	}

	if combinedReasoning != "I think therefore I am." {
		t.Errorf("Expected combinedReasoning 'I think therefore I am.', got %q", combinedReasoning)
	}
}

func TestProcessJSONResponse_ReasoningField(t *testing.T) {
	rawJSON := []byte(`{
		"choices": [
			{
				"finish_reason": "stop",
				"index": 0,
				"message": {
					"content": [
						{
							"closed": true,
							"thinking": [
								{
									"text": "嗯，用户问了为什么大海是蓝色",
									"type": "text"
								}
							],
							"type": "thinking"
						},
						{
							"text": "hello",
							"type": "text"
						}
					],
					"role": "assistant"
				}
			}
		]
	}`)

	modified := ProcessJSONResponse(rawJSON, "", "", "thinking")
	var obj map[string]interface{}
	if err := json.Unmarshal(modified, &obj); err != nil {
		t.Fatalf("Invalid JSON returned: %v", err)
	}

	choices := obj["choices"].([]interface{})
	choice := choices[0].(map[string]interface{})
	message := choice["message"].(map[string]interface{})

	content := message["content"].(string)
	reasoning := message["reasoning"].(string)
	reasoningContent := message["reasoning_content"].(string)

	if content != "hello" {
		t.Errorf("Expected content 'hello', got %q", content)
	}
	if reasoning != "嗯，用户问了为什么大海是蓝色" {
		t.Errorf("Expected reasoning '嗯，用户问了为什么大海是蓝色', got %q", reasoning)
	}
	if reasoningContent != "嗯，用户问了为什么大海是蓝色" {
		t.Errorf("Expected reasoning_content '嗯，用户问了为什么大海是蓝色', got %q", reasoningContent)
	}
}

func TestProcessSSELine_ReasoningField(t *testing.T) {
	extractor := NewStreamExtractor("", "", "thinking")

	sseLine := []byte(`data: {"choices":[{"index":0,"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"象"}]}]},"finish_reason":null}]}` + "\n")

	out := extractor.ProcessSSELine(sseLine)
	if !bytes.HasPrefix(out, []byte("data: ")) {
		t.Fatalf("Expected output to start with data: , got %s", string(out))
	}

	trimmed := bytes.TrimPrefix(out, []byte("data: "))
	var obj map[string]interface{}
	if err := json.Unmarshal(trimmed, &obj); err != nil {
		t.Fatalf("Failed to unmarshal output: %v", err)
	}

	choices := obj["choices"].([]interface{})
	choice := choices[0].(map[string]interface{})
	delta := choice["delta"].(map[string]interface{})

	if delta["reasoning"] != "象" || delta["reasoning_content"] != "象" {
		t.Errorf("Expected reasoning and reasoning_content '象', got reasoning=%v reasoning_content=%v", delta["reasoning"], delta["reasoning_content"])
	}

	if _, exists := delta["content"]; exists {
		t.Errorf("Expected content to be deleted when it only contains thinking, got %v", delta["content"])
	}
}

// 7. Test Gemini Request and Response Translation
func TestGeminiTranslation(t *testing.T) {
	// A helper route representing gemini api_type
	route := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Name:    "gemini-provider",
			Model:   "gemini-2.5-flash",
			ApiType: "gemini",
			RequestBody: RequestBodyConfig{
				Extra: []map[string]interface{}{
					{
						"generationConfig": map[string]interface{}{
							"thinkingConfig": map[string]interface{}{
								"thinkingBudget": 1024,
							},
						},
					},
				},
			},
		},
	}

	// 7.1 Test Request Translation
	openAIReq := map[string]interface{}{
		"model": "gpt-4o",
		"messages": []interface{}{
			map[string]interface{}{
				"role":    "system",
				"content": "You are a helpful assistant.",
			},
			map[string]interface{}{
				"role": "user",
				"content": []interface{}{
					map[string]interface{}{
						"type": "text",
						"text": "What is in this image and what is the temperature in London?",
					},
					map[string]interface{}{
						"type": "image_url",
						"image_url": map[string]interface{}{
							"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
						},
					},
				},
			},
			map[string]interface{}{
				"role": "assistant",
				"tool_calls": []interface{}{
					map[string]interface{}{
						"id":   "call_xyz123",
						"type": "function",
						"function": map[string]interface{}{
							"name":      "get_current_temperature",
							"arguments": `{"location":"London"}`,
						},
						"extra_content": map[string]interface{}{
							"google": map[string]interface{}{
								"thought_signature": "CuoCAY89a19w6WWC6i",
							},
						},
					},
				},
			},
			map[string]interface{}{
				"role":         "tool",
				"tool_call_id": "call_xyz123",
				"content":      `{"temperature":"15C"}`,
			},
		},
		"tools": []interface{}{
			map[string]interface{}{
				"type": "function",
				"function": map[string]interface{}{
					"name":        "get_current_temperature",
					"description": "Gets the current temperature.",
					"parameters": map[string]interface{}{
						"$schema": "http://json-schema.org/draft-07/schema#",
						"type":    "object",
						"properties": map[string]interface{}{
							"location": map[string]interface{}{
								"type":                 "string",
								"additionalProperties": false,
							},
						},
						"required":             []interface{}{"location"},
						"additionalProperties": false,
					},
				},
			},
		},
		"tool_choice": "required",
		"temperature": 0.7,
		"max_tokens":  2048,
		"stop":        []interface{}{"\n", "stop_word"},
	}

	reqBytes, err := json.Marshal(openAIReq)
	if err != nil {
		t.Fatalf("Failed to marshal OpenAI request: %v", err)
	}

	translatedBytes, err := plugins.TransformRequestToGemini(reqBytes, nil, buildPluginContext(route, nil, nil, nil))
	if err != nil {
		t.Fatalf("TransformRequestToGemini failed: %v", err)
	}

	var geminiReq map[string]interface{}
	if err := json.Unmarshal(translatedBytes, &geminiReq); err != nil {
		t.Fatalf("Failed to unmarshal translated Gemini request: %v", err)
	}

	// Verify System Instruction
	sysInst, ok := geminiReq["systemInstruction"].(map[string]interface{})
	if !ok {
		t.Errorf("Expected systemInstruction to be set")
	} else {
		parts, _ := sysInst["parts"].([]interface{})
		if len(parts) != 1 || parts[0].(map[string]interface{})["text"] != "You are a helpful assistant." {
			t.Errorf("System instruction text not mapped correctly: %v", parts)
		}
	}

	// Verify Contents & Roles
	contents, ok := geminiReq["contents"].([]interface{})
	if !ok || len(contents) != 3 {
		t.Fatalf("Expected 3 items in contents, got %v", len(contents))
	}

	// Turn 1: user text & inline image data
	turn1 := contents[0].(map[string]interface{})
	if turn1["role"] != "user" {
		t.Errorf("Expected first role to be user, got %v", turn1["role"])
	}
	parts1 := turn1["parts"].([]interface{})
	if len(parts1) != 2 {
		t.Fatalf("Expected 2 parts in user content, got %d", len(parts1))
	}
	if parts1[1].(map[string]interface{})["text"] != "What is in this image and what is the temperature in London?" {
		t.Errorf("Expected user text part, got %v", parts1[1])
	}
	inlineData := parts1[0].(map[string]interface{})["inline_data"].(map[string]interface{})
	if inlineData["mime_type"] != "image/png" || inlineData["data"] != "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==" {
		t.Errorf("Expected user inline image data, got %v", inlineData)
	}

	// Turn 2: assistant tool call with thoughtSignature
	turn2 := contents[1].(map[string]interface{})
	if turn2["role"] != "model" {
		t.Errorf("Expected second role to be model, got %v", turn2["role"])
	}
	parts2 := turn2["parts"].([]interface{})
	if len(parts2) != 1 {
		t.Fatalf("Expected 1 part in assistant message, got %d", len(parts2))
	}
	fcPart := parts2[0].(map[string]interface{})
	fc := fcPart["functionCall"].(map[string]interface{})
	if fc["name"] != "get_current_temperature" {
		t.Errorf("Expected functionCall name 'get_current_temperature', got %v", fc["name"])
	}
	if fcPart["thoughtSignature"] != "CuoCAY89a19w6WWC6i" {
		t.Errorf("Expected thoughtSignature 'CuoCAY89a19w6WWC6i', got %v", fcPart["thoughtSignature"])
	}

	// Turn 3: tool output
	turn3 := contents[2].(map[string]interface{})
	if turn3["role"] != "user" {
		t.Errorf("Expected third role to be user, got %v", turn3["role"])
	}
	parts3 := turn3["parts"].([]interface{})
	if len(parts3) != 1 {
		t.Fatalf("Expected 1 part in tool message, got %d", len(parts3))
	}
	fr := parts3[0].(map[string]interface{})["functionResponse"].(map[string]interface{})
	if fr["name"] != "get_current_temperature" {
		t.Errorf("Expected functionResponse name 'get_current_temperature', got %v", fr["name"])
	}
	respMap := fr["response"].(map[string]interface{})
	if respMap["temperature"] != "15C" {
		t.Errorf("Expected response temperature '15C', got %v", respMap)
	}

	// Verify Tools (functionDeclarations)
	tools, ok := geminiReq["tools"].([]interface{})
	if !ok || len(tools) != 1 {
		t.Fatalf("Expected 1 tools entry, got %v", tools)
	}
	fd := tools[0].(map[string]interface{})["functionDeclarations"].([]interface{})
	if len(fd) != 1 || fd[0].(map[string]interface{})["name"] != "get_current_temperature" {
		t.Errorf("Expected get_current_temperature function declaration, got %v", fd)
	}
	params := fd[0].(map[string]interface{})["parameters"].(map[string]interface{})
	if params["type"] != "OBJECT" {
		t.Errorf("Expected root parameters type 'OBJECT', got %v", params["type"])
	}
	if _, ok := params["$schema"]; ok {
		t.Errorf("Expected '$schema' to be cleaned from parameters")
	}
	if _, ok := params["additionalProperties"]; ok {
		t.Errorf("Expected 'additionalProperties' to be cleaned from parameters")
	}
	locationProp := params["properties"].(map[string]interface{})["location"].(map[string]interface{})
	if locationProp["type"] != "STRING" {
		t.Errorf("Expected property type 'STRING', got %v", locationProp["type"])
	}
	if _, ok := locationProp["additionalProperties"]; ok {
		t.Errorf("Expected nested 'additionalProperties' to be cleaned from location properties")
	}

	// Verify Tool Choice
	toolConfig, ok := geminiReq["toolConfig"].(map[string]interface{})
	if !ok {
		t.Fatalf("Expected toolConfig to be set")
	}
	if toolConfig["includeServerSideToolInvocations"] != true {
		t.Errorf("Expected includeServerSideToolInvocations to be true, got %v", toolConfig["includeServerSideToolInvocations"])
	}
	fcConfig := toolConfig["functionCallingConfig"].(map[string]interface{})
	if fcConfig["mode"] != "ANY" {
		t.Errorf("Expected mode 'ANY', got %v", fcConfig["mode"])
	}

	// Verify generationConfig & Merge configs
	genConfig, ok := geminiReq["generationConfig"].(map[string]interface{})
	if !ok {
		t.Fatalf("Expected generationConfig to be set")
	}
	if genConfig["temperature"].(float64) != 0.7 {
		t.Errorf("Expected temperature 0.7, got %v", genConfig["temperature"])
	}
	if genConfig["maxOutputTokens"].(float64) != 2048 {
		t.Errorf("Expected maxOutputTokens 2048, got %v", genConfig["maxOutputTokens"])
	}
	stops := genConfig["stopSequences"].([]interface{})
	if len(stops) != 2 || stops[0].(string) != "\n" || stops[1].(string) != "stop_word" {
		t.Errorf("Expected stopSequences [\"\\n\", \"stop_word\"], got %v", stops)
	}
	// Verify custom config merge
	thinkingConfig := genConfig["thinkingConfig"].(map[string]interface{})
	if thinkingConfig["thinkingBudget"].(float64) != 1024 {
		t.Errorf("Expected merged thinkingBudget 1024, got %v", thinkingConfig["thinkingBudget"])
	}

	// 7.2 Test Response Translation
	geminiRespJSON := `{
		"candidates": [
			{
				"content": {
					"role": "model",
					"parts": [
						{
							"text": "Let me think...",
							"thought": true
						},
						{
							"text": "Here is the temperature."
						},
						{
							"functionCall": {
								"name": "get_current_temperature",
								"args": {
									"location": "London"
								}
							},
							"thoughtSignature": "CuoCAY89a19w6WWC6i"
						}
					]
				},
				"finishReason": "STOP"
			}
		],
		"usageMetadata": {
			"promptTokenCount": 36,
			"candidatesTokenCount": 7,
			"totalTokenCount": 117
		}
	}`

	translatedResp, err := plugins.ProcessGeminiJSONResponse([]byte(geminiRespJSON), "gemini-2.5-flash")
	if err != nil {
		t.Fatalf("ProcessGeminiJSONResponse failed: %v", err)
	}

	var openAIResp map[string]interface{}
	if err := json.Unmarshal(translatedResp, &openAIResp); err != nil {
		t.Fatalf("Failed to unmarshal translated OpenAI response: %v", err)
	}

	choices := openAIResp["choices"].([]interface{})
	if len(choices) != 1 {
		t.Fatalf("Expected 1 choice, got %d", len(choices))
	}
	choice := choices[0].(map[string]interface{})
	message := choice["message"].(map[string]interface{})

	if message["role"] != "assistant" {
		t.Errorf("Expected role 'assistant', got %v", message["role"])
	}
	if message["content"] != "Here is the temperature." {
		t.Errorf("Expected content 'Here is the temperature.', got %q", message["content"])
	}
	if message["reasoning_content"] != "Let me think..." {
		t.Errorf("Expected reasoning_content 'Let me think...', got %q", message["reasoning_content"])
	}
	if choice["finish_reason"] != "tool_calls" {
		t.Errorf("Expected finish_reason 'tool_calls', got %v", choice["finish_reason"])
	}

	toolCalls := message["tool_calls"].([]interface{})
	if len(toolCalls) != 1 {
		t.Fatalf("Expected 1 tool call, got %d", len(toolCalls))
	}
	tc := toolCalls[0].(map[string]interface{})
	if tc["type"] != "function" {
		t.Errorf("Expected type 'function', got %v", tc["type"])
	}
	fn := tc["function"].(map[string]interface{})
	if fn["name"] != "get_current_temperature" {
		t.Errorf("Expected function name 'get_current_temperature', got %v", fn["name"])
	}
	if fn["arguments"] != `{"location":"London"}` {
		t.Errorf("Expected arguments '{\\\"location\\\":\\\"London\\\"}', got %q", fn["arguments"])
	}
	extra := tc["extra_content"].(map[string]interface{})
	googleSig := extra["google"].(map[string]interface{})["thought_signature"].(string)
	if googleSig != "CuoCAY89a19w6WWC6i" {
		t.Errorf("Expected thought_signature 'CuoCAY89a19w6WWC6i', got %v", googleSig)
	}

	// 7.3 Test SSE Response Translation
	sseLines := [][]byte{
		[]byte(`data: {"candidates": [{"content": {"role": "model","parts": [{"text": "Thinking process...","thought": true}]}}]}` + "\n"),
		[]byte(`data: {"candidates": [{"content": {"role": "model","parts": [{"text": "Hello, world!"}]}}]}` + "\n"),
		[]byte(`data: {"candidates": [{"content": {"role": "model","parts": [{"functionCall": {"name": "test_func","args": {}},"thoughtSignature": "xyz"}]},"finishReason": "STOP"}]}` + "\n"),
	}

	var outputLines []string
	for _, l := range sseLines {
		out := plugins.ProcessGeminiSSELine(l, "chatcmpl-test", 12345678, "gemini-2.5-flash")
		if out != nil {
			outputLines = append(outputLines, string(out))
		}
	}

	if len(outputLines) != 3 {
		t.Fatalf("Expected 3 SSE output lines, got %d", len(outputLines))
	}

	// Verify Chunk 1 (Thinking)
	var chunk1 map[string]interface{}
	cleaned1 := strings.TrimPrefix(strings.TrimSpace(outputLines[0]), "data: ")
	if err := json.Unmarshal([]byte(cleaned1), &chunk1); err != nil {
		t.Fatalf("Failed to parse chunk 1: %v", err)
	}
	c1Delta := chunk1["choices"].([]interface{})[0].(map[string]interface{})["delta"].(map[string]interface{})
	if c1Delta["reasoning_content"] != "Thinking process..." {
		t.Errorf("Expected reasoning_content 'Thinking process...', got %v", c1Delta["reasoning_content"])
	}

	// Verify Chunk 2 (Content)
	var chunk2 map[string]interface{}
	cleaned2 := strings.TrimPrefix(strings.TrimSpace(outputLines[1]), "data: ")
	if err := json.Unmarshal([]byte(cleaned2), &chunk2); err != nil {
		t.Fatalf("Failed to parse chunk 2: %v", err)
	}
	c2Delta := chunk2["choices"].([]interface{})[0].(map[string]interface{})["delta"].(map[string]interface{})
	if c2Delta["content"] != "Hello, world!" {
		t.Errorf("Expected content 'Hello, world!', got %v", c2Delta["content"])
	}

	// Verify Chunk 3 (Tool Call)
	var chunk3 map[string]interface{}
	cleaned3 := strings.TrimPrefix(strings.TrimSpace(outputLines[2]), "data: ")
	if err := json.Unmarshal([]byte(cleaned3), &chunk3); err != nil {
		t.Fatalf("Failed to parse chunk 3: %v", err)
	}
	c3Choice := chunk3["choices"].([]interface{})[0].(map[string]interface{})
	c3Delta := c3Choice["delta"].(map[string]interface{})
	c3TC := c3Delta["tool_calls"].([]interface{})[0].(map[string]interface{})
	if c3TC["function"].(map[string]interface{})["name"] != "test_func" {
		t.Errorf("Expected tool_call function name 'test_func', got %v", c3TC)
	}
	if c3Choice["finish_reason"] != "tool_calls" {
		t.Errorf("Expected finish_reason 'tool_calls', got %v", c3Choice["finish_reason"])
	}

	// 7.4 Test Gemini Usage metadata with thoughtsTokenCount and cachedContentTokenCount
	usageRespJSON := `{
		"candidates": [
			{
				"content": {
					"parts": [
						{"text": "**My Initial Assessment...", "thought": true},
						{"text": "Hello! How can I help you today?"}
					],
					"role": "model"
				},
				"finishReason": "STOP",
				"index": 0
			}
		],
		"usageMetadata": {
			"promptTokenCount": 2,
			"candidatesTokenCount": 9,
			"thoughtsTokenCount": 64,
			"totalTokenCount": 75,
			"cachedContentTokenCount": 50
		}
	}`

	parsedResp, err := plugins.ProcessGeminiJSONResponse([]byte(usageRespJSON), "gemini-3.8-flash")
	if err != nil {
		t.Fatalf("ProcessGeminiJSONResponse failed for usage test: %v", err)
	}

	var parsedOpenAI map[string]interface{}
	if err := json.Unmarshal(parsedResp, &parsedOpenAI); err != nil {
		t.Fatalf("Failed to parse JSON response: %v", err)
	}

	parsedUsage, ok := parsedOpenAI["usage"].(map[string]interface{})
	if !ok {
		t.Fatalf("Expected usage map, got %v", parsedOpenAI["usage"])
	}

	if parsedUsage["prompt_tokens"].(float64) != 2 {
		t.Errorf("Expected prompt_tokens 2, got %v", parsedUsage["prompt_tokens"])
	}
	// completion_tokens should be 9 + 64 = 73
	if parsedUsage["completion_tokens"].(float64) != 73 {
		t.Errorf("Expected completion_tokens 73, got %v", parsedUsage["completion_tokens"])
	}
	if parsedUsage["total_tokens"].(float64) != 75 {
		t.Errorf("Expected total_tokens 75, got %v", parsedUsage["total_tokens"])
	}

	promptDetails, ok := parsedUsage["prompt_tokens_details"].(map[string]interface{})
	if !ok || promptDetails["cached_tokens"].(float64) != 50 {
		t.Errorf("Expected cached_tokens 50, got %v", promptDetails)
	}

	compDetails, ok := parsedUsage["completion_tokens_details"].(map[string]interface{})
	if !ok || compDetails["reasoning_tokens"].(float64) != 64 {
		t.Errorf("Expected reasoning_tokens 64, got %v", compDetails)
	}

	// 7.5 Test SSE stream: content chunks carry no usage, dedicated final chunk does.
	// Simulates the two upstream chunks from the issue (both carry usageMetadata).
	geminiPlugin := &plugins.GeminiPlugin{}
	streamCtx := &plugins.Context{ModelName: "gemini-3.8-flash"}
	sseChunk1 := []byte(`data: {"candidates":[{"content":{"parts":[{"text":"Hello! How can I help you today?"}],"role":"model"},"index":0}],"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":9,"totalTokenCount":66,"thoughtsTokenCount":55},"modelVersion":"gemini-3.8-flash"}` + "\n")
	sseChunk2 := []byte(`data: {"candidates":[{"content":{"parts":[{"text":"","thoughtSignature":"EvUCCvICARFN..."}],"role":"model"},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":9,"totalTokenCount":66,"thoughtsTokenCount":55},"modelVersion":"gemini-3.8-flash"}` + "\n")

	out1, err := geminiPlugin.TransformStreamChunk(plugins.EndpointChat, sseChunk1, streamCtx)
	if err != nil {
		t.Fatalf("TransformStreamChunk chunk1 failed: %v", err)
	}
	var parsed1 map[string]interface{}
	if err := json.Unmarshal([]byte(strings.TrimPrefix(strings.TrimSpace(string(out1)), "data: ")), &parsed1); err != nil {
		t.Fatalf("Failed to unmarshal content chunk1: %v", err)
	}
	if _, hasUsage := parsed1["usage"]; hasUsage {
		t.Errorf("Expected no usage in intermediate content chunk, got %v", parsed1["usage"])
	}

	out2, err := geminiPlugin.TransformStreamChunk(plugins.EndpointChat, sseChunk2, streamCtx)
	if err != nil {
		t.Fatalf("TransformStreamChunk chunk2 failed: %v", err)
	}
	var parsed2 map[string]interface{}
	if err := json.Unmarshal([]byte(strings.TrimPrefix(strings.TrimSpace(string(out2)), "data: ")), &parsed2); err != nil {
		t.Fatalf("Failed to unmarshal content chunk2: %v", err)
	}
	if _, hasUsage := parsed2["usage"]; hasUsage {
		t.Errorf("Expected no usage in final content chunk, got %v", parsed2["usage"])
	}
	// Stable id/created across chunks of the same stream.
	if parsed1["id"] != parsed2["id"] {
		t.Errorf("Expected stable chunk id, got %v vs %v", parsed1["id"], parsed2["id"])
	}

	// Upstream [DONE] is swallowed; final usage + [DONE] come from FinalStreamChunk.
	if doneOut, _ := geminiPlugin.TransformStreamChunk(plugins.EndpointChat, []byte("data: [DONE]\n"), streamCtx); doneOut != nil {
		t.Errorf("Expected upstream [DONE] to be swallowed, got %q", string(doneOut))
	}

	finalChunk := geminiPlugin.FinalStreamChunk(plugins.EndpointChat, streamCtx)
	if finalChunk == nil {
		t.Fatalf("Expected dedicated final usage chunk, got nil")
	}
	var parsedFinal map[string]interface{}
	if err := json.Unmarshal([]byte(strings.TrimPrefix(strings.TrimSpace(string(finalChunk)), "data: ")), &parsedFinal); err != nil {
		t.Fatalf("Failed to unmarshal final usage chunk: %v", err)
	}
	if len(parsedFinal["choices"].([]interface{})) != 0 {
		t.Errorf("Expected empty choices in final usage chunk, got %v", parsedFinal["choices"])
	}
	if parsedFinal["id"] != parsed1["id"] {
		t.Errorf("Expected final chunk id %v to match stream id %v", parsedFinal["id"], parsed1["id"])
	}
	sseUsage, ok := parsedFinal["usage"].(map[string]interface{})
	if !ok {
		t.Fatalf("Expected usage in final chunk, got %v", parsedFinal["usage"])
	}
	if sseUsage["prompt_tokens"].(float64) != 2 {
		t.Errorf("Expected prompt_tokens 2, got %v", sseUsage["prompt_tokens"])
	}
	if sseUsage["completion_tokens"].(float64) != 64 { // 9 + 55
		t.Errorf("Expected completion_tokens 64, got %v", sseUsage["completion_tokens"])
	}
	if sseUsage["total_tokens"].(float64) != 66 {
		t.Errorf("Expected total_tokens 66, got %v", sseUsage["total_tokens"])
	}
	sseCompDetails, ok := sseUsage["completion_tokens_details"].(map[string]interface{})
	if !ok || sseCompDetails["reasoning_tokens"].(float64) != 55 {
		t.Errorf("Expected SSE reasoning_tokens 55, got %v", sseCompDetails)
	}

	// 7.6 Final usage chunk is always sent, even without upstream usageMetadata.
	emptyCtx := &plugins.Context{ModelName: "gemini-3.8-flash"}
	plainChunk := []byte(`data: {"candidates":[{"content":{"parts":[{"text":"Hi"}],"role":"model"},"index":0}]}` + "\n")
	plainOut, _ := geminiPlugin.TransformStreamChunk(plugins.EndpointChat, plainChunk, emptyCtx)
	var parsedPlain map[string]interface{}
	if err := json.Unmarshal([]byte(strings.TrimPrefix(strings.TrimSpace(string(plainOut)), "data: ")), &parsedPlain); err != nil {
		t.Fatalf("Failed to unmarshal plain chunk: %v", err)
	}
	if _, hasUsage := parsedPlain["usage"]; hasUsage {
		t.Errorf("Expected no usage in plain content chunk, got %v", parsedPlain["usage"])
	}
	zeroFinal := geminiPlugin.FinalStreamChunk(plugins.EndpointChat, emptyCtx)
	if zeroFinal == nil {
		t.Fatalf("Expected zero usage chunk even without upstream usage, got nil")
	}
	var parsedZero map[string]interface{}
	if err := json.Unmarshal([]byte(strings.TrimPrefix(strings.TrimSpace(string(zeroFinal)), "data: ")), &parsedZero); err != nil {
		t.Fatalf("Failed to unmarshal zero usage chunk: %v", err)
	}
	zeroUsage := parsedZero["usage"].(map[string]interface{})
	if zeroUsage["prompt_tokens"].(float64) != 0 || zeroUsage["completion_tokens"].(float64) != 0 || zeroUsage["total_tokens"].(float64) != 0 {
		t.Errorf("Expected zero usage, got %v", zeroUsage)
	}
}

// 8. Test deepMerge recursive merging and map normalization
func deepMerge(dst, src map[string]interface{}) {
	plugins.DeepMerge(dst, src)
}

func TestDeepMergeMaps(t *testing.T) {
	dst := map[string]interface{}{
		"generationConfig": map[string]interface{}{
			"maxOutputTokens": 32000,
			"topP":            0.95,
		},
	}

	src := map[string]interface{}{
		"generationConfig": map[interface{}]interface{}{
			"thinkingConfig": map[interface{}]interface{}{
				"includeThoughts": true,
				"thinkingLevel":   "HIGH",
			},
		},
	}

	deepMerge(dst, src)

	genConfig, ok := dst["generationConfig"].(map[string]interface{})
	if !ok {
		t.Fatalf("Expected generationConfig to be map[string]interface{}")
	}

	// Verify original keys are preserved
	if genConfig["maxOutputTokens"] != 32000 {
		t.Errorf("Expected maxOutputTokens 32000, got %v", genConfig["maxOutputTokens"])
	}
	if genConfig["topP"] != 0.95 {
		t.Errorf("Expected topP 0.95, got %v", genConfig["topP"])
	}

	// Verify merged nested keys are present and converted
	thinkingConfig, ok := genConfig["thinkingConfig"].(map[string]interface{})
	if !ok {
		t.Fatalf("Expected thinkingConfig to be map[string]interface{}, got: %v", genConfig["thinkingConfig"])
	}

	if thinkingConfig["includeThoughts"] != true {
		t.Errorf("Expected includeThoughts true, got %v", thinkingConfig["includeThoughts"])
	}
	if thinkingConfig["thinkingLevel"] != "HIGH" {
		t.Errorf("Expected thinkingLevel 'HIGH', got %v", thinkingConfig["thinkingLevel"])
	}
}

// 10. Test deepMerge slice/array merging
func TestDeepMergeSlices(t *testing.T) {
	dst := map[string]interface{}{
		"tools": []interface{}{
			map[string]interface{}{
				"function": map[string]interface{}{
					"name":        "get_weather",
					"description": "get the weather",
				},
			},
		},
	}

	src := map[string]interface{}{
		"tools": []interface{}{
			map[interface{}]interface{}{
				"google_search": map[interface{}]interface{}{},
			},
			// Duplicate function to test deduplication
			map[interface{}]interface{}{
				"function": map[interface{}]interface{}{
					"name":        "get_weather",
					"description": "get the weather",
				},
			},
		},
	}

	deepMerge(dst, src)

	tools, ok := dst["tools"].([]interface{})
	if !ok {
		t.Fatalf("Expected tools to be a slice")
	}

	// Should have exactly 2 tools (the original get_weather, the new google_search, and the duplicate is deduplicated)
	if len(tools) != 2 {
		t.Fatalf("Expected tools slice length to be 2, got %d. Tools: %v", len(tools), tools)
	}

	tool1, ok := tools[0].(map[string]interface{})
	if !ok {
		t.Fatalf("Expected tool 1 to be a map")
	}
	if fn, ok := tool1["function"].(map[string]interface{}); !ok || fn["name"] != "get_weather" {
		t.Errorf("Expected tool 1 to be get_weather function, got %v", tool1)
	}

	tool2, ok := tools[1].(map[string]interface{})
	if !ok {
		t.Fatalf("Expected tool 2 to be a map")
	}
	if _, exists := tool2["google_search"]; !exists {
		t.Errorf("Expected tool 2 to be google_search map, got %v", tool2)
	}
}

func TestOpenAIPluginTransformStreamChunkReasoningField(t *testing.T) {
	plugin := plugins.Get("openai")
	if plugin == nil {
		t.Fatalf("OpenAI plugin not registered")
	}

	ctx := &plugins.Context{
		ReasoningField: "thinking",
		IsStream:       true,
	}

	sseLine := []byte("data: {\"choices\":[{\"delta\":{\"thinking\":\"Deep thinking content\",\"content\":null}}]}\n\n")

	transformed, err := plugin.TransformStreamChunk(plugins.EndpointChat, sseLine, ctx)
	if err != nil {
		t.Fatalf("Unexpected error: %v", err)
	}

	trimmed := bytes.TrimSpace(transformed)
	if !bytes.HasPrefix(trimmed, []byte("data: ")) {
		t.Fatalf("Expected SSE data prefix, got: %s", string(transformed))
	}

	payload := bytes.TrimPrefix(trimmed, []byte("data: "))
	var res map[string]interface{}
	if err := json.Unmarshal(payload, &res); err != nil {
		t.Fatalf("Failed to parse transformed JSON payload: %v", err)
	}

	choices, ok := res["choices"].([]interface{})
	if !ok || len(choices) == 0 {
		t.Fatalf("Missing choices in transformed payload")
	}
	delta, ok := choices[0].(map[string]interface{})["delta"].(map[string]interface{})
	if !ok {
		t.Fatalf("Missing delta in choice")
	}

	if delta["reasoning"] != "Deep thinking content" {
		t.Errorf("Expected reasoning field 'Deep thinking content', got '%v'", delta["reasoning"])
	}
	if delta["reasoning_content"] != "Deep thinking content" {
		t.Errorf("Expected reasoning_content field 'Deep thinking content', got '%v'", delta["reasoning_content"])
	}
	if _, exists := delta["thinking"]; exists {
		t.Errorf("Original reasoning field 'thinking' should have been removed, but exists")
	}
}

func TestTransformImageRequestToGemini(t *testing.T) {
	route := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Model: "gemini-3.1-flash-image",
			RequestBody: RequestBodyConfig{
				Extra: []map[string]interface{}{
					{
						"generationConfig": map[string]interface{}{
							"thinkingConfig": map[string]interface{}{
								"thinkingLevel": "HIGH",
							},
						},
					},
				},
			},
		},
	}

	reqBody := []byte(`{
		"prompt": "A cute orange cat",
		"n": 2,
		"size": "1024x768"
	}`)

	modified, err := plugins.TransformImageRequestToGemini(reqBody, buildPluginContext(route, nil, nil, nil))
	if err != nil {
		t.Fatalf("Failed to transform: %v", err)
	}

	var m map[string]interface{}
	if err := json.Unmarshal(modified, &m); err != nil {
		t.Fatalf("Modified is not valid JSON: %v", err)
	}

	// Verify prompt
	contents := m["contents"].([]interface{})
	parts := contents[0].(map[string]interface{})["parts"].([]interface{})
	if parts[0].(map[string]interface{})["text"] != "A cute orange cat" {
		t.Errorf("Expected prompt 'A cute orange cat', got %v", parts[0])
	}

	// Verify generationConfig
	genConfig := m["generationConfig"].(map[string]interface{})
	if genConfig["candidateCount"].(float64) != 2 {
		t.Errorf("Expected candidateCount 2, got %v", genConfig["candidateCount"])
	}

	// Verify imageConfig size parsing (1024x768 is 4:3 aspect ratio, 1024 max dim is 1K size)
	imgConfig := genConfig["imageConfig"].(map[string]interface{})
	if imgConfig["aspectRatio"] != "4:3" {
		t.Errorf("Expected aspectRatio '4:3', got %q", imgConfig["aspectRatio"])
	}
	if imgConfig["imageSize"] != "1K" {
		t.Errorf("Expected imageSize '1K', got %q", imgConfig["imageSize"])
	}

	// Verify merged extra
	thinking := genConfig["thinkingConfig"].(map[string]interface{})
	if thinking["thinkingLevel"] != "HIGH" {
		t.Errorf("Expected merged thinkingLevel 'HIGH', got %q", thinking["thinkingLevel"])
	}
}

func TestProcessGeminiImageResponse(t *testing.T) {
	geminiResp := []byte(`{
		"candidates": [
			{
				"content": {
					"parts": [
						{
							"inlineData": {
								"mimeType": "image/png",
								"data": "iVBORw0KGgoAAAANSUhEUgAA"
							}
						}
					]
				}
			}
		],
		"usageMetadata": {
			"promptTokenCount": 3,
			"candidatesTokenCount": 1120,
			"totalTokenCount": 1123
		}
	}`)

	clientReq := []byte(`{
		"prompt": "A cute orange cat",
		"size": "1024x1024",
		"quality": "medium",
		"output_format": "png",
		"background": "opaque"
	}`)

	// 1. Test DEFAULT response format (omitted), which should return 'b64_json'
	respDefault, err := plugins.ProcessGeminiImageResponse(geminiResp, clientReq)
	if err != nil {
		t.Fatalf("Failed to process default: %v", err)
	}

	var mDefault map[string]interface{}
	if err := json.Unmarshal(respDefault, &mDefault); err != nil {
		t.Fatalf("Processed default resp is not valid JSON: %v", err)
	}

	if mDefault["background"] != "opaque" {
		t.Errorf("Expected background 'opaque', got %v", mDefault["background"])
	}
	if mDefault["output_format"] != "png" {
		t.Errorf("Expected output_format 'png', got %v", mDefault["output_format"])
	}
	if mDefault["size"] != "1024x1024" {
		t.Errorf("Expected size '1024x1024', got %v", mDefault["size"])
	}
	if mDefault["quality"] != "medium" {
		t.Errorf("Expected quality 'medium', got %v", mDefault["quality"])
	}

	usage := mDefault["usage"].(map[string]interface{})
	if usage["total_tokens"].(float64) != 1123 {
		t.Errorf("Expected usage total_tokens 1123, got %v", usage["total_tokens"])
	}
	if usage["input_tokens"].(float64) != 3 {
		t.Errorf("Expected usage input_tokens 3, got %v", usage["input_tokens"])
	}
	if usage["output_tokens"].(float64) != 1120 {
		t.Errorf("Expected usage output_tokens 1120, got %v", usage["output_tokens"])
	}

	dataDefault := mDefault["data"].([]interface{})
	if len(dataDefault) != 1 {
		t.Fatalf("Expected 1 data item, got %d", len(dataDefault))
	}

	itemDefault := dataDefault[0].(map[string]interface{})
	if itemDefault["b64_json"] != "iVBORw0KGgoAAAANSUhEUgAA" {
		t.Errorf("Expected b64_json 'iVBORw0KGgoAAAANSUhEUgAA', got %q", itemDefault["b64_json"])
	}

	// 2. Test that explicit 'url' client format is IGNORED and returns 'b64_json' anyway
	clientReqURL := []byte(`{
		"response_format": "url"
	}`)
	respURL, err := plugins.ProcessGeminiImageResponse(geminiResp, clientReqURL)
	if err != nil {
		t.Fatalf("Failed to process: %v", err)
	}

	var mURL map[string]interface{}
	_ = json.Unmarshal(respURL, &mURL)
	dataURL := mURL["data"].([]interface{})
	itemURL := dataURL[0].(map[string]interface{})
	if itemURL["b64_json"] != "iVBORw0KGgoAAAANSUhEUgAA" {
		t.Errorf("Expected b64_json 'iVBORw0KGgoAAAANSUhEUgAA', got %q", itemURL["b64_json"])
	}
}

func TestModifyImageRequestBody(t *testing.T) {
	// 1. OpenAI-compatible route
	routeOpenAI := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Model: "dall-e-3",
			RequestBody: RequestBodyConfig{
				Delete: []interface{}{"moderation"},
				Extra: []map[string]interface{}{
					{"style": "vivid"},
				},
			},
		},
	}

	clientReq := []byte(`{
		"prompt": "A sunset",
		"moderation": "auto",
		"size": "512x512"
	}`)

	modOpenAI, _, err := ModifyImageRequestBody(clientReq, routeOpenAI, nil)
	if err != nil {
		t.Fatalf("Failed: %v", err)
	}

	var mOpenAI map[string]interface{}
	_ = json.Unmarshal(modOpenAI, &mOpenAI)

	if mOpenAI["model"] != "dall-e-3" {
		t.Errorf("Expected model 'dall-e-3', got %v", mOpenAI["model"])
	}
	if _, exists := mOpenAI["moderation"]; exists {
		t.Error("Expected moderation to be deleted")
	}
	if mOpenAI["style"] != "vivid" {
		t.Errorf("Expected style 'vivid', got %v", mOpenAI["style"])
	}

	// 2. Gemini route
	routeGemini := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Model:   "gemini-3.1-flash-image",
			ApiType: "gemini",
		},
	}

	modGemini, _, err := ModifyImageRequestBody(clientReq, routeGemini, nil)
	if err != nil {
		t.Fatalf("Failed: %v", err)
	}

	var mGemini map[string]interface{}
	_ = json.Unmarshal(modGemini, &mGemini)
	if _, exists := mGemini["contents"]; !exists {
		t.Error("Expected transformed Gemini request with 'contents' field")
	}
}

func TestGeminiTranslationBypass(t *testing.T) {
	route := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Name:    "gemini-provider",
			Model:   "gemini-2.5-flash",
			ApiType: "gemini",
		},
	}

	openAIReq := map[string]interface{}{
		"model": "gpt-4o",
		"messages": []interface{}{
			map[string]interface{}{
				"role": "assistant",
				"tool_calls": []interface{}{
					map[string]interface{}{
						"id":   "call_xyz123",
						"type": "function",
						"function": map[string]interface{}{
							"name":      "get_current_temperature",
							"arguments": `{"location":"London"}`,
						},
					},
				},
			},
		},
	}

	reqBytes, err := json.Marshal(openAIReq)
	if err != nil {
		t.Fatalf("Failed to marshal OpenAI request: %v", err)
	}

	translatedBytes, err := plugins.TransformRequestToGemini(reqBytes, nil, buildPluginContext(route, nil, nil, nil))
	if err != nil {
		t.Fatalf("TransformRequestToGemini failed: %v", err)
	}

	var geminiReq map[string]interface{}
	if err := json.Unmarshal(translatedBytes, &geminiReq); err != nil {
		t.Fatalf("Failed to unmarshal translated Gemini request: %v", err)
	}

	contents, ok := geminiReq["contents"].([]interface{})
	if !ok || len(contents) != 2 {
		t.Fatalf("Expected 2 items in contents, got %v", len(contents))
	}

	turn := contents[0].(map[string]interface{})
	parts := turn["parts"].([]interface{})
	if len(parts) != 1 {
		t.Fatalf("Expected 1 part, got %d", len(parts))
	}

	fcPart := parts[0].(map[string]interface{})
	if fcPart["thoughtSignature"] != "skip_thought_signature_validator" {
		t.Errorf("Expected thoughtSignature 'skip_thought_signature_validator', got %v", fcPart["thoughtSignature"])
	}

	turn2 := contents[1].(map[string]interface{})
	if turn2["role"] != "user" {
		t.Errorf("Expected turn 2 role user, got %v", turn2["role"])
	}
}

func TestModifyImageEditRequestBody(t *testing.T) {
	// Construct route for Gemini
	routeGemini := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Name:    "gemini",
			Model:   "gemini-2.5-flash",
			ApiType: "gemini",
			RequestBody: RequestBodyConfig{
				Extra: []map[string]interface{}{
					{"generationConfig": map[string]interface{}{"temperature": 0.5}},
				},
			},
		},
		AuthKey:  "test-api-key",
		KeyIndex: 0,
	}

	// Construct route for OpenAI (non-gemini)
	routeOpenAI := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Name:    "openai",
			Model:   "dall-e-2",
			ApiType: "openai",
			RequestBody: RequestBodyConfig{
				Delete: []interface{}{"n"},
				Extra: []map[string]interface{}{
					{"size": "512x512"},
				},
			},
		},
		AuthKey:  "test-api-key",
		KeyIndex: 0,
	}

	// Create a multipart request body helper
	createMultipartRequest := func(t *testing.T) (*http.Request, []byte) {
		var buf bytes.Buffer
		writer := multipart.NewWriter(&buf)

		_ = writer.WriteField("model", "original-model")
		_ = writer.WriteField("prompt", "a cute dog wearing a hat")
		_ = writer.WriteField("n", "1")
		_ = writer.WriteField("size", "1024x1024")

		part, err := writer.CreateFormFile("image", "dog.png")
		if err != nil {
			t.Fatalf("failed to create image field: %v", err)
		}
		_, _ = part.Write([]byte("fake-png-data"))

		_ = writer.Close()

		req, err := http.NewRequest("POST", "/v1/images/edits", &buf)
		if err != nil {
			t.Fatalf("failed to create request: %v", err)
		}
		req.Header.Set("Content-Type", writer.FormDataContentType())

		return req, buf.Bytes()
	}

	// Test 1: Gemini Translation
	reqGemini, rawBodyGemini := createMultipartRequest(t)
	// We need to parse multipart form first as executeUpstreamRequest does
	err := reqGemini.ParseMultipartForm(32 << 20)
	if err != nil {
		t.Fatalf("failed to parse form: %v", err)
	}

	modifiedGemini, contentTypeGemini, err := ModifyImageEditRequestBody(rawBodyGemini, routeGemini, reqGemini)
	if err != nil {
		t.Fatalf("Gemini ModifyImageEditRequestBody failed: %v", err)
	}

	if contentTypeGemini != "application/json; charset=utf-8" {
		t.Errorf("Expected Content-Type 'application/json; charset=utf-8', got %q", contentTypeGemini)
	}

	var geminiReq map[string]interface{}
	if err := json.Unmarshal(modifiedGemini, &geminiReq); err != nil {
		t.Fatalf("Failed to parse gemini request JSON: %v", err)
	}

	contents, ok := geminiReq["contents"].([]interface{})
	if !ok || len(contents) == 0 {
		t.Fatalf("Invalid contents in Gemini request: %v", geminiReq)
	}
	parts := contents[0].(map[string]interface{})["parts"].([]interface{})
	if len(parts) != 2 {
		t.Fatalf("Expected 2 parts (prompt text and inline image), got %d", len(parts))
	}
	promptText := parts[1].(map[string]interface{})["text"].(string)
	if promptText != "a cute dog wearing a hat" {
		t.Errorf("Expected prompt text 'a cute dog wearing a hat', got %q", promptText)
	}
	inlineData := parts[0].(map[string]interface{})["inline_data"].(map[string]interface{})
	if inlineData["mime_type"] != "image/png" {
		t.Errorf("Expected mime_type 'image/png', got %v", inlineData["mime_type"])
	}

	// Check generationConfig
	genConfig := geminiReq["generationConfig"].(map[string]interface{})
	if genConfig["candidateCount"].(float64) != 1 {
		t.Errorf("Expected candidateCount 1, got %v", genConfig["candidateCount"])
	}
	if genConfig["temperature"].(float64) != 0.5 {
		t.Errorf("Expected temperature 0.5, got %v", genConfig["temperature"])
	}
	imageConfig := genConfig["imageConfig"].(map[string]interface{})
	if imageConfig["aspectRatio"] != "1:1" {
		t.Errorf("Expected aspectRatio 1:1, got %v", imageConfig["aspectRatio"])
	}

	// Test 2: OpenAI (non-gemini) Modification
	reqOpenAI, rawBodyOpenAI := createMultipartRequest(t)
	err = reqOpenAI.ParseMultipartForm(32 << 20)
	if err != nil {
		t.Fatalf("failed to parse form: %v", err)
	}

	modifiedOpenAI, contentTypeOpenAI, err := ModifyImageEditRequestBody(rawBodyOpenAI, routeOpenAI, reqOpenAI)
	if err != nil {
		t.Fatalf("OpenAI ModifyImageEditRequestBody failed: %v", err)
	}

	if !strings.HasPrefix(contentTypeOpenAI, "multipart/form-data; boundary=") {
		t.Errorf("Expected Content-Type starting with 'multipart/form-data; boundary=', got %q", contentTypeOpenAI)
	}

	// Parse modified body back as multipart request
	parsedReq, err := http.NewRequest("POST", "/v1/images/edits", bytes.NewReader(modifiedOpenAI))
	if err != nil {
		t.Fatalf("failed to construct request from modified: %v", err)
	}
	parsedReq.Header.Set("Content-Type", contentTypeOpenAI)
	err = parsedReq.ParseMultipartForm(32 << 20)
	if err != nil {
		t.Fatalf("failed to parse modified multipart form: %v", err)
	}

	if parsedReq.FormValue("model") != "dall-e-2" {
		t.Errorf("Expected model replaced with 'dall-e-2', got %q", parsedReq.FormValue("model"))
	}
	if parsedReq.FormValue("size") != "512x512" {
		t.Errorf("Expected size replaced with extra field '512x512', got %q", parsedReq.FormValue("size"))
	}
	if parsedReq.FormValue("n") != "" {
		t.Errorf("Expected key 'n' deleted, but got %q", parsedReq.FormValue("n"))
	}

	// Verify image file is still present
	imageHeaders := parsedReq.MultipartForm.File["image"]
	if len(imageHeaders) == 0 {
		t.Error("Expected image file header in modified body, got none")
	} else {
		fh := imageHeaders[0]
		file, err := fh.Open()
		if err != nil {
			t.Fatalf("failed to open image: %v", err)
		}
		data, _ := io.ReadAll(file)
		if string(data) != "fake-png-data" {
			t.Errorf("Expected file content 'fake-png-data', got %q", string(data))
		}
	}
}

func TestModifyImageEditRequestBody_MultipleImages(t *testing.T) {
	routeGemini := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Model:   "gemini-1.5-pro",
			ApiType: "gemini",
			RequestBody: RequestBodyConfig{
				Extra: []map[string]interface{}{
					{"temperature": 0.5},
				},
			},
		},
	}

	routeOpenAI := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Model:   "dall-e-2",
			ApiType: "openai",
			RequestBody: RequestBodyConfig{
				Delete: []interface{}{"n"},
				Extra: []map[string]interface{}{
					{"size": "512x512"},
				},
			},
		},
	}

	createMultipartRequestMultiple := func(t *testing.T) (*http.Request, []byte) {
		var buf bytes.Buffer
		writer := multipart.NewWriter(&buf)

		_ = writer.WriteField("model", "original-model")
		_ = writer.WriteField("prompt", "compare these two images")
		_ = writer.WriteField("n", "1")
		_ = writer.WriteField("size", "1024x1024")

		part1, err := writer.CreateFormFile("image[]", "img1.png")
		if err != nil {
			t.Fatalf("failed to create image[] part 1: %v", err)
		}
		_, _ = part1.Write([]byte("fake-png-data-1"))

		part2, err := writer.CreateFormFile("image[]", "img2.png")
		if err != nil {
			t.Fatalf("failed to create image[] part 2: %v", err)
		}
		_, _ = part2.Write([]byte("fake-png-data-2"))

		_ = writer.Close()

		req, err := http.NewRequest("POST", "/v1/images/edits", &buf)
		if err != nil {
			t.Fatalf("failed to create request: %v", err)
		}
		req.Header.Set("Content-Type", writer.FormDataContentType())

		return req, buf.Bytes()
	}

	// Test 1: Gemini Translation with Multiple Images
	reqGemini, rawBodyGemini := createMultipartRequestMultiple(t)
	err := reqGemini.ParseMultipartForm(32 << 20)
	if err != nil {
		t.Fatalf("failed to parse form: %v", err)
	}

	modifiedGemini, contentTypeGemini, err := ModifyImageEditRequestBody(rawBodyGemini, routeGemini, reqGemini)
	if err != nil {
		t.Fatalf("Gemini ModifyImageEditRequestBody failed: %v", err)
	}

	if contentTypeGemini != "application/json; charset=utf-8" {
		t.Errorf("Expected Content-Type 'application/json; charset=utf-8', got %q", contentTypeGemini)
	}

	var geminiReq map[string]interface{}
	if err := json.Unmarshal(modifiedGemini, &geminiReq); err != nil {
		t.Fatalf("Failed to parse gemini request JSON: %v", err)
	}

	contents, ok := geminiReq["contents"].([]interface{})
	if !ok || len(contents) == 0 {
		t.Fatalf("Invalid contents in Gemini request: %v", geminiReq)
	}
	parts := contents[0].(map[string]interface{})["parts"].([]interface{})
	// Expected: 1 text part (prompt) + 2 image parts
	if len(parts) != 3 {
		t.Fatalf("Expected 3 parts (prompt text and 2 inline images), got %d", len(parts))
	}
	promptText := parts[2].(map[string]interface{})["text"].(string)
	if promptText != "compare these two images" {
		t.Errorf("Expected prompt text 'compare these two images', got %q", promptText)
	}

	// Verify image 1
	img1Data := parts[0].(map[string]interface{})["inline_data"].(map[string]interface{})
	if img1Data["mime_type"] != "image/png" {
		t.Errorf("Expected img1 mime_type 'image/png', got %v", img1Data["mime_type"])
	}
	// Verify image 2
	img2Data := parts[1].(map[string]interface{})["inline_data"].(map[string]interface{})
	if img2Data["mime_type"] != "image/png" {
		t.Errorf("Expected img2 mime_type 'image/png', got %v", img2Data["mime_type"])
	}

	// Test 2: OpenAI Modification with Multiple Images
	reqOpenAI, rawBodyOpenAI := createMultipartRequestMultiple(t)
	err = reqOpenAI.ParseMultipartForm(32 << 20)
	if err != nil {
		t.Fatalf("failed to parse form: %v", err)
	}

	modifiedOpenAI, contentTypeOpenAI, err := ModifyImageEditRequestBody(rawBodyOpenAI, routeOpenAI, reqOpenAI)
	if err != nil {
		t.Fatalf("OpenAI ModifyImageEditRequestBody failed: %v", err)
	}

	// Parse modified body back as multipart request
	parsedReq, err := http.NewRequest("POST", "/v1/images/edits", bytes.NewReader(modifiedOpenAI))
	if err != nil {
		t.Fatalf("failed to construct request from modified: %v", err)
	}
	parsedReq.Header.Set("Content-Type", contentTypeOpenAI)
	err = parsedReq.ParseMultipartForm(32 << 20)
	if err != nil {
		t.Fatalf("failed to parse modified multipart form: %v", err)
	}

	// Verify image[] files are still present and both of them exist
	imageHeaders := parsedReq.MultipartForm.File["image[]"]
	if len(imageHeaders) != 2 {
		t.Errorf("Expected 2 image[] file headers in modified body, got %d", len(imageHeaders))
	} else {
		fh1 := imageHeaders[0]
		file1, _ := fh1.Open()
		data1, _ := io.ReadAll(file1)
		file1.Close()
		if string(data1) != "fake-png-data-1" {
			t.Errorf("Expected file 1 content 'fake-png-data-1', got %q", string(data1))
		}

		fh2 := imageHeaders[1]
		file2, _ := fh2.Open()
		data2, _ := io.ReadAll(file2)
		file2.Close()
		if string(data2) != "fake-png-data-2" {
			t.Errorf("Expected file 2 content 'fake-png-data-2', got %q", string(data2))
		}
	}
}

func TestAudioSpeechTranslation(t *testing.T) {
	// Test request translation from OpenAI to Gemini
	openAIReq := []byte(`{
		"model": "tts-1",
		"input": "Hello world from the speech generator!",
		"voice": "alloy",
		"speed": 1.5,
		"response_format": "mp3",
		"instructions": "Speak in a cheerful and positive tone."
	}`)

	route := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Name:    "gemini-provider",
			Model:   "gemini-3.1-flash-tts-preview",
			ApiType: "gemini",
		},
	}

	translated, err := plugins.TransformAudioSpeechRequestToGemini(openAIReq, buildPluginContext(route, nil, nil, nil))
	if err != nil {
		t.Fatalf("TransformAudioSpeechRequestToGemini failed: %v", err)
	}

	var parsed map[string]interface{}
	if err := json.Unmarshal(translated, &parsed); err != nil {
		t.Fatalf("Failed to parse translated request JSON: %v", err)
	}

	// Verify systemInstruction
	sysInst, ok := parsed["systemInstruction"].(map[string]interface{})
	if !ok {
		t.Errorf("Expected systemInstruction to be set")
	} else {
		sysParts := sysInst["parts"].([]interface{})
		if len(sysParts) != 1 || sysParts[0].(map[string]interface{})["text"] != "Speak in a cheerful and positive tone." {
			t.Errorf("Expected systemInstruction 'Speak in a cheerful and positive tone.', got %v", sysParts)
		}
	}

	// Verify input text and speed tag prefix
	contents := parsed["contents"].([]interface{})
	parts := contents[0].(map[string]interface{})["parts"].([]interface{})
	text := parts[0].(map[string]interface{})["text"].(string)
	if !strings.Contains(text, "[fast]") || !strings.Contains(text, "Hello world") {
		t.Errorf("Expected [fast] prefix, got %q", text)
	}

	// Verify voice config mapping (alloy -> Puck)
	genConfig := parsed["generationConfig"].(map[string]interface{})
	modalities := genConfig["responseModalities"].([]interface{})
	if modalities[0].(string) != "AUDIO" {
		t.Errorf("Expected responseModalities [\"AUDIO\"], got %v", modalities)
	}
	speechConfig := genConfig["speechConfig"].(map[string]interface{})
	voiceName := speechConfig["voiceConfig"].(map[string]interface{})["prebuiltVoiceConfig"].(map[string]interface{})["voiceName"].(string)
	if voiceName != "Puck" {
		t.Errorf("Expected mapped voice name 'Puck', got %q", voiceName)
	}

	// Test response translation
	geminiResp := []byte(`{
		"candidates": [
			{
				"content": {
					"parts": [
						{
							"inlineData": {
								"mimeType": "audio/pcm",
								"data": "SGVsbG8="
							}
						}
					]
				}
			}
		]
	}`)

	// SGVsbG8= is base64 for "Hello"
	outWav, err := plugins.ProcessGeminiAudioResponse(geminiResp, openAIReq)
	if err != nil {
		t.Fatalf("ProcessGeminiAudioResponse failed: %v", err)
	}

	// It should have WAV header by default since response_format is "mp3"
	if len(outWav) <= 44 {
		t.Errorf("Expected WAV output to be longer than 44 bytes, got %d", len(outWav))
	}
	if string(outWav[0:4]) != "RIFF" {
		t.Errorf("Expected RIFF prefix, got %q", string(outWav[0:4]))
	}
	if string(outWav[44:]) != "Hello" {
		t.Errorf("Expected decrypted content 'Hello', got %q", string(outWav[44:]))
	}

	// If response_format is "pcm", it should return raw PCM data
	pcmReq := []byte(`{
		"model": "tts-1",
		"input": "Hello world",
		"voice": "alloy",
		"response_format": "pcm"
	}`)
	outPCM, err := plugins.ProcessGeminiAudioResponse(geminiResp, pcmReq)
	if err != nil {
		t.Fatalf("ProcessGeminiAudioResponse failed with pcm format: %v", err)
	}
	if string(outPCM) != "Hello" {
		t.Errorf("Expected raw PCM data 'Hello', got %q", string(outPCM))
	}
}

func createTestMultipartRequest(t *testing.T, fields map[string]string, fileFieldName, fileName, fileContent string) *http.Request {
	var b bytes.Buffer
	w := multipart.NewWriter(&b)

	for k, v := range fields {
		err := w.WriteField(k, v)
		if err != nil {
			t.Fatalf("Failed to write field %s: %v", k, err)
		}
	}

	if fileFieldName != "" {
		part, err := w.CreateFormFile(fileFieldName, fileName)
		if err != nil {
			t.Fatalf("Failed to create form file %s: %v", fileFieldName, err)
		}
		_, err = part.Write([]byte(fileContent))
		if err != nil {
			t.Fatalf("Failed to write file content: %v", err)
		}
	}

	err := w.Close()
	if err != nil {
		t.Fatalf("Failed to close writer: %v", err)
	}

	req, err := http.NewRequest("POST", "/v1/audio/transcriptions", &b)
	if err != nil {
		t.Fatalf("Failed to create request: %v", err)
	}
	req.Header.Set("Content-Type", w.FormDataContentType())

	return req
}

func TestModifyAudioTranscriptionMultipartBody(t *testing.T) {
	fields := map[string]string{
		"model":           "whisper-1",
		"response_format": "json",
	}
	req := createTestMultipartRequest(t, fields, "file", "test.mp3", "audiobytes")

	err := req.ParseMultipartForm(32 << 20)
	if err != nil {
		t.Fatalf("ParseMultipartForm failed: %v", err)
	}

	route := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Model: "upstream-whisper",
			RequestBody: RequestBodyConfig{
				Delete: []interface{}{"response_format"},
				Extra: []map[string]interface{}{
					{"temperature": 0.5},
				},
			},
		},
	}

	p := plugins.Get("openai")
	ctx := buildPluginContext(route, req, nil, nil)
	body, contentType, err := p.TransformRequest(plugins.EndpointAudioTranscription, nil, req, ctx)
	if err != nil {
		t.Fatalf("ModifyAudioTranscriptionMultipartBody failed: %v", err)
	}

	if !strings.Contains(contentType, "multipart/form-data") {
		t.Errorf("Expected multipart content type, got %s", contentType)
	}

	// Build a new request to parse and verify the modified fields
	parsedReq, err := http.NewRequest("POST", "/v1/audio/transcriptions", bytes.NewReader(body))
	if err != nil {
		t.Fatalf("Failed to create parsing request: %v", err)
	}
	parsedReq.Header.Set("Content-Type", contentType)

	err = parsedReq.ParseMultipartForm(32 << 20)
	if err != nil {
		t.Fatalf("ParseMultipartForm on modified body failed: %v", err)
	}

	if parsedReq.FormValue("model") != "upstream-whisper" {
		t.Errorf("Expected model to be replaced with 'upstream-whisper', got %q", parsedReq.FormValue("model"))
	}

	if parsedReq.FormValue("response_format") != "" {
		t.Errorf("Expected response_format to be deleted, but got %q", parsedReq.FormValue("response_format"))
	}

	if parsedReq.FormValue("temperature") != "0.5" {
		t.Errorf("Expected temperature to be extra injected with value '0.5', got %q", parsedReq.FormValue("temperature"))
	}
}

func TestTransformAudioTranscriptionRequestToGeminiInline(t *testing.T) {
	fields := map[string]string{
		"model":           "whisper-1",
		"response_format": "verbose_json",
		"prompt":          "transcribe this clearly",
		"language":        "en",
	}
	// Content-Type of file will be auto-detected or default to audio/mp3 based on filename
	req := createTestMultipartRequest(t, fields, "file", "audio.mp3", "dummy-mp3-bytes")

	err := req.ParseMultipartForm(32 << 20)
	if err != nil {
		t.Fatalf("ParseMultipartForm failed: %v", err)
	}

	route := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Model: "gemini-flash-1.5-transcribe",
		},
		AuthKey: "api-key",
	}

	cfg := &Config{
		Proxy: "http://localhost:8080",
	}
	proxyMgr := NewProxyManager()

	modified, err := plugins.TransformAudioTranscriptionRequestToGemini(req, buildPluginContext(route, req, cfg, proxyMgr))
	if err != nil {
		t.Fatalf("TransformAudioTranscriptionRequestToGemini failed: %v", err)
	}

	var geminiReq map[string]interface{}
	if err := json.Unmarshal(modified, &geminiReq); err != nil {
		t.Fatalf("Transformed body is not valid JSON: %v", err)
	}

	contents, ok := geminiReq["contents"].([]interface{})
	if !ok || len(contents) == 0 {
		t.Fatal("Missing or invalid contents in Gemini request")
	}

	parts, ok := contents[0].(map[string]interface{})["parts"].([]interface{})
	if !ok || len(parts) != 2 {
		t.Fatalf("Expected 2 parts (instruction text + audio part), got %d parts", len(parts))
	}

	instruction, ok := parts[0].(map[string]interface{})["text"].(string)
	if !ok || !strings.Contains(instruction, "Transcribe") {
		t.Errorf("Expected transcription instructions, got %v", parts[0])
	}
	if !strings.Contains(instruction, "transcribe this clearly") {
		t.Errorf("Expected user style prompt in instructions, got %q", instruction)
	}
	if !strings.Contains(instruction, "language is en") {
		t.Errorf("Expected language instruction, got %q", instruction)
	}

	audioPart := parts[1].(map[string]interface{})
	inlineData, ok := audioPart["inline_data"].(map[string]interface{})
	if !ok {
		t.Fatalf("Expected inline_data part, got %v", audioPart)
	}

	if inlineData["mime_type"] != "audio/mp3" {
		t.Errorf("Expected audio/mp3 mime_type, got %v", inlineData["mime_type"])
	}

	expectedBase64 := base64.StdEncoding.EncodeToString([]byte("dummy-mp3-bytes"))
	if inlineData["data"] != expectedBase64 {
		t.Errorf("Expected base64 audio data %q, got %q", expectedBase64, inlineData["data"])
	}

	genConfig, ok := geminiReq["generationConfig"].(map[string]interface{})
	if !ok {
		t.Fatal("Missing generationConfig")
	}

	if genConfig["responseMimeType"] != "application/json" {
		t.Errorf("Expected responseMimeType application/json, got %v", genConfig["responseMimeType"])
	}

	responseSchema, ok := genConfig["responseSchema"].(map[string]interface{})
	if !ok || responseSchema["type"] != "OBJECT" {
		t.Errorf("Expected Object responseSchema, got %v", responseSchema)
	}
}

func TestProcessGeminiTranscriptionResponse_Simple(t *testing.T) {
	geminiResp := []byte(`{
		"candidates": [
			{
				"content": {
					"parts": [
						{
							"text": "This is a simple transcription."
						}
					]
				}
			}
		]
	}`)

	// Test mapping to JSON
	outJSON, err := plugins.ProcessGeminiTranscriptionResponse(geminiResp, false, "", "json")
	if err != nil {
		t.Fatalf("ProcessGeminiTranscriptionResponse failed: %v", err)
	}

	var parsed map[string]interface{}
	if err := json.Unmarshal(outJSON, &parsed); err != nil {
		t.Fatalf("Output is not valid JSON: %v", err)
	}

	if parsed["text"] != "This is a simple transcription." {
		t.Errorf("Expected text 'This is a simple transcription.', got %q", parsed["text"])
	}

	// Test mapping to raw text
	outText, err := plugins.ProcessGeminiTranscriptionResponse(geminiResp, false, "", "text")
	if err != nil {
		t.Fatalf("ProcessGeminiTranscriptionResponse failed: %v", err)
	}

	if string(outText) != "This is a simple transcription." {
		t.Errorf("Expected raw text 'This is a simple transcription.', got %q", string(outText))
	}
}

func TestProcessGeminiTranscriptionResponse_VerboseTimestamps(t *testing.T) {
	geminiStructuredJSON := `{
		"text": "Hello world. Testing SRT conversion.",
		"segments": [
			{"start": 0.0, "end": 1.5, "text": "Hello world."},
			{"start": 1.5, "end": 4.25, "text": "Testing SRT conversion."}
		]
	}`

	geminiResp := []byte(fmt.Sprintf(`{
		"candidates": [
			{
				"content": {
					"parts": [
						{
							"text": %q
						}
					]
				}
			}
		]
	}`, geminiStructuredJSON))

	// 1. Test mapping to verbose_json
	outVerbose, err := plugins.ProcessGeminiTranscriptionResponse(geminiResp, true, "french", "verbose_json")
	if err != nil {
		t.Fatalf("ProcessGeminiTranscriptionResponse verbose_json failed: %v", err)
	}

	var parsed map[string]interface{}
	if err := json.Unmarshal(outVerbose, &parsed); err != nil {
		t.Fatalf("Output verbose_json is not valid JSON: %v", err)
	}

	if parsed["text"] != "Hello world. Testing SRT conversion." {
		t.Errorf("Expected text 'Hello world. Testing SRT conversion.', got %q", parsed["text"])
	}

	if parsed["language"] != "french" {
		t.Errorf("Expected language 'french', got %q", parsed["language"])
	}

	if parsed["duration"].(float64) != 4.25 {
		t.Errorf("Expected duration 4.25, got %v", parsed["duration"])
	}

	segments, ok := parsed["segments"].([]interface{})
	if !ok || len(segments) != 2 {
		t.Fatalf("Expected 2 segments, got %v", parsed["segments"])
	}

	seg1 := segments[0].(map[string]interface{})
	if seg1["id"].(float64) != 0 || seg1["start"].(float64) != 0.0 || seg1["end"].(float64) != 1.5 || seg1["text"] != "Hello world." {
		t.Errorf("Segment 1 mismatch: %v", seg1)
	}

	seg2 := segments[1].(map[string]interface{})
	if seg2["id"].(float64) != 1 || seg2["start"].(float64) != 1.5 || seg2["end"].(float64) != 4.25 || seg2["text"] != "Testing SRT conversion." {
		t.Errorf("Segment 2 mismatch: %v", seg2)
	}

	// 2. Test mapping to srt format
	outSRT, err := plugins.ProcessGeminiTranscriptionResponse(geminiResp, true, "", "srt")
	if err != nil {
		t.Fatalf("ProcessGeminiTranscriptionResponse srt failed: %v", err)
	}

	expectedSRT := "1\n00:00:00,000 --> 00:00:01,500\nHello world.\n\n2\n00:00:01,500 --> 00:00:04,250\nTesting SRT conversion.\n\n"
	// Replace CRLF if any for OS independence
	normalizedSRT := strings.ReplaceAll(string(outSRT), "\r\n", "\n")
	if normalizedSRT != expectedSRT {
		t.Errorf("SRT content mismatch.\nExpected:\n%q\nGot:\n%q", expectedSRT, normalizedSRT)
	}

	// 3. Test mapping to vtt format
	outVTT, err := plugins.ProcessGeminiTranscriptionResponse(geminiResp, true, "", "vtt")
	if err != nil {
		t.Fatalf("ProcessGeminiTranscriptionResponse vtt failed: %v", err)
	}

	expectedVTT := "WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.500\nHello world.\n\n2\n00:00:01.500 --> 00:00:04.250\nTesting SRT conversion.\n\n"
	normalizedVTT := strings.ReplaceAll(string(outVTT), "\r\n", "\n")
	if normalizedVTT != expectedVTT {
		t.Errorf("VTT content mismatch.\nExpected:\n%q\nGot:\n%q", expectedVTT, normalizedVTT)
	}
}

func TestProcessGeminiSTTStreamLine(t *testing.T) {
	line := []byte(`data: {"candidates":[{"content":{"parts":[{"text":"Skies of blue"}]}}], "usageMetadata": {"promptTokenCount": 140, "candidatesTokenCount": 10, "totalTokenCount": 150, "promptTokensDetails": [{"modality": "AUDIO", "tokenCount": 100}, {"modality": "TEXT", "tokenCount": 40}]}}`)
	delta, usage, err := plugins.ProcessGeminiSTTStreamLine(line)
	if err != nil {
		t.Fatalf("ProcessGeminiSTTStreamLine failed: %v", err)
	}

	if delta != "Skies of blue" {
		t.Errorf("Expected delta 'Skies of blue', got %q", delta)
	}

	if usage == nil {
		t.Fatal("Expected parsed usageMetadata, got nil")
	}

	if usage.PromptTokens != 140 || usage.CandidatesTokens != 10 || usage.TotalTokens != 150 {
		t.Errorf("Usage mismatch: %+v", usage)
	}

	if usage.AudioTokens != 100 || usage.TextTokens != 40 {
		t.Errorf("Usage promptTokensDetails mismatch: %+v", usage)
	}

	// Test EOF line
	doneLine := []byte(`data: [DONE]`)
	_, _, err = plugins.ProcessGeminiSTTStreamLine(doneLine)
	if err != io.EOF {
		t.Errorf("Expected io.EOF on [DONE], got %v", err)
	}
}

func TestTransformRequestToGemini_InputAudio(t *testing.T) {
	route := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Name:    "gemini-provider",
			Model:   "gemini-2.5-flash",
			ApiType: "gemini",
		},
	}

	openAIReq := map[string]interface{}{
		"model": "gpt-4o",
		"messages": []interface{}{
			map[string]interface{}{
				"role": "user",
				"content": []interface{}{
					map[string]interface{}{
						"type": "text",
						"text": "What is in this recording?",
					},
					map[string]interface{}{
						"type": "input_audio",
						"input_audio": map[string]interface{}{
							"data":   "UklGRgAAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=", // valid tiny wav base64
							"format": "wav",
						},
					},
				},
			},
		},
	}

	reqBytes, err := json.Marshal(openAIReq)
	if err != nil {
		t.Fatalf("Failed to marshal OpenAI request: %v", err)
	}

	translatedBytes, err := plugins.TransformRequestToGemini(reqBytes, nil, buildPluginContext(route, nil, nil, nil))
	if err != nil {
		t.Fatalf("TransformRequestToGemini failed: %v", err)
	}

	var geminiReq map[string]interface{}
	if err := json.Unmarshal(translatedBytes, &geminiReq); err != nil {
		t.Fatalf("Failed to unmarshal translated Gemini request: %v", err)
	}

	contents, ok := geminiReq["contents"].([]interface{})
	if !ok || len(contents) != 1 {
		t.Fatalf("Expected 1 item in contents, got %v", len(contents))
	}

	parts := contents[0].(map[string]interface{})["parts"].([]interface{})
	if len(parts) != 2 {
		t.Fatalf("Expected 2 parts, got %d", len(parts))
	}

	inlineData, ok := parts[0].(map[string]interface{})["inline_data"].(map[string]interface{})
	if !ok {
		t.Fatalf("Expected inline_data part, got %v", parts[0])
	}

	if inlineData["mime_type"] != "audio/wav" {
		t.Errorf("Expected audio/wav mime_type, got %v", inlineData["mime_type"])
	}
}

func TestTransformRequestToGemini_File(t *testing.T) {
	route := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Name:    "gemini-provider",
			Model:   "gemini-2.5-flash",
			ApiType: "gemini",
		},
	}

	openAIReq := map[string]interface{}{
		"model": "gpt-4o",
		"messages": []interface{}{
			map[string]interface{}{
				"role": "user",
				"content": []interface{}{
					map[string]interface{}{
						"type": "text",
						"text": "What is in this file?",
					},
					map[string]interface{}{
						"type": "file",
						"file": map[string]interface{}{
							"file_data": "JVBERi0xLjQK",
							"filename":  "report.pdf",
						},
					},
				},
			},
		},
	}

	reqBytes, err := json.Marshal(openAIReq)
	if err != nil {
		t.Fatalf("Failed to marshal OpenAI request: %v", err)
	}

	translatedBytes, err := plugins.TransformRequestToGemini(reqBytes, nil, buildPluginContext(route, nil, nil, nil))
	if err != nil {
		t.Fatalf("TransformRequestToGemini failed: %v", err)
	}

	var geminiReq map[string]interface{}
	if err := json.Unmarshal(translatedBytes, &geminiReq); err != nil {
		t.Fatalf("Failed to unmarshal translated Gemini request: %v", err)
	}

	contents, ok := geminiReq["contents"].([]interface{})
	if !ok || len(contents) != 1 {
		t.Fatalf("Expected 1 item in contents, got %v", len(contents))
	}

	parts := contents[0].(map[string]interface{})["parts"].([]interface{})
	if len(parts) != 2 {
		t.Fatalf("Expected 2 parts, got %d", len(parts))
	}

	inlineData, ok := parts[0].(map[string]interface{})["inline_data"].(map[string]interface{})
	if !ok {
		t.Fatalf("Expected inline_data part, got %v", parts[0])
	}

	if inlineData["mime_type"] != "application/pdf" {
		t.Errorf("Expected application/pdf mime_type, got %v", inlineData["mime_type"])
	}
}

func TestTransformRequestToGemini_EndingWithModelTurn(t *testing.T) {
	route := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Name:    "gemini-provider",
			Model:   "gemini-2.5-flash",
			ApiType: "gemini",
		},
	}

	openAIReq := map[string]interface{}{
		"model": "gpt-4o",
		"messages": []interface{}{
			map[string]interface{}{
				"role":    "user",
				"content": "Hello, please say 1, 2, 3",
			},
			map[string]interface{}{
				"role":    "assistant",
				"content": "1, 2,",
			},
		},
	}

	reqBytes, err := json.Marshal(openAIReq)
	if err != nil {
		t.Fatalf("Failed to marshal OpenAI request: %v", err)
	}

	translatedBytes, err := plugins.TransformRequestToGemini(reqBytes, nil, buildPluginContext(route, nil, nil, nil))
	if err != nil {
		t.Fatalf("TransformRequestToGemini failed: %v", err)
	}

	var geminiReq map[string]interface{}
	if err := json.Unmarshal(translatedBytes, &geminiReq); err != nil {
		t.Fatalf("Failed to unmarshal translated Gemini request: %v", err)
	}

	contents, ok := geminiReq["contents"].([]interface{})
	if !ok || len(contents) != 3 {
		t.Fatalf("Expected 3 items in contents, got %v", len(contents))
	}

	turn1 := contents[0].(map[string]interface{})
	if turn1["role"] != "user" {
		t.Errorf("Expected turn 1 role user, got %v", turn1["role"])
	}

	turn2 := contents[1].(map[string]interface{})
	if turn2["role"] != "model" {
		t.Errorf("Expected turn 2 role model, got %v", turn2["role"])
	}

	turn3 := contents[2].(map[string]interface{})
	if turn3["role"] != "user" {
		t.Errorf("Expected turn 3 role user, got %v", turn3["role"])
	}
	parts3 := turn3["parts"].([]interface{})
	if len(parts3) != 1 || parts3[0].(map[string]interface{})["text"] != "Continue" {
		t.Errorf("Expected turn 3 text Continue, got %v", parts3)
	}
}

func TestDetectMimeTypeFromContent(t *testing.T) {
	tests := []struct {
		name     string
		data     []byte
		expected string
	}{
		{"PDF", []byte("%PDF-1.4\n..."), "application/pdf"},
		{"PNG", []byte("\x89PNG\r\n\x1a\nblah"), "image/png"},
		{"JPEG", []byte("\xff\xd8\xff\xe0\x00\x10JFIF"), "image/jpeg"},
		{"GIF", []byte("GIF89a..."), "image/gif"},
		{"BMP", []byte("BM..."), "image/bmp"},
		{"FLAC", []byte("fLaC..."), "audio/flac"},
		{"OGG", []byte("OggS..."), "audio/ogg"},
		{"MP3_ID3", []byte("ID3..."), "audio/mp3"},
		{"MP3_FrameSync", []byte{0xff, 0xfb, 0x00, 0x00}, "audio/mp3"},
		{"WAV", []byte("RIFF\x00\x00\x00\x00WAVE..."), "audio/wav"},
		{"AVI", []byte("RIFF\x00\x00\x00\x00AVI ..."), "video/avi"},
		{"MP4", append([]byte("\x00\x00\x00\x18ftypmp42"), []byte("isommp42")...), "video/mp4"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := plugins.DetectMimeTypeFromContent(tc.data)
			if got != tc.expected {
				t.Errorf("Expected %q, got %q", tc.expected, got)
			}
		})
	}
}

func TestModifyRequestHeaders(t *testing.T) {
	route := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			RequestHeaders: RequestHeadersConfig{
				Delete: []string{"X-Bad-Header", "Content-Type"},
				Extra: []map[string]interface{}{
					{"Cookie": "session=abc"},
					{"X-Custom-Header": "hello"},
					{"X-Merged-Header": "extra1"},
				},
			},
		},
	}

	req, err := http.NewRequest("POST", "http://localhost", nil)
	if err != nil {
		t.Fatalf("Failed to create request: %v", err)
	}

	req.Header.Set("X-Bad-Header", "should-be-deleted")
	req.Header.Set("Content-Type", "should-be-deleted")
	req.Header.Set("Cookie", "init=123")
	req.Header.Set("X-Merged-Header", "init1")

	ModifyRequestHeaders(req, route)

	// Check deleted headers
	if v := req.Header.Get("X-Bad-Header"); v != "" {
		t.Errorf("Expected X-Bad-Header to be deleted, got %q", v)
	}
	if v := req.Header.Get("Content-Type"); v != "" {
		t.Errorf("Expected Content-Type to be deleted, got %q", v)
	}

	// Check custom new header
	if v := req.Header.Get("X-Custom-Header"); v != "hello" {
		t.Errorf("Expected X-Custom-Header to be 'hello', got %q", v)
	}

	// Check merged Cookie with "; "
	if v := req.Header.Get("Cookie"); v != "init=123; session=abc" {
		t.Errorf("Expected Cookie to be 'init=123; session=abc', got %q", v)
	}

	// Check merged standard header with ", "
	if v := req.Header.Get("X-Merged-Header"); v != "init1, extra1" {
		t.Errorf("Expected X-Merged-Header to be 'init1, extra1', got %q", v)
	}
}

func TestDeleteNestedPath(t *testing.T) {
	bodyJSON := `{
		"model": "gpt-4o",
		"messages": [
			{
				"role": "system",
				"content": "You must output ..."
			},
			{
				"role": "user",
				"content": "今天是星期几"
			},
			{
				"role": "assistant",
				"content": "今天是星期五。",
				"reasoning_content": "The user is asking ..."
			}
		],
		"settings": {
			"options": {
				"temperature": 0.5,
				"max_tokens": 100
			}
		}
	}`

	var body map[string]interface{}
	if err := json.Unmarshal([]byte(bodyJSON), &body); err != nil {
		t.Fatalf("Failed to parse body JSON: %v", err)
	}

	// 1. Delete a nested key inside a slice with bracket syntax: messages[].reasoning_content
	plugins.DeleteNestedPath(body, "messages[].reasoning_content")

	messages, ok := body["messages"].([]interface{})
	if !ok {
		t.Fatalf("Expected messages to be an array")
	}

	for _, m := range messages {
		msgMap := m.(map[string]interface{})
		if _, ok := msgMap["reasoning_content"]; ok {
			t.Errorf("Expected reasoning_content to be deleted from assistant message")
		}
	}

	// 2. Delete a nested key inside a slice with auto-fallback dot syntax: messages.content
	plugins.DeleteNestedPath(body, "messages.content")

	for _, m := range messages {
		msgMap := m.(map[string]interface{})
		if _, ok := msgMap["content"]; ok {
			t.Errorf("Expected content to be deleted from message")
		}
		// role should still be there
		if _, ok := msgMap["role"]; !ok {
			t.Errorf("Expected role to remain intact")
		}
	}

	// 3. Delete deep nested key: settings.options.max_tokens
	plugins.DeleteNestedPath(body, "settings.options.max_tokens")

	settings := body["settings"].(map[string]interface{})
	options := settings["options"].(map[string]interface{})
	if _, ok := options["max_tokens"]; ok {
		t.Errorf("Expected settings.options.max_tokens to be deleted")
	}
	if options["temperature"].(float64) != 0.5 {
		t.Errorf("Expected settings.options.temperature to remain 0.5, got %v", options["temperature"])
	}
}

func TestGeminiBuildTargetURL_Streaming(t *testing.T) {
	geminiPlugin := plugins.Get("gemini")

	// Case 1: JSON body with stream: true
	ctx1 := &plugins.Context{
		UpstreamURL:    "https://generativelanguage.googleapis.com/v1beta/models",
		ModelName:      "gemini-2.5-flash",
		RawRequestBody: []byte(`{"model":"gemini-2.5-flash","messages":[{"role":"user","content":"hi"}],"stream":true}`),
	}
	req1, _ := http.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(ctx1.RawRequestBody))
	req1.Header.Set("Content-Type", "application/json")
	ctx1.IsStream = plugins.IsStreamRequested(req1, ctx1.RawRequestBody, nil)

	targetURL1 := geminiPlugin.BuildTargetURL(plugins.EndpointChat, req1, ctx1)
	expected1 := "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
	if targetURL1 != expected1 {
		t.Errorf("Expected streaming URL %q, got %q", expected1, targetURL1)
	}

	// Case 2: JSON body with stream: false
	ctx2 := &plugins.Context{
		UpstreamURL:    "https://generativelanguage.googleapis.com/v1beta/models",
		ModelName:      "gemini-2.5-flash",
		RawRequestBody: []byte(`{"model":"gemini-2.5-flash","messages":[{"role":"user","content":"hi"}],"stream":false}`),
	}
	req2, _ := http.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(ctx2.RawRequestBody))
	req2.Header.Set("Content-Type", "application/json")
	ctx2.IsStream = plugins.IsStreamRequested(req2, ctx2.RawRequestBody, nil)

	targetURL2 := geminiPlugin.BuildTargetURL(plugins.EndpointChat, req2, ctx2)
	expected2 := "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
	if targetURL2 != expected2 {
		t.Errorf("Expected non-streaming URL %q, got %q", expected2, targetURL2)
	}

	// Case 3: JSON body with stream: "true" (string)
	ctx3 := &plugins.Context{
		UpstreamURL:    "https://generativelanguage.googleapis.com/v1beta/models",
		ModelName:      "gemini-2.5-flash",
		RawRequestBody: []byte(`{"model":"gemini-2.5-flash","messages":[{"role":"user","content":"hi"}],"stream":"true"}`),
	}
	req3, _ := http.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(ctx3.RawRequestBody))
	req3.Header.Set("Content-Type", "application/json")
	ctx3.IsStream = plugins.IsStreamRequested(req3, ctx3.RawRequestBody, nil)

	targetURL3 := geminiPlugin.BuildTargetURL(plugins.EndpointChat, req3, ctx3)
	if targetURL3 != expected1 {
		t.Errorf("Expected streaming URL %q for string stream, got %q", expected1, targetURL3)
	}

	// Case 4: Query parameter stream=1
	ctx4 := &plugins.Context{
		UpstreamURL: "https://generativelanguage.googleapis.com/v1beta/models",
		ModelName:   "gemini-2.5-flash",
	}
	req4, _ := http.NewRequest("POST", "/v1/chat/completions?stream=1", nil)
	ctx4.IsStream = plugins.IsStreamRequested(req4, nil, nil)

	targetURL4 := geminiPlugin.BuildTargetURL(plugins.EndpointChat, req4, ctx4)
	if targetURL4 != expected1 {
		t.Errorf("Expected streaming URL %q for query parameter stream=1, got %q", expected1, targetURL4)
	}
}

func TestBuildOpenAIErrorBody(t *testing.T) {
	gemini429 := []byte(`{"error":{"code":429,"message":"You exceeded your current quota, please check your plan and billing details.","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaMetric":"generativelanguage.googleapis.com/generate_content_free_tier_requests"}]},{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"12s"}]}}`)
	hdr := http.Header{}
	hdr.Set("Retry-After", "12")
	out := plugins.BuildOpenAIErrorBody(429, hdr, gemini429)
	var parsed map[string]interface{}
	if err := json.Unmarshal(out, &parsed); err != nil {
		t.Fatalf("error body is not valid JSON: %v", err)
	}
	errObj, ok := parsed["error"].(map[string]interface{})
	if !ok {
		t.Fatalf("expected top-level error object, got %v", parsed)
	}
	if errObj["type"] != "rate_limit_error" {
		t.Errorf("expected type rate_limit_error, got %v", errObj["type"])
	}
	if errObj["code"].(float64) != 429 {
		t.Errorf("expected code 429, got %v", errObj["code"])
	}
	msg, _ := errObj["message"].(string)
	if !strings.Contains(msg, "quota") || !strings.Contains(msg, "12") {
		t.Errorf("expected message to retain quota + retry details, got %q", msg)
	}
	if errObj["retry_after"] != "12" {
		t.Errorf("expected retry_after 12, got %v", errObj["retry_after"])
	}
	if errObj["upstream_status"] != "RESOURCE_EXHAUSTED" {
		t.Errorf("expected upstream_status preserved, got %v", errObj["upstream_status"])
	}
	if _, ok := errObj["upstream_details"]; !ok {
		t.Errorf("expected upstream_details preserved, got %v", errObj)
	}
	if _, hasUsage := parsed["usage"]; hasUsage {
		t.Errorf("error body must not contain usage, got %v", parsed["usage"])
	}

	openai429 := []byte(`{"error":{"message":"Rate limit reached","type":"rate_limit_error","code":"rate_limit_exceeded"}}`)
	out2 := plugins.BuildOpenAIErrorBody(429, nil, openai429)
	var parsed2 map[string]interface{}
	if err := json.Unmarshal(out2, &parsed2); err != nil {
		t.Fatalf("openai error body invalid: %v", err)
	}
	e2 := parsed2["error"].(map[string]interface{})
	if e2["message"] != "Rate limit reached" || e2["type"] != "rate_limit_error" {
		t.Errorf("openai error not preserved: %v", e2)
	}

	out3 := plugins.BuildOpenAIErrorBody(503, nil, []byte("upstream overloaded"))
	var parsed3 map[string]interface{}
	if err := json.Unmarshal(out3, &parsed3); err != nil {
		t.Fatalf("fallback error body invalid: %v", err)
	}
	e3 := parsed3["error"].(map[string]interface{})
	if !strings.Contains(e3["message"].(string), "overloaded") {
		t.Errorf("expected raw message preserved, got %v", e3["message"])
	}
	if _, hasUsage := parsed3["usage"]; hasUsage {
		t.Errorf("error body must not contain usage")
	}
}

func TestRetry429AndExhaustion(t *testing.T) {
	var callLog []string
	var mu sync.Mutex

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth := r.Header.Get("Authorization")
		key := strings.TrimPrefix(auth, "Bearer ")
		mu.Lock()
		callLog = append(callLog, key)
		mu.Unlock()

		if key == "key-1" {
			w.Header().Set("Retry-After", "10")
			w.WriteHeader(http.StatusTooManyRequests)
			w.Write([]byte(`{"error":{"message":"key 1 rate limit reached"}}`))
			return
		}
		if key == "key-2" {
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(`{"id":"chatcmpl-123","choices":[]}`))
			return
		}
		if strings.HasPrefix(key, "fail-") {
			w.Header().Set("Retry-After", "60")
			w.WriteHeader(http.StatusTooManyRequests)
			w.Write([]byte(`{"error":{"message":"fail key rate limit reached"}}`))
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer ts.Close()

	// Subtest 1: Key 1 fails with 429, retry 1 uses key 2 and succeeds.
	// Key 1 is frozen for 1 minute, key 2 is not frozen.
	cfg := &Config{
		Clients: ClientsConfig{
			RateLimit: 100,
			Auth: []ClientAuth{
				{Name: "client1", Key: "client-key"},
			},
		},
		Models: []ModelConfig{
			{
				Name: "retry-model",
				Providers: []ModelProviderConfig{
					{
						Name:     "prov-1",
						Upstream: ts.URL,
						Model:    "upstream-model",
					},
				},
			},
		},
		Providers: []ProviderConf{
			{
				Name:     "prov-1",
				AuthKeys: []string{"key-1", "key-2"},
			},
		},
	}

	sm := NewStateManager()
	router := NewRouter(cfg, sm)
	proxyMgr := NewProxyManager()

	w := httptest.NewRecorder()
	reqBody := []byte(`{"model":"retry-model","messages":[{"role":"user","content":"hello"}]}`)
	req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(reqBody))
	req.Header.Set("Authorization", "Bearer client-key")
	req.Header.Set("Content-Type", "application/json")

	bodyMod := func(rawBody []byte, route *SelectedRoute, r *http.Request) ([]byte, string, error) {
		return rawBody, "application/json", nil
	}

	route, resp, _, _, ok := executeUpstreamRequest(plugins.EndpointChat, w, req, cfg, sm, router, proxyMgr, bodyMod)
	if !ok {
		t.Fatalf("expected ok=true")
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 OK after retry, got %d", resp.StatusCode)
	}
	if route.AuthKey != "key-2" {
		t.Errorf("expected route.AuthKey to be key-2, got %s", route.AuthKey)
	}
	if !sm.IsUpstreamLocked("key-1") {
		t.Errorf("key-1 should be locked for 1 min after 429")
	}
	if sm.IsUpstreamLocked("key-2") {
		t.Errorf("key-2 should not be locked")
	}

	mu.Lock()
	if len(callLog) != 2 || callLog[0] != "key-1" || callLog[1] != "key-2" {
		t.Errorf("unexpected call log: %v", callLog)
	}
	callLog = nil
	mu.Unlock()

	// Subtest 2: Key exhaustion during retry fallback to last failed 429 response
	// prov-fail has only 2 keys, both fail with 429
	cfgFail := &Config{
		Clients: ClientsConfig{
			RateLimit: 100,
			Auth: []ClientAuth{
				{Name: "client1", Key: "client-key"},
			},
		},
		Models: []ModelConfig{
			{
				Name: "fail-model",
				Providers: []ModelProviderConfig{
					{
						Name:     "prov-fail",
						Upstream: ts.URL,
						Model:    "fail-model",
					},
				},
			},
		},
		Providers: []ProviderConf{
			{
				Name:     "prov-fail",
				AuthKeys: []string{"fail-1", "fail-2"},
			},
		},
	}

	smFail := NewStateManager()
	routerFail := NewRouter(cfgFail, smFail)
	wFail := httptest.NewRecorder()
	reqBodyFail := []byte(`{"model":"fail-model","messages":[{"role":"user","content":"hello"}]}`)
	reqFail := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(reqBodyFail))
	reqFail.Header.Set("Authorization", "Bearer client-key")
	reqFail.Header.Set("Content-Type", "application/json")

	routeFail, respFail, _, _, okFail := executeUpstreamRequest(plugins.EndpointChat, wFail, reqFail, cfgFail, smFail, routerFail, proxyMgr, bodyMod)
	if !okFail {
		t.Fatalf("expected okFail=true with last failed upstream response")
	}
	defer respFail.Body.Close()

	if respFail.StatusCode != http.StatusTooManyRequests {
		t.Errorf("expected 429 status code from exhausted retries, got %d", respFail.StatusCode)
	}
	if respFail.Header.Get("Retry-After") != "60" {
		t.Errorf("expected Retry-After header 60 preserved, got %q", respFail.Header.Get("Retry-After"))
	}
	bodyFail, _ := io.ReadAll(respFail.Body)
	if !strings.Contains(string(bodyFail), "fail key rate limit reached") {
		t.Errorf("expected upstream error body preserved, got %s", string(bodyFail))
	}
	if routeFail.AuthKey != "fail-2" {
		t.Errorf("expected last failed route to be fail-2, got %s", routeFail.AuthKey)
	}

	// Subtest 3: Max 4 retries (total 5 attempts) when more keys are available
	cfg5 := &Config{
		Clients: ClientsConfig{
			RateLimit: 100,
			Auth: []ClientAuth{
				{Name: "client1", Key: "client-key"},
			},
		},
		Models: []ModelConfig{
			{
				Name: "five-retries-model",
				Providers: []ModelProviderConfig{
					{
						Name:     "prov-five",
						Upstream: ts.URL,
						Model:    "five-model",
					},
				},
			},
		},
		Providers: []ProviderConf{
			{
				Name:     "prov-five",
				AuthKeys: []string{"fail-a", "fail-b", "fail-c", "fail-d", "fail-e", "fail-f"},
			},
		},
	}

	sm5 := NewStateManager()
	router5 := NewRouter(cfg5, sm5)
	w5 := httptest.NewRecorder()
	reqBody5 := []byte(`{"model":"five-retries-model","messages":[{"role":"user","content":"hello"}]}`)
	req5 := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader(reqBody5))
	req5.Header.Set("Authorization", "Bearer client-key")
	req5.Header.Set("Content-Type", "application/json")

	mu.Lock()
	callLog = nil
	mu.Unlock()

	_, resp5, _, _, _ := executeUpstreamRequest(plugins.EndpointChat, w5, req5, cfg5, sm5, router5, proxyMgr, bodyMod)
	if resp5 != nil {
		resp5.Body.Close()
	}

	mu.Lock()
	defer mu.Unlock()
	// Exactly 5 attempts (attempt 0 + 4 retries)
	if len(callLog) != 5 {
		t.Errorf("expected exactly 5 attempts (1 initial + 4 retries), got %d: %v", len(callLog), callLog)
	}
}

func TestGeminiGroundingAnnotations_JSON(t *testing.T) {
	geminiRespJSON := `{
		"candidates": [
			{
				"content": {
					"parts": [
						{"text": "According to Google Search, today's weather is sunny."}
					],
					"role": "model"
				},
				"finishReason": "STOP",
				"index": 0,
				"groundingMetadata": {
					"webSearchQueries": ["today weather"],
					"groundingChunks": [
						{
							"web": {
								"uri": "https://weather.com/today",
								"title": "Weather Today"
							}
						},
						{
							"web": {
								"uri": "https://unused-search.com",
								"title": "Unused Source"
							}
						}
					],
					"groundingSupports": [
						{
							"groundingChunkIndices": [0],
							"segment": {
								"startIndex": 0,
								"endIndex": 53,
								"text": "According to Google Search, today's weather is sunny."
							}
						}
					]
				}
			}
		],
		"usageMetadata": {
			"promptTokenCount": 10,
			"candidatesTokenCount": 20,
			"totalTokenCount": 30
		}
	}`

	out, err := plugins.ProcessGeminiJSONResponse([]byte(geminiRespJSON), "gemini-2.5-flash")
	if err != nil {
		t.Fatalf("ProcessGeminiJSONResponse failed: %v", err)
	}

	var parsed map[string]interface{}
	if err := json.Unmarshal(out, &parsed); err != nil {
		t.Fatalf("failed to unmarshal OpenAI response: %v", err)
	}

	choices, ok := parsed["choices"].([]interface{})
	if !ok || len(choices) == 0 {
		t.Fatalf("choices missing or empty")
	}

	c0 := choices[0].(map[string]interface{})
	msg := c0["message"].(map[string]interface{})
	if msg["content"] != "According to Google Search, today's weather is sunny." {
		t.Errorf("content was modified, got: %v", msg["content"])
	}

	annos, ok := msg["annotations"].([]interface{})
	if !ok {
		t.Fatalf("annotations missing from message: %v", msg)
	}

	// Strictly only 1 annotation (for the supported chunk 0), unused chunk 1 must not be generated
	if len(annos) != 1 {
		t.Fatalf("expected exactly 1 annotation, got %d: %v", len(annos), annos)
	}

	anno0 := annos[0].(map[string]interface{})
	if anno0["type"] != "url_citation" {
		t.Errorf("expected type 'url_citation', got %v", anno0["type"])
	}

	citation, ok := anno0["url_citation"].(map[string]interface{})
	if !ok {
		t.Fatalf("url_citation missing in annotation: %v", anno0)
	}

	if citation["title"] != "Weather Today" {
		t.Errorf("expected title 'Weather Today', got %v", citation["title"])
	}
	if citation["url"] != "https://weather.com/today" {
		t.Errorf("expected url 'https://weather.com/today', got %v", citation["url"])
	}
	if citation["start_index"] != float64(0) {
		t.Errorf("expected start_index 0, got %v", citation["start_index"])
	}
	if citation["end_index"] != float64(53) {
		t.Errorf("expected end_index 53, got %v", citation["end_index"])
	}
}

func TestGeminiGroundingAnnotations_Stream(t *testing.T) {
	geminiChunkJSON := `data: {"candidates":[{"content":{"parts":[{"text":"Done."}]},"finishReason":"STOP","index":0,"groundingMetadata":{"groundingChunks":[{"web":{"title":"Search Page","uri":"https://example.com/search"}}],"groundingSupports":[{"groundingChunkIndices":[0],"segment":{"startIndex":0,"endIndex":5}}]}}]}`

	out := plugins.ProcessGeminiSSELine([]byte(geminiChunkJSON), "chatcmpl-test", 12345678, "gemini-2.5-flash")
	if len(out) == 0 {
		t.Fatalf("expected non-empty output")
	}

	trimmed := bytes.TrimSpace(out)
	if !bytes.HasPrefix(trimmed, []byte("data: ")) {
		t.Fatalf("expected data: prefix, got: %s", string(out))
	}

	payload := bytes.TrimPrefix(trimmed, []byte("data: "))
	var chunk map[string]interface{}
	if err := json.Unmarshal(payload, &chunk); err != nil {
		t.Fatalf("failed to unmarshal stream chunk: %v", err)
	}

	choices, ok := chunk["choices"].([]interface{})
	if !ok || len(choices) == 0 {
		t.Fatalf("choices missing or empty in chunk: %v", chunk)
	}

	c0 := choices[0].(map[string]interface{})
	delta, ok := c0["delta"].(map[string]interface{})
	if !ok {
		t.Fatalf("delta missing in choice: %v", c0)
	}

	if delta["content"] != "Done." {
		t.Errorf("expected delta content 'Done.', got: %v", delta["content"])
	}

	annos, ok := delta["annotations"].([]interface{})
	if !ok || len(annos) != 1 {
		t.Fatalf("expected 1 delta annotation, got: %v", delta["annotations"])
	}

	anno0 := annos[0].(map[string]interface{})
	if anno0["type"] != "url_citation" {
		t.Errorf("expected type 'url_citation', got %v", anno0["type"])
	}

	citation, ok := anno0["url_citation"].(map[string]interface{})
	if !ok {
		t.Fatalf("url_citation missing in annotation: %v", anno0)
	}

	if citation["title"] != "Search Page" {
		t.Errorf("expected title 'Search Page', got %v", citation["title"])
	}
	if citation["url"] != "https://example.com/search" {
		t.Errorf("expected url 'https://example.com/search', got %v", citation["url"])
	}
	if citation["start_index"] != float64(0) {
		t.Errorf("expected start_index 0, got %v", citation["start_index"])
	}
	if citation["end_index"] != float64(5) {
		t.Errorf("expected end_index 5, got %v", citation["end_index"])
	}
}

// 22. Test CleanGeminiSchema handling of const, enum, unsupported keywords, and responseSchema
func TestCleanGeminiSchema_ConstAndUnsupportedFields(t *testing.T) {
	// A. Test direct CleanGeminiSchema
	schemaInput := map[string]interface{}{
		"$schema":              "http://json-schema.org/draft-07/schema#",
		"additionalProperties": false,
		"exclusiveMinimum":     0,
		"exclusiveMaximum":     100,
		"type":                 "object",
		"properties": map[string]interface{}{
			"mode": map[string]interface{}{
				"const": "base64",
				"type":  "string",
			},
			"count": map[string]interface{}{
				"const": 10,
			},
			"active": map[string]interface{}{
				"const": true,
			},
			"tags": map[string]interface{}{
				"type": "array",
				"items": map[string]interface{}{
					"enum": []interface{}{1, "prod", true},
				},
			},
			"unionField": map[string]interface{}{
				"oneOf": []interface{}{
					map[string]interface{}{"type": "string"},
					map[string]interface{}{"type": "number"},
				},
			},
			"withExamples": map[string]interface{}{
				"type":     "string",
				"examples": []interface{}{"ex1", "ex2"},
			},
			"withBothExample": map[string]interface{}{
				"type":     "string",
				"example":  "existing_ex",
				"examples": []interface{}{"new_ex1", "new_ex2"},
			},
			"withEmptyExamples": map[string]interface{}{
				"type":     "string",
				"examples": []interface{}{},
			},
			"withScalarExample": map[string]interface{}{
				"type":     "string",
				"examples": "scalar_example",
			},
			"withComment": map[string]interface{}{
				"type":     "string",
				"$comment": "internal note",
			},
		},
	}

	cleaned := plugins.CleanGeminiSchema(schemaInput).(map[string]interface{})

	// Check top-level filtering
	for _, illegal := range []string{"$schema", "additionalProperties", "exclusiveMinimum", "exclusiveMaximum"} {
		if _, ok := cleaned[illegal]; ok {
			t.Errorf("Expected %s to be stripped from top level", illegal)
		}
	}
	if cleaned["type"] != "OBJECT" {
		t.Errorf("Expected top-level type 'OBJECT', got %v", cleaned["type"])
	}

	props := cleaned["properties"].(map[string]interface{})

	// Check "mode" (const: "base64" -> enum: ["base64"], no const)
	modeProp := props["mode"].(map[string]interface{})
	if _, ok := modeProp["const"]; ok {
		t.Errorf("Expected const to be removed from mode property")
	}
	if modeProp["type"] != "STRING" {
		t.Errorf("Expected type 'STRING', got %v", modeProp["type"])
	}
	modeEnum, ok := modeProp["enum"].([]interface{})
	if !ok || len(modeEnum) != 1 || modeEnum[0] != "base64" {
		t.Errorf("Expected enum [\"base64\"], got %v", modeProp["enum"])
	}

	// Check "count" (const: 10, no type -> type: NUMBER, enum: ["10"])
	countProp := props["count"].(map[string]interface{})
	if _, ok := countProp["const"]; ok {
		t.Errorf("Expected const to be removed from count property")
	}
	if countProp["type"] != "NUMBER" {
		t.Errorf("Expected inferred type 'NUMBER', got %v", countProp["type"])
	}
	countEnum, ok := countProp["enum"].([]interface{})
	if !ok || len(countEnum) != 1 || countEnum[0] != "10" {
		t.Errorf("Expected enum [\"10\"], got %v", countProp["enum"])
	}

	// Check "active" (const: true, no type -> type: BOOLEAN, enum: ["true"])
	activeProp := props["active"].(map[string]interface{})
	if activeProp["type"] != "BOOLEAN" {
		t.Errorf("Expected inferred type 'BOOLEAN', got %v", activeProp["type"])
	}
	activeEnum, ok := activeProp["enum"].([]interface{})
	if !ok || len(activeEnum) != 1 || activeEnum[0] != "true" {
		t.Errorf("Expected enum [\"true\"], got %v", activeProp["enum"])
	}

	// Check "tags.items.enum" normalization
	tagsItems := props["tags"].(map[string]interface{})["items"].(map[string]interface{})
	tagEnum := tagsItems["enum"].([]interface{})
	if len(tagEnum) != 3 || tagEnum[0] != "1" || tagEnum[1] != "prod" || tagEnum[2] != "true" {
		t.Errorf("Expected normalized string enum [\"1\", \"prod\", \"true\"], got %v", tagEnum)
	}

	// Check oneOf converted to anyOf
	unionField := props["unionField"].(map[string]interface{})
	if _, ok := unionField["oneOf"]; ok {
		t.Errorf("Expected oneOf to be converted to anyOf")
	}
	anyOfList, ok := unionField["anyOf"].([]interface{})
	if !ok || len(anyOfList) != 2 {
		t.Errorf("Expected anyOf with 2 elements, got %v", unionField["anyOf"])
	}

	// Check "withExamples": examples: ["ex1", "ex2"] -> example: "ex1", no examples
	withEx := props["withExamples"].(map[string]interface{})
	if _, ok := withEx["examples"]; ok {
		t.Errorf("Expected examples to be stripped from withExamples")
	}
	if withEx["example"] != "ex1" {
		t.Errorf("Expected example 'ex1', got %v", withEx["example"])
	}

	// Check "withBothExample": existing example preserved, examples stripped
	withBoth := props["withBothExample"].(map[string]interface{})
	if _, ok := withBoth["examples"]; ok {
		t.Errorf("Expected examples to be stripped from withBothExample")
	}
	if withBoth["example"] != "existing_ex" {
		t.Errorf("Expected preserved example 'existing_ex', got %v", withBoth["example"])
	}

	// Check "withEmptyExamples": examples stripped, no example added
	withEmpty := props["withEmptyExamples"].(map[string]interface{})
	if _, ok := withEmpty["examples"]; ok {
		t.Errorf("Expected examples to be stripped from withEmptyExamples")
	}
	if _, ok := withEmpty["example"]; ok {
		t.Errorf("Expected no example field for withEmptyExamples")
	}

	// Check "withScalarExample": scalar example preserved as example
	withScalar := props["withScalarExample"].(map[string]interface{})
	if _, ok := withScalar["examples"]; ok {
		t.Errorf("Expected examples to be stripped from withScalarExample")
	}
	if withScalar["example"] != "scalar_example" {
		t.Errorf("Expected example 'scalar_example', got %v", withScalar["example"])
	}

	// Check "withComment": $comment stripped
	withComment := props["withComment"].(map[string]interface{})
	if _, ok := withComment["$comment"]; ok {
		t.Errorf("Expected $comment to be stripped from withComment")
	}

	// B. Test real-world "create_skill" request with TransformRequestToGemini
	route := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Name:    "gemini-provider",
			Model:   "gemini-2.5-flash",
			ApiType: "gemini",
		},
	}
	reqJSON := `{
		"model": "gemini-2.5-flash",
		"messages": [{"role": "user", "content": "Create skill"}],
		"tools": [
			{
				"type": "function",
				"function": {
					"name": "create_skill",
					"description": "Create a private workspace skill with SKILL.md and optional UTF-8 supporting files. No terminal is needed.",
					"parameters": {
						"type": "object",
						"properties": {
							"commit_message": {
								"type": "string",
								"description": "Optional description of this save."
							},
							"content": {
								"type": "string",
								"description": "Complete SKILL.md text, including name and description frontmatter."
							},
							"files": {
								"type": "array",
								"description": "Optional supporting files, each with path and content. UTF-8 text only.",
								"items": {
									"type": "object",
									"additionalProperties": false,
									"properties": {
										"content": {
											"type": "string"
										},
										"encoding": {
											"const": "base64",
											"type": "string"
										},
										"path": {
											"type": "string"
										}
									},
									"required": [
										"path",
										"content"
									]
								}
							},
							"id": {
								"type": "string",
								"description": "Unique lowercase skill slug.",
								"examples": ["my-skill-slug"]
							},
							"name": {
								"type": "string",
								"description": "Display name."
							}
						},
						"required": [
							"id",
							"name",
							"content"
						]
					}
				}
			}
		],
		"response_format": {
			"type": "json_schema",
			"json_schema": {
				"name": "output_schema",
				"schema": {
					"type": "object",
					"additionalProperties": false,
					"properties": {
						"status": {
							"const": "ok",
							"type": "string",
							"examples": ["ok"]
						}
					}
				}
			}
		}
	}`

	transformed, err := plugins.TransformRequestToGemini([]byte(reqJSON), nil, buildPluginContext(route, nil, nil, nil))
	if err != nil {
		t.Fatalf("TransformRequestToGemini failed: %v", err)
	}

	var geminiReq map[string]interface{}
	if err := json.Unmarshal(transformed, &geminiReq); err != nil {
		t.Fatalf("Failed to parse transformed request: %v", err)
	}

	// Verify tools
	toolsList := geminiReq["tools"].([]interface{})
	decl := toolsList[0].(map[string]interface{})["functionDeclarations"].([]interface{})[0].(map[string]interface{})
	if decl["name"] != "create_skill" {
		t.Errorf("Expected function declaration name 'create_skill', got %v", decl["name"])
	}
	createSkillParams := decl["parameters"].(map[string]interface{})
	filesProp := createSkillParams["properties"].(map[string]interface{})["files"].(map[string]interface{})
	fileItems := filesProp["items"].(map[string]interface{})
	if _, ok := fileItems["additionalProperties"]; ok {
		t.Errorf("Expected items.additionalProperties to be cleaned")
	}
	encodingProp := fileItems["properties"].(map[string]interface{})["encoding"].(map[string]interface{})
	if _, ok := encodingProp["const"]; ok {
		t.Errorf("Expected encoding.const to be removed")
	}
	if encodingProp["type"] != "STRING" {
		t.Errorf("Expected encoding.type to be STRING, got %v", encodingProp["type"])
	}
	encEnum, ok := encodingProp["enum"].([]interface{})
	if !ok || len(encEnum) != 1 || encEnum[0] != "base64" {
		t.Errorf("Expected encoding.enum to be [\"base64\"], got %v", encodingProp["enum"])
	}

	// Verify id.examples -> id.example
	idProp := createSkillParams["properties"].(map[string]interface{})["id"].(map[string]interface{})
	if _, ok := idProp["examples"]; ok {
		t.Errorf("Expected id.examples to be removed")
	}
	if idProp["example"] != "my-skill-slug" {
		t.Errorf("Expected id.example 'my-skill-slug', got %v", idProp["example"])
	}

	// Verify response_format -> generationConfig.responseSchema
	genConfig := geminiReq["generationConfig"].(map[string]interface{})
	respSchema, ok := genConfig["responseSchema"].(map[string]interface{})
	if !ok {
		t.Fatalf("Expected responseSchema in generationConfig")
	}
	if _, ok := respSchema["additionalProperties"]; ok {
		t.Errorf("Expected additionalProperties stripped from responseSchema")
	}
	statusProp := respSchema["properties"].(map[string]interface{})["status"].(map[string]interface{})
	if _, ok := statusProp["const"]; ok {
		t.Errorf("Expected const stripped from responseSchema.properties.status")
	}
	statusEnum, ok := statusProp["enum"].([]interface{})
	if !ok || len(statusEnum) != 1 || statusEnum[0] != "ok" {
		t.Errorf("Expected status enum [\"ok\"], got %v", statusProp["enum"])
	}
	if _, ok := statusProp["examples"]; ok {
		t.Errorf("Expected status.examples to be stripped from responseSchema")
	}
	if statusProp["example"] != "ok" {
		t.Errorf("Expected status.example 'ok', got %v", statusProp["example"])
	}
}

// 23. Test reproduction of user error: tools[0].function_declarations[10].parameters.properties[0].value with examples
func TestGeminiTools_ExamplesConversion(t *testing.T) {
	route := &SelectedRoute{
		ModelProvider: &ModelProviderConfig{
			Name:    "gemini-provider",
			Model:   "gemini-2.5-flash",
			ApiType: "gemini",
		},
	}

	// Build 11 tool functions so index 10 has examples on properties[0]
	var tools []map[string]interface{}
	for i := 0; i < 11; i++ {
		fnName := fmt.Sprintf("tool_func_%d", i)
		propName := fmt.Sprintf("param_%d", i)
		tools = append(tools, map[string]interface{}{
			"type": "function",
			"function": map[string]interface{}{
				"name":        fnName,
				"description": fmt.Sprintf("Description for %s", fnName),
				"parameters": map[string]interface{}{
					"type": "object",
					"properties": map[string]interface{}{
						propName: map[string]interface{}{
							"type":        "string",
							"description": "A parameter",
							"examples":    []interface{}{fmt.Sprintf("sample_%d", i)},
						},
					},
					"required": []interface{}{propName},
				},
			},
		})
	}

	reqMap := map[string]interface{}{
		"model":    "gemini-2.5-flash",
		"messages": []interface{}{map[string]interface{}{"role": "user", "content": "Run tools"}},
		"tools":    tools,
	}

	reqBytes, err := json.Marshal(reqMap)
	if err != nil {
		t.Fatalf("Failed to marshal request: %v", err)
	}

	transformed, err := plugins.TransformRequestToGemini(reqBytes, nil, buildPluginContext(route, nil, nil, nil))
	if err != nil {
		t.Fatalf("TransformRequestToGemini failed: %v", err)
	}

	var geminiReq map[string]interface{}
	if err := json.Unmarshal(transformed, &geminiReq); err != nil {
		t.Fatalf("Failed to parse transformed request: %v", err)
	}

	toolsList, ok := geminiReq["tools"].([]interface{})
	if !ok || len(toolsList) == 0 {
		t.Fatalf("Expected tools in transformed request")
	}

	fnDecls, ok := toolsList[0].(map[string]interface{})["functionDeclarations"].([]interface{})
	if !ok || len(fnDecls) != 11 {
		t.Fatalf("Expected 11 functionDeclarations, got %d", len(fnDecls))
	}

	// Verify index 10 specifically (as in the error: tools[0].function_declarations[10].parameters.properties[0].value)
	decl10 := fnDecls[10].(map[string]interface{})
	if decl10["name"] != "tool_func_10" {
		t.Errorf("Expected name 'tool_func_10', got %v", decl10["name"])
	}
	params10 := decl10["parameters"].(map[string]interface{})
	props10 := params10["properties"].(map[string]interface{})
	val10 := props10["param_10"].(map[string]interface{})

	if _, ok := val10["examples"]; ok {
		t.Errorf("Unknown name 'examples' was NOT stripped from tools[0].functionDeclarations[10].parameters.properties.param_10")
	}
	if val10["example"] != "sample_10" {
		t.Errorf("Expected example 'sample_10', got %v", val10["example"])
	}
	if val10["type"] != "STRING" {
		t.Errorf("Expected type 'STRING', got %v", val10["type"])
	}

	// Also verify Gemini native tools format
	nativeToolsReq := map[string]interface{}{
		"model":    "gemini-2.5-flash",
		"messages": []interface{}{map[string]interface{}{"role": "user", "content": "Run native tools"}},
		"tools": []interface{}{
			map[string]interface{}{
				"functionDeclarations": []interface{}{
					map[string]interface{}{
						"name": "native_func",
						"parameters": map[string]interface{}{
							"type": "OBJECT",
							"properties": map[string]interface{}{
								"arg": map[string]interface{}{
									"type":     "STRING",
									"examples": []interface{}{"native_example"},
								},
							},
						},
					},
				},
			},
		},
	}
	nativeBytes, _ := json.Marshal(nativeToolsReq)
	transformedNative, err := plugins.TransformRequestToGemini(nativeBytes, nil, buildPluginContext(route, nil, nil, nil))
	if err != nil {
		t.Fatalf("TransformRequestToGemini failed for native tools: %v", err)
	}
	var geminiNativeReq map[string]interface{}
	_ = json.Unmarshal(transformedNative, &geminiNativeReq)
	nativeToolsList := geminiNativeReq["tools"].([]interface{})
	nativeDecls := nativeToolsList[0].(map[string]interface{})["functionDeclarations"].([]interface{})
	nativeArg := nativeDecls[0].(map[string]interface{})["parameters"].(map[string]interface{})["properties"].(map[string]interface{})["arg"].(map[string]interface{})
	if _, ok := nativeArg["examples"]; ok {
		t.Errorf("Expected examples stripped from native tools declaration")
	}
	if nativeArg["example"] != "native_example" {
		t.Errorf("Expected example 'native_example', got %v", nativeArg["example"])
	}
}

func TestRouter_ExcludeKeys(t *testing.T) {
	cfg := &Config{
		Models: []ModelConfig{
			{
				Name: "multi-model",
				Providers: []ModelProviderConfig{
					{
						Name:  "prov-1",
						Model: "upstream-1",
					},
					{
						Name:  "prov-2",
						Model: "upstream-2",
					},
				},
			},
		},
		Providers: []ProviderConf{
			{
				Name:     "prov-1",
				AuthKeys: []string{"key-1-a", "key-1-b", "   "},
			},
			{
				Name:     "prov-2",
				AuthKeys: []string{"key-2-a"},
			},
		},
	}

	sm := NewStateManager()
	router := NewRouter(cfg, sm)

	// Step 1: Normal route selection picks key-1-a from prov-1
	r1, err := router.SelectRoute("multi-model")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if r1.ModelProvider.Name != "prov-1" || r1.AuthKey != "key-1-a" {
		t.Errorf("expected prov-1 with key-1-a, got %s / %s", r1.ModelProvider.Name, r1.AuthKey)
	}

	// Step 2: Exclude key-1-a, should pick key-1-b from prov-1
	excluded := map[string]bool{"key-1-a": true}
	r2, err := router.SelectRoute("multi-model", excluded)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if r2.ModelProvider.Name != "prov-1" || r2.AuthKey != "key-1-b" {
		t.Errorf("expected prov-1 with key-1-b, got %s / %s", r2.ModelProvider.Name, r2.AuthKey)
	}

	// Step 3: Exclude both key-1-a and key-1-b. "   " is skipped because it's whitespace.
	// Prov-1 has no more available keys -> MUST fallback to prov-2 key-2-a!
	excluded["key-1-b"] = true
	r3, err := router.SelectRoute("multi-model", excluded)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if r3.ModelProvider.Name != "prov-2" || r3.AuthKey != "key-2-a" {
		t.Errorf("expected fallback to prov-2 with key-2-a, got %s / %s", r3.ModelProvider.Name, r3.AuthKey)
	}

	// Step 4: Exclude key-2-a as well -> all providers/keys exhausted
	excluded["key-2-a"] = true
	_, err = router.SelectRoute("multi-model", excluded)
	if err == nil {
		t.Fatalf("expected error when all keys are excluded")
	}
}

func TestRetryAcrossProviders(t *testing.T) {
	var callLog []string
	var mu sync.Mutex

	tsProv1 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth := r.Header.Get("Authorization")
		key := strings.TrimPrefix(auth, "Bearer ")
		mu.Lock()
		callLog = append(callLog, "prov1:"+key)
		mu.Unlock()

		if key == "p1-500" {
			w.WriteHeader(http.StatusInternalServerError)
			w.Write([]byte(`{"error":{"message":"internal error from prov1"}}`))
			return
		}
		if key == "p1-401" {
			w.WriteHeader(http.StatusUnauthorized)
			w.Write([]byte(`{"error":{"message":"unauthorized key"}}`))
			return
		}
		if key == "p1-403" {
			w.WriteHeader(http.StatusForbidden)
			w.Write([]byte(`{"error":{"message":"forbidden key"}}`))
			return
		}
		if key == "p1-429" {
			w.WriteHeader(http.StatusTooManyRequests)
			w.Write([]byte(`{"error":{"message":"rate limited"}}`))
			return
		}
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"id":"chatcmpl-prov1","choices":[]}`))
	}))
	defer tsProv1.Close()

	tsProv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth := r.Header.Get("Authorization")
		key := strings.TrimPrefix(auth, "Bearer ")
		mu.Lock()
		callLog = append(callLog, "prov2:"+key)
		mu.Unlock()

		if key == "p2-fail" {
			w.WriteHeader(http.StatusInternalServerError)
			w.Write([]byte(`{"error":{"message":"prov2 failed"}}`))
			return
		}
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"id":"chatcmpl-prov2","choices":[]}`))
	}))
	defer tsProv2.Close()

	bodyMod := func(rawBody []byte, route *SelectedRoute, r *http.Request) ([]byte, string, error) {
		return rawBody, "application/json", nil
	}

	// Subtest 1: Prov1 returns 500 on its only key. It should fallback to Prov2 and succeed.
	t.Run("FallbackOn500", func(t *testing.T) {
		mu.Lock()
		callLog = nil
		mu.Unlock()

		cfg := &Config{
			Clients: ClientsConfig{
				RateLimit: 100,
				Auth: []ClientAuth{{Name: "c1", Key: "client-key"}},
			},
			Models: []ModelConfig{
				{
					Name: "m-500",
					Providers: []ModelProviderConfig{
						{Name: "p1", Upstream: tsProv1.URL, Model: "m1"},
						{Name: "p2", Upstream: tsProv2.URL, Model: "m2"},
					},
				},
			},
			Providers: []ProviderConf{
				{Name: "p1", AuthKeys: []string{"p1-500"}},
				{Name: "p2", AuthKeys: []string{"p2-ok"}},
			},
		}

		sm := NewStateManager()
		router := NewRouter(cfg, sm)
		proxyMgr := NewProxyManager()

		w := httptest.NewRecorder()
		req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader([]byte(`{"model":"m-500"}`)))
		req.Header.Set("Authorization", "Bearer client-key")
		req.Header.Set("Content-Type", "application/json")

		route, resp, _, _, ok := executeUpstreamRequest(plugins.EndpointChat, w, req, cfg, sm, router, proxyMgr, bodyMod)
		if !ok {
			t.Fatalf("expected ok=true")
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			t.Errorf("expected 200 OK after fallback, got %d", resp.StatusCode)
		}
		if route.ModelProvider.Name != "p2" || route.AuthKey != "p2-ok" {
			t.Errorf("expected fallback to p2/p2-ok, got %s/%s", route.ModelProvider.Name, route.AuthKey)
		}

		mu.Lock()
		defer mu.Unlock()
		if len(callLog) != 2 || callLog[0] != "prov1:p1-500" || callLog[1] != "prov2:p2-ok" {
			t.Errorf("unexpected callLog: %v", callLog)
		}
	})

	// Subtest 2: Prov1 returns 401, Prov2 returns 403, Prov3 returns 200.
	t.Run("FallbackOn401And403", func(t *testing.T) {
		mu.Lock()
		callLog = nil
		mu.Unlock()

		tsProv3 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			auth := r.Header.Get("Authorization")
			key := strings.TrimPrefix(auth, "Bearer ")
			mu.Lock()
			callLog = append(callLog, "prov3:"+key)
			mu.Unlock()
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(`{"id":"chatcmpl-prov3"}`))
		}))
		defer tsProv3.Close()

		cfg := &Config{
			Clients: ClientsConfig{
				RateLimit: 100,
				Auth: []ClientAuth{{Name: "c1", Key: "client-key"}},
			},
			Models: []ModelConfig{
				{
					Name: "m-auth",
					Providers: []ModelProviderConfig{
						{Name: "p1", Upstream: tsProv1.URL, Model: "m1"},
						{Name: "p2", Upstream: tsProv1.URL, Model: "m2"},
						{Name: "p3", Upstream: tsProv3.URL, Model: "m3"},
					},
				},
			},
			Providers: []ProviderConf{
				{Name: "p1", AuthKeys: []string{"p1-401"}},
				{Name: "p2", AuthKeys: []string{"p1-403"}},
				{Name: "p3", AuthKeys: []string{"p3-ok"}},
			},
		}

		sm := NewStateManager()
		router := NewRouter(cfg, sm)
		proxyMgr := NewProxyManager()

		w := httptest.NewRecorder()
		req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader([]byte(`{"model":"m-auth"}`)))
		req.Header.Set("Authorization", "Bearer client-key")
		req.Header.Set("Content-Type", "application/json")

		route, resp, _, _, ok := executeUpstreamRequest(plugins.EndpointChat, w, req, cfg, sm, router, proxyMgr, bodyMod)
		if !ok {
			t.Fatalf("expected ok=true")
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			t.Errorf("expected 200 OK after fallback, got %d", resp.StatusCode)
		}
		if route.ModelProvider.Name != "p3" {
			t.Errorf("expected fallback to p3, got %s", route.ModelProvider.Name)
		}

		mu.Lock()
		defer mu.Unlock()
		if len(callLog) != 3 || callLog[0] != "prov1:p1-401" || callLog[1] != "prov1:p1-403" || callLog[2] != "prov3:p3-ok" {
			t.Errorf("unexpected callLog: %v", callLog)
		}
	})

	// Subtest 3: Network error on Prov1 (connection refused / closed port). Should fallback to Prov2.
	t.Run("FallbackOnNetworkError", func(t *testing.T) {
		mu.Lock()
		callLog = nil
		mu.Unlock()

		cfg := &Config{
			Clients: ClientsConfig{
				RateLimit: 100,
				Auth: []ClientAuth{{Name: "c1", Key: "client-key"}},
			},
			Models: []ModelConfig{
				{
					Name: "m-net",
					Providers: []ModelProviderConfig{
						{Name: "p1-dead", Upstream: "http://127.0.0.1:1", Model: "m1"}, // invalid / unreachable port
						{Name: "p2", Upstream: tsProv2.URL, Model: "m2"},
					},
				},
			},
			Providers: []ProviderConf{
				{Name: "p1-dead", AuthKeys: []string{"dead-key"}},
				{Name: "p2", AuthKeys: []string{"p2-ok"}},
			},
		}

		sm := NewStateManager()
		router := NewRouter(cfg, sm)
		proxyMgr := NewProxyManager()

		w := httptest.NewRecorder()
		req := httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewReader([]byte(`{"model":"m-net"}`)))
		req.Header.Set("Authorization", "Bearer client-key")
		req.Header.Set("Content-Type", "application/json")

		route, resp, _, _, ok := executeUpstreamRequest(plugins.EndpointChat, w, req, cfg, sm, router, proxyMgr, bodyMod)
		if !ok {
			t.Fatalf("expected ok=true")
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			t.Errorf("expected 200 OK after network fallback, got %d", resp.StatusCode)
		}
		if route.ModelProvider.Name != "p2" || route.AuthKey != "p2-ok" {
			t.Errorf("expected fallback to p2, got %s / %s", route.ModelProvider.Name, route.AuthKey)
		}

		mu.Lock()
		defer mu.Unlock()
		if len(callLog) != 1 || callLog[0] != "prov2:p2-ok" {
			t.Errorf("unexpected callLog: %v", callLog)
		}
	})
}

func TestModelsV1AndV2Filtering(t *testing.T) {
	cfg := &Config{
		Models: []ModelConfig{
			{
				Name: "chat-only-model",
				Providers: []ModelProviderConfig{
					{Name: "p-openai", ApiType: "openai"},
				},
			},
			{
				Name: "gemini-only-model",
				Providers: []ModelProviderConfig{
					{Name: "p-gemini", ApiType: "gemini"},
				},
			},
			{
				Name: "responses-only-model",
				Providers: []ModelProviderConfig{
					{Name: "p-resp", ApiType: "responses"},
				},
			},
			{
				Name: "responses-case-model",
				Providers: []ModelProviderConfig{
					{Name: "p-resp2", ApiType: " Responses "},
				},
			},
			{
				Name: "mixed-model",
				Providers: []ModelProviderConfig{
					{Name: "p-openai", ApiType: "openai"},
					{Name: "p-resp", ApiType: "responses"},
				},
			},
		},
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", handleModels(cfg, false))
	mux.HandleFunc("/v2/models", handleModels(cfg, true))

	extractIDs := func(path string) map[string]bool {
		req := httptest.NewRequest(http.MethodGet, path, nil)
		w := httptest.NewRecorder()
		mux.ServeHTTP(w, req)
		if w.Code != http.StatusOK {
			t.Fatalf("GET %s expected 200, got %d", path, w.Code)
		}
		var list struct {
			Object string `json:"object"`
			Data   []struct {
				ID string `json:"id"`
			} `json:"data"`
		}
		if err := json.Unmarshal(w.Body.Bytes(), &list); err != nil {
			t.Fatalf("GET %s invalid JSON: %v", path, err)
		}
		ids := make(map[string]bool)
		for _, item := range list.Data {
			ids[item.ID] = true
		}
		return ids
	}

	v1IDs := extractIDs("/v1/models")
	if !v1IDs["chat-only-model"] || !v1IDs["gemini-only-model"] || !v1IDs["mixed-model"] {
		t.Errorf("expected chat-only-model, gemini-only-model, mixed-model in /v1/models, got %v", v1IDs)
	}
	if v1IDs["responses-only-model"] || v1IDs["responses-case-model"] {
		t.Errorf("did not expect responses-only models in /v1/models, got %v", v1IDs)
	}

	v2IDs := extractIDs("/v2/models")
	if !v2IDs["responses-only-model"] || !v2IDs["responses-case-model"] || !v2IDs["mixed-model"] {
		t.Errorf("expected responses models in /v2/models, got %v", v2IDs)
	}
	if v2IDs["chat-only-model"] || v2IDs["gemini-only-model"] {
		t.Errorf("did not expect non-responses models in /v2/models, got %v", v2IDs)
	}
}

func TestResponsesAPI_EndpointIsolationAndApiTypeCheck(t *testing.T) {
	chatCalled := false
	tsChat := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		chatCalled = true
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","choices":[]}`))
	}))
	defer tsChat.Close()

	respCalled := false
	tsResp := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		respCalled = true
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"id":"resp_1","object":"response","status":"completed"}`))
	}))
	defer tsResp.Close()

	cfg := &Config{
		Clients: ClientsConfig{
			RateLimit: 100,
			Auth:      []ClientAuth{{Name: "c1", Key: "client-key"}},
		},
		Models: []ModelConfig{
			{
				Name: "chat-model",
				Providers: []ModelProviderConfig{
					{Name: "p-chat", Upstream: tsChat.URL, Model: "gpt-4o", ApiType: "openai"},
				},
			},
			{
				Name: "resp-model",
				Providers: []ModelProviderConfig{
					{Name: "p-resp", Upstream: tsResp.URL, Model: "gpt-5", ApiType: "responses"},
				},
			},
			{
				Name: "mixed-model",
				Providers: []ModelProviderConfig{
					{Name: "p-chat", Upstream: tsChat.URL, Model: "gpt-4o", ApiType: "openai"},
					{Name: "p-resp", Upstream: tsResp.URL, Model: "gpt-5-resp", ApiType: "responses"},
				},
			},
		},
		Providers: []ProviderConf{
			{Name: "p-chat", AuthKeys: []string{"chat-key"}},
			{Name: "p-resp", AuthKeys: []string{"resp-key"}},
		},
	}

	sm := NewStateManager()
	router := NewRouter(cfg, sm)
	proxyMgr := NewProxyManager()

	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", handleModels(cfg, false))
	mux.HandleFunc("/v2/models", handleModels(cfg, true))
	mux.HandleFunc("/v1/chat/completions", handleChatCompletions(cfg, sm, router, proxyMgr))
	mux.HandleFunc("/v2/responses", handleResponses(cfg, sm, router, proxyMgr))

	// 1. /v1/responses must NOT exist (404)
	reqV1Resp := httptest.NewRequest(http.MethodPost, "/v1/responses", bytes.NewReader([]byte(`{"model":"resp-model","input":"hi"}`)))
	reqV1Resp.Header.Set("Authorization", "Bearer client-key")
	reqV1Resp.Header.Set("Content-Type", "application/json")
	wV1Resp := httptest.NewRecorder()
	mux.ServeHTTP(wV1Resp, reqV1Resp)
	if wV1Resp.Code != http.StatusNotFound {
		t.Errorf("expected /v1/responses to return 404, got %d", wV1Resp.Code)
	}

	// 2. /v2/responses with non-responses model must fail with 400 and never hit upstream
	reqNonResp := httptest.NewRequest(http.MethodPost, "/v2/responses", bytes.NewReader([]byte(`{"model":"chat-model","input":"hi"}`)))
	reqNonResp.Header.Set("Authorization", "Bearer client-key")
	reqNonResp.Header.Set("Content-Type", "application/json")
	wNonResp := httptest.NewRecorder()
	mux.ServeHTTP(wNonResp, reqNonResp)
	if wNonResp.Code != http.StatusBadRequest {
		t.Errorf("expected 400 when requesting non-responses model on /v2/responses, got %d: %s", wNonResp.Code, wNonResp.Body.String())
	}
	if chatCalled {
		t.Errorf("upstream chat server must not be called for /v2/responses")
	}

	// 3. /v1/chat/completions with responses-only model must fail with 400 and never hit upstream
	reqChatOnResp := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader([]byte(`{"model":"resp-model","messages":[{"role":"user","content":"hi"}]}`)))
	reqChatOnResp.Header.Set("Authorization", "Bearer client-key")
	reqChatOnResp.Header.Set("Content-Type", "application/json")
	wChatOnResp := httptest.NewRecorder()
	mux.ServeHTTP(wChatOnResp, reqChatOnResp)
	if wChatOnResp.Code != http.StatusBadRequest {
		t.Errorf("expected 400 when requesting responses-only model on /v1/chat/completions, got %d: %s", wChatOnResp.Code, wChatOnResp.Body.String())
	}
	if respCalled {
		t.Errorf("upstream responses server must not be called for /v1/chat/completions")
	}

	// 4. /v2/responses with mixed-model must skip p-chat and route only to p-resp
	chatCalled = false
	respCalled = false
	reqMixed := httptest.NewRequest(http.MethodPost, "/v2/responses", bytes.NewReader([]byte(`{"model":"mixed-model","input":"hi"}`)))
	reqMixed.Header.Set("Authorization", "Bearer client-key")
	reqMixed.Header.Set("Content-Type", "application/json")
	wMixed := httptest.NewRecorder()
	mux.ServeHTTP(wMixed, reqMixed)
	if wMixed.Code != http.StatusOK {
		t.Fatalf("expected 200 on /v2/responses for mixed-model, got %d: %s", wMixed.Code, wMixed.Body.String())
	}
	if chatCalled || !respCalled {
		t.Errorf("expected only responses upstream to be called (chatCalled=%v, respCalled=%v)", chatCalled, respCalled)
	}
}

func TestResponsesAPI_RequestModifyAndPassthrough(t *testing.T) {
	var capturedAuth string
	var capturedDeletedHeader string
	var capturedExtraHeader string
	var capturedBody map[string]interface{}

	rawUpstreamJSON := `{"id":"resp_abc123","object":"response","created_at":1741476542,"status":"completed","model":"gpt-5-upstream","output":[{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"<thought>secret</thought>hello world","annotations":[]}]}],"custom_field":{"keep":"verbatim"}}`
	rawUpstreamSSE := "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\"}}\n\nevent: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"<thought>keep</thought>hi\"}\n\nevent: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\"}}\n\n"
	rawUpstreamErr := `{"error":{"message":"Invalid input parameter 'foo'","type":"invalid_request_error","param":"foo","code":"unknown_parameter"}}`

	var mode string
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		capturedAuth = r.Header.Get("Authorization")
		capturedDeletedHeader = r.Header.Get("X-Remove-Me")
		capturedExtraHeader = r.Header.Get("X-Added-Header")

		bodyBytes, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(bodyBytes, &capturedBody)

		switch mode {
		case "json":
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("X-Upstream-Trace", "trace-json-1")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(rawUpstreamJSON))
		case "sse":
			w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
			w.Header().Set("X-Upstream-Trace", "trace-sse-1")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(rawUpstreamSSE))
		case "error":
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("X-Upstream-Err", "err-passthrough")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(rawUpstreamErr))
		}
	}))
	defer ts.Close()

	cfg := &Config{
		Clients: ClientsConfig{
			RateLimit: 100,
			Auth:      []ClientAuth{{Name: "c1", Key: "client-key"}},
		},
		Models: []ModelConfig{
			{
				Name: "gpt-5",
				Providers: []ModelProviderConfig{
					{
						Name:           "openai-resp",
						Upstream:       ts.URL,
						Model:          "gpt-5-upstream",
						ApiType:        "responses",
						ReasoningStart: "<thought>",
						ReasoningEnd:   "</thought>",
						RequestHeaders: RequestHeadersConfig{
							Delete: []string{"X-Remove-Me"},
							Extra: []map[string]interface{}{
								{"X-Added-Header": "injected-val"},
							},
						},
						RequestBody: RequestBodyConfig{
							Delete: []interface{}{"previous_response_id", "input[].temp_flag"},
							Extra: []map[string]interface{}{
								{"store": false},
								{"reasoning": map[string]interface{}{"effort": "high"}},
							},
						},
					},
				},
			},
		},
		Providers: []ProviderConf{
			{Name: "openai-resp", AuthKeys: []string{"upstream-key-1"}},
		},
	}

	sm := NewStateManager()
	router := NewRouter(cfg, sm)
	proxyMgr := NewProxyManager()
	handler := handleResponses(cfg, sm, router, proxyMgr)

	reqJSON := `{
		"model": "gpt-5",
		"previous_response_id": "resp_old",
		"reasoning": {"summary": "auto"},
		"input": [{"role": "user", "content": "hi", "temp_flag": true}]
	}`

	// 1. Non-streaming JSON + request modification check
	mode = "json"
	req1 := httptest.NewRequest(http.MethodPost, "/v2/responses", bytes.NewReader([]byte(reqJSON)))
	req1.Header.Set("Authorization", "Bearer client-key")
	req1.Header.Set("Content-Type", "application/json")
	req1.Header.Set("X-Remove-Me", "secret-client-header")
	w1 := httptest.NewRecorder()
	handler.ServeHTTP(w1, req1)

	if w1.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", w1.Code, w1.Body.String())
	}
	if w1.Body.String() != rawUpstreamJSON {
		t.Errorf("expected exact raw upstream JSON passthrough.\nwant: %s\ngot:  %s", rawUpstreamJSON, w1.Body.String())
	}
	if w1.Header().Get("X-Upstream-Trace") != "trace-json-1" {
		t.Errorf("expected X-Upstream-Trace header preserved, got %q", w1.Header().Get("X-Upstream-Trace"))
	}
	if capturedAuth != "Bearer upstream-key-1" {
		t.Errorf("expected upstream auth Bearer upstream-key-1, got %q", capturedAuth)
	}
	if capturedDeletedHeader != "" {
		t.Errorf("expected X-Remove-Me to be deleted, got %q", capturedDeletedHeader)
	}
	if capturedExtraHeader != "injected-val" {
		t.Errorf("expected X-Added-Header 'injected-val', got %q", capturedExtraHeader)
	}
	if capturedBody["model"] != "gpt-5-upstream" {
		t.Errorf("expected model replaced to gpt-5-upstream, got %v", capturedBody["model"])
	}
	if _, exists := capturedBody["previous_response_id"]; exists {
		t.Errorf("expected previous_response_id deleted")
	}
	if capturedBody["store"] != false {
		t.Errorf("expected store=false injected, got %v", capturedBody["store"])
	}
	reasoningMap, ok := capturedBody["reasoning"].(map[string]interface{})
	if !ok || reasoningMap["summary"] != "auto" || reasoningMap["effort"] != "high" {
		t.Errorf("expected reasoning deep-merged, got %v", capturedBody["reasoning"])
	}
	inputArr := capturedBody["input"].([]interface{})
	if _, exists := inputArr[0].(map[string]interface{})["temp_flag"]; exists {
		t.Errorf("expected input[].temp_flag deleted")
	}

	// 2. Streaming SSE passthrough (no [DONE] added, no reasoning extraction)
	mode = "sse"
	req2 := httptest.NewRequest(http.MethodPost, "/v2/responses", bytes.NewReader([]byte(`{"model":"gpt-5","input":"hi","stream":true}`)))
	req2.Header.Set("Authorization", "Bearer client-key")
	req2.Header.Set("Content-Type", "application/json")
	w2 := httptest.NewRecorder()
	handler.ServeHTTP(w2, req2)

	if w2.Code != http.StatusOK {
		t.Fatalf("expected 200 for SSE, got %d", w2.Code)
	}
	if w2.Body.String() != rawUpstreamSSE {
		t.Errorf("expected exact SSE passthrough.\nwant: %q\ngot:  %q", rawUpstreamSSE, w2.Body.String())
	}
	if w2.Header().Get("X-Upstream-Trace") != "trace-sse-1" {
		t.Errorf("expected SSE header X-Upstream-Trace preserved, got %q", w2.Header().Get("X-Upstream-Trace"))
	}

	// 3. Upstream error response passthrough (400 error body not rewritten)
	mode = "error"
	req3 := httptest.NewRequest(http.MethodPost, "/v2/responses", bytes.NewReader([]byte(`{"model":"gpt-5","input":"hi"}`)))
	req3.Header.Set("Authorization", "Bearer client-key")
	req3.Header.Set("Content-Type", "application/json")
	w3 := httptest.NewRecorder()
	handler.ServeHTTP(w3, req3)

	if w3.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 passthrough, got %d", w3.Code)
	}
	if w3.Body.String() != rawUpstreamErr {
		t.Errorf("expected exact raw upstream error body passthrough.\nwant: %s\ngot:  %s", rawUpstreamErr, w3.Body.String())
	}
	if w3.Header().Get("X-Upstream-Err") != "err-passthrough" {
		t.Errorf("expected error header X-Upstream-Err preserved, got %q", w3.Header().Get("X-Upstream-Err"))
	}
}

func TestResponsesAPI_MultiKeyRetryAndFallback(t *testing.T) {
	var callLog []string
	var mu sync.Mutex

	ts1 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
		mu.Lock()
		callLog = append(callLog, "p1:"+key)
		mu.Unlock()

		if key == "p1-k1" {
			w.Header().Set("Retry-After", "30")
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"message":"p1-k1 rate limited"}}`))
			return
		}
		if key == "p1-k2" {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte(`{"error":{"message":"p1-k2 server error"}}`))
			return
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"id":"resp_p1_ok"}`))
	}))
	defer ts1.Close()

	ts2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
		mu.Lock()
		callLog = append(callLog, "p2:"+key)
		mu.Unlock()

		if key == "p2-fail" {
			w.Header().Set("Retry-After", "45")
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"message":"p2-fail rate limited"}}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"id":"resp_p2_ok","status":"completed"}`))
	}))
	defer ts2.Close()

	// Subtest 1: p1-k1 (429) -> p1-k2 (500) -> skips non-responses provider -> p2-ok (200)
	t.Run("MultiKeyAndProviderFallback", func(t *testing.T) {
		mu.Lock()
		callLog = nil
		mu.Unlock()

		cfg := &Config{
			Clients: ClientsConfig{
				RateLimit: 100,
				Auth:      []ClientAuth{{Name: "c1", Key: "client-key"}},
			},
			Models: []ModelConfig{
				{
					Name: "resp-retry",
					Providers: []ModelProviderConfig{
						{Name: "p1", Upstream: ts1.URL, Model: "m1", ApiType: "responses"},
						{Name: "p-chat-skip", Upstream: "http://127.0.0.1:1", Model: "m-skip", ApiType: "openai"},
						{Name: "p2", Upstream: ts2.URL, Model: "m2", ApiType: "responses"},
					},
				},
			},
			Providers: []ProviderConf{
				{Name: "p1", AuthKeys: []string{"p1-k1", "p1-k2"}},
				{Name: "p-chat-skip", AuthKeys: []string{"skip-key"}},
				{Name: "p2", AuthKeys: []string{"p2-ok"}},
			},
		}

		sm := NewStateManager()
		router := NewRouter(cfg, sm)
		proxyMgr := NewProxyManager()
		handler := handleResponses(cfg, sm, router, proxyMgr)

		req := httptest.NewRequest(http.MethodPost, "/v2/responses", bytes.NewReader([]byte(`{"model":"resp-retry","input":"hi"}`)))
		req.Header.Set("Authorization", "Bearer client-key")
		req.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, req)

		if w.Code != http.StatusOK {
			t.Fatalf("expected 200 after retries, got %d: %s", w.Code, w.Body.String())
		}
		if w.Body.String() != `{"id":"resp_p2_ok","status":"completed"}` {
			t.Errorf("unexpected response body: %s", w.Body.String())
		}
		if !sm.IsUpstreamLocked("p1-k1") {
			t.Errorf("expected p1-k1 to be locked after 429")
		}
		mu.Lock()
		gotLog := append([]string(nil), callLog...)
		mu.Unlock()
		if len(gotLog) != 3 || gotLog[0] != "p1:p1-k1" || gotLog[1] != "p1:p1-k2" || gotLog[2] != "p2:p2-ok" {
			t.Errorf("unexpected callLog: %v", gotLog)
		}
	})

	// Subtest 2: Exhausted keys pass through last upstream error verbatim
	t.Run("ExhaustedKeysPassthroughLastError", func(t *testing.T) {
		cfg := &Config{
			Clients: ClientsConfig{
				RateLimit: 100,
				Auth:      []ClientAuth{{Name: "c1", Key: "client-key"}},
			},
			Models: []ModelConfig{
				{
					Name: "resp-exhaust",
					Providers: []ModelProviderConfig{
						{Name: "p2", Upstream: ts2.URL, Model: "m2", ApiType: "responses"},
					},
				},
			},
			Providers: []ProviderConf{
				{Name: "p2", AuthKeys: []string{"p2-fail"}},
			},
		}

		sm := NewStateManager()
		router := NewRouter(cfg, sm)
		proxyMgr := NewProxyManager()
		handler := handleResponses(cfg, sm, router, proxyMgr)

		req := httptest.NewRequest(http.MethodPost, "/v2/responses", bytes.NewReader([]byte(`{"model":"resp-exhaust","input":"hi"}`)))
		req.Header.Set("Authorization", "Bearer client-key")
		req.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, req)

		if w.Code != http.StatusTooManyRequests {
			t.Fatalf("expected 429, got %d", w.Code)
		}
		if w.Header().Get("Retry-After") != "45" {
			t.Errorf("expected Retry-After 45, got %q", w.Header().Get("Retry-After"))
		}
		if w.Body.String() != `{"error":{"message":"p2-fail rate limited"}}` {
			t.Errorf("expected raw upstream 429 body preserved, got %s", w.Body.String())
		}
	})
}




