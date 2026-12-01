package main

import (
	"errors"
	"strings"
	"sync"

	"llmapi/plugins"
)

var (
	ErrModelNotFound         = errors.New("model not found")
	ErrNoProviders           = errors.New("no providers configured for this model")
	ErrUnsupportedApiType    = errors.New("no upstream providers match the required api_type")
	ErrAllProvidersExhausted = errors.New("all providers/keys are currently rate-limited or locked")
)

// IsResponsesApiType returns true if the configured api_type refers to the OpenAI Responses API.
func IsResponsesApiType(apiType string) bool {
	return strings.EqualFold(strings.TrimSpace(apiType), "responses")
}

type SelectedRoute struct {
	ModelProvider *ModelProviderConfig
	AuthKey       string
	KeyIndex      int
}

type Router struct {
	cfg            *Config
	state          *StateManager
	mu             sync.Mutex
	activeKeyIndex map[string]int
}

func NewRouter(cfg *Config, state *StateManager) *Router {
	return &Router{
		cfg:            cfg,
		state:          state,
		activeKeyIndex: make(map[string]int),
	}
}

// AdvanceKey advances the active key index for a model-provider pair to the next key.
func (r *Router) AdvanceKey(modelName, providerName string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	mapKey := modelName + ":" + providerName
	r.activeKeyIndex[mapKey]++
}

// Find matching ModelConfig
func (r *Router) findModelConfig(modelName string) *ModelConfig {
	for i := range r.cfg.Models {
		if r.cfg.Models[i].Name == modelName {
			return &r.cfg.Models[i]
		}
	}
	return nil
}

// Find matching ProviderConf
func (r *Router) findProviderConf(providerName string) *ProviderConf {
	for i := range r.cfg.Providers {
		if r.cfg.Providers[i].Name == providerName {
			return &r.cfg.Providers[i]
		}
	}
	return nil
}

// SelectRoute chooses the best provider and auth key for the requested model.
// Optional excludeKeys allows callers to exclude keys already attempted in the current request.
// Returns SelectedRoute or an error if no upstreams are available.
func (r *Router) SelectRoute(modelName string, excludeKeys ...map[string]bool) (*SelectedRoute, error) {
	return r.SelectRouteWithFilter(modelName, nil, excludeKeys...)
}

// SelectRouteForEndpoint chooses the best provider and auth key compatible with the given endpoint.
// EndpointResponses only allows providers with api_type "responses"; all other endpoints exclude them.
func (r *Router) SelectRouteForEndpoint(modelName string, endpoint plugins.EndpointType, excludeKeys ...map[string]bool) (*SelectedRoute, error) {
	if endpoint == plugins.EndpointResponses {
		return r.SelectRouteWithFilter(modelName, func(mp *ModelProviderConfig) bool {
			return IsResponsesApiType(mp.ApiType)
		}, excludeKeys...)
	}
	return r.SelectRouteWithFilter(modelName, func(mp *ModelProviderConfig) bool {
		return !IsResponsesApiType(mp.ApiType)
	}, excludeKeys...)
}

// SelectRouteWithFilter chooses the best provider matching allowProvider and auth key for the requested model.
func (r *Router) SelectRouteWithFilter(modelName string, allowProvider func(*ModelProviderConfig) bool, excludeKeys ...map[string]bool) (*SelectedRoute, error) {
	modelCfg := r.findModelConfig(modelName)
	if modelCfg == nil {
		return nil, ErrModelNotFound
	}

	if len(modelCfg.Providers) == 0 {
		return nil, ErrNoProviders
	}

	var excluded map[string]bool
	if len(excludeKeys) > 0 && excludeKeys[0] != nil {
		excluded = excludeKeys[0]
	}

	matchedProviders := 0

	// Iterate through the model's providers in order
	for i := range modelCfg.Providers {
		modelProvider := &modelCfg.Providers[i]
		if allowProvider != nil && !allowProvider(modelProvider) {
			continue
		}
		matchedProviders++

		providerConf := r.findProviderConf(modelProvider.Name)
		if providerConf == nil || len(providerConf.AuthKeys) == 0 {
			continue // Skip if provider config or keys are missing
		}

		numKeys := len(providerConf.AuthKeys)

		mapKey := modelName + ":" + modelProvider.Name
		r.mu.Lock()
		currIdx := r.activeKeyIndex[mapKey] % numKeys
		if currIdx < 0 {
			currIdx = 0
		}

		found := false
		var selectedKey string
		var selectedIndex int

		for k := 0; k < numKeys; k++ {
			idx := (currIdx + k) % numKeys
			key := providerConf.AuthKeys[idx]

			// Skip empty keys
			if strings.TrimSpace(key) == "" {
				continue
			}

			// Check if key has already been attempted in this request
			if excluded != nil && excluded[key] {
				continue
			}

			// Check 429 lock status
			if r.state.IsUpstreamLocked(key) {
				continue
			}

			// If model-level rate limit is set, check token bucket
			if modelProvider.RateLimit != nil {
				if !r.state.AllowUpstream(key, modelName, *modelProvider.RateLimit) {
					continue
				}
			}

			selectedKey = key
			selectedIndex = idx
			r.activeKeyIndex[mapKey] = idx
			found = true
			break
		}
		r.mu.Unlock()

		if found {
			return &SelectedRoute{
				ModelProvider: modelProvider,
				AuthKey:       selectedKey,
				KeyIndex:      selectedIndex,
			}, nil
		}
	}

	if allowProvider != nil && matchedProviders == 0 {
		return nil, ErrUnsupportedApiType
	}

	return nil, ErrAllProvidersExhausted
}
