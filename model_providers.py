# User-editable model provider configuration for A.L.I.C.E. (alice).
#
# Add or edit entries here to expose new values for:
#
#   model:
#     name: ...
#
# Supported api_style values:
# - "responses" uses client.responses.create(...)
# - "chat_completions" uses client.chat.completions.create(...)
#
# Model IDs checked against official docs on 2026-10-21:
# https://developers.openai.com/api/docs/models/gpt-6.1-sol
# https://api-docs.deepseek.com/updates/

DEFAULT_MODEL_PROVIDER = "deepseek"

MODEL_PROVIDERS = {
    "deepseek": {
        "aliases": ["deepseek", "deepseek-flash", "deepseek-v4-flash"],
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com",
        "api_model": "deepseek-flash",
        "api_style": "chat_completions",
        "reasoning_effort": None,
        "sample_comment": "deepseek => deepseek-flash",
    },
    "gpt": {
        "aliases": ["gpt", "openai", "gpt-6.1-sol", "gpt-6.1-sol-high"],
        "api_key_env": "OPENAI_API_KEY",
        "base_url": None,
        "api_model": "gpt-6.1-sol",
        "api_style": "responses",
        "reasoning_effort": "high",
        "sample_comment": "gpt => gpt-6.1-sol with high reasoning",
    },
}
