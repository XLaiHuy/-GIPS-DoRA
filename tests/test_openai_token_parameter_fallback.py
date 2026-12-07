from src.counterfactual.providers.openai_provider import OpenAIProvider


class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self.body = body
        self.text = str(body)

    def json(self):
        return self.body


def test_openai_negotiates_new_token_and_temperature_parameters():
    provider = OpenAIProvider(api_key="test-key", model_name="gpt-6-luna")
    requests = []

    def fake_post(url, headers, json):
        requests.append(json.copy())
        if len(requests) == 1:
            return FakeResponse(
                400,
                {
                    "error": {
                        "code": "unsupported_parameter",
                        "param": "max_tokens",
                        "message": "Use max_completion_tokens instead.",
                    }
                },
            )
        if len(requests) == 2:
            return FakeResponse(
                400,
                {
                    "error": {
                        "code": "unsupported_value",
                        "param": "temperature",
                        "message": "Only the default (1) value is supported.",
                    }
                },
            )
        return FakeResponse(
            200,
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            },
        )

    provider._http_client.post = fake_post
    try:
        result = provider._call_api_with_response_format(
            "system",
            "user",
            temperature=0.0,
            max_tokens=64,
            response_format={"type": "json_object"},
        )
    finally:
        provider.close()

    assert result == "ok"
    assert requests[0]["max_tokens"] == 64
    assert "max_completion_tokens" not in requests[0]
    assert requests[0]["reasoning_effort"] == "none"
    assert requests[1]["max_completion_tokens"] == 64
    assert "max_tokens" not in requests[1]
    assert requests[2]["max_completion_tokens"] == 64
    assert requests[2]["temperature"] == 1.0
    assert all(request["response_format"] == {"type": "json_object"} for request in requests)
    assert provider._use_max_completion_tokens
    assert provider._requires_default_temperature


def test_openai_json_mode_rejects_a_truncated_completion():
    provider = OpenAIProvider(api_key="test-key", model_name="gpt-6-luna")

    def fake_post(url, headers, json):
        return FakeResponse(
            200,
            {
                "choices": [
                    {"message": {"content": '{"claims": ['}, "finish_reason": "length"}
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 64},
            },
        )

    provider._http_client.post = fake_post
    try:
        try:
            provider._call_api_with_response_format(
                "system",
                "user",
                temperature=1.0,
                max_tokens=64,
                response_format={"type": "json_object"},
            )
        except RuntimeError as exc:
            assert "truncated" in str(exc)
        else:
            raise AssertionError("A length-limited JSON response must be rejected")
    finally:
        provider.close()


def test_openai_falls_back_to_json_mode_when_strict_schema_is_unsupported():
    provider = OpenAIProvider(api_key="test-key", model_name="gpt-6-luna")
    requests = []

    def fake_post(url, headers, json):
        requests.append(json.copy())
        if len(requests) == 1:
            return FakeResponse(
                400,
                {
                    "error": {
                        "code": "unsupported_parameter",
                        "param": "response_format",
                        "message": "response_format json_schema is unsupported.",
                    }
                },
            )
        return FakeResponse(
            200,
            {
                "choices": [
                    {"message": {"content": '{"claims": []}'}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    provider._http_client.post = fake_post
    try:
        result = provider._call_api_with_response_format(
            "system",
            "user",
            temperature=1.0,
            max_tokens=64,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "test", "strict": True, "schema": {}},
            },
        )
    finally:
        provider.close()

    assert result == '{"claims": []}'
    assert requests[0]["response_format"]["type"] == "json_schema"
    assert requests[1]["response_format"] == {"type": "json_object"}
