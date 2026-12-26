import pytest

from src.agent.budget import Stop
from src.agent.model_client import OpenAICompatibleClient


def test_serialized_image():
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": "tests/fixtures/images/marker.png"}],
        }
    ]
    with pytest.raises(Stop, match="vision_unsupported"):
        OpenAICompatibleClient().serialize(messages)
    converted, count = OpenAICompatibleClient(supports_vision=True).serialize(messages)
    assert count == 1 and converted[0]["content"][0]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )
