"""Tests for extractor normalization logic."""

from devknowledge.extractor import normalize_items_raw


class TestNormalizeItemsRaw:
    def test_accepts_items_object(self):
        parsed = {
            "items": [
                {
                    "type": "solution",
                    "content": "use proxy",
                    "context": "cors",
                    "tags": ["vite", "cors"],
                    "source_location": {
                        "message_range": [1, 2],
                        "source_excerpt": "use proxy",
                    },
                }
            ]
        }

        items = normalize_items_raw(parsed)

        assert len(items) == 1
        assert items[0]["tags"] == ["vite", "cors"]
        assert items[0]["source_location"]["message_range"] == [1, 2]

    def test_converts_tags_string_to_list(self):
        parsed = {
            "items": [
                {
                    "type": "command",
                    "content": "npm uninstall -g openclaw",
                    "context": "",
                    "tags": "npm, uninstall, openclaw",
                    "source_location": {
                        "message_range": [2, 2],
                        "source_excerpt": "npm uninstall -g openclaw",
                    },
                }
            ]
        }

        items = normalize_items_raw(parsed)

        assert items[0]["tags"] == ["npm", "uninstall", "openclaw"]

    def test_normalizes_string_message_range_values(self):
        parsed = {
            "items": [
                {
                    "type": "learning",
                    "content": "foo",
                    "context": "",
                    "tags": [],
                    "source_location": {
                        "message_range": ["3", "5"],
                        "source_excerpt": "bar",
                    },
                }
            ]
        }

        items = normalize_items_raw(parsed)

        assert items[0]["source_location"]["message_range"] == [3, 5]

    def test_returns_empty_for_invalid_shape(self):
        assert normalize_items_raw({"foo": "bar"}) is None
        assert normalize_items_raw("oops") is None

    def test_accepts_empty_items(self):
        assert normalize_items_raw({"items": []}) == []
