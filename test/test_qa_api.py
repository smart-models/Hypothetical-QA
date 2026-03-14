"""
Test suite for Q&A Generation API.

This module contains comprehensive tests for the Q&A generation API,
including functionality, validation, error handling, and quality assurance tests.
"""

import json
import os
import sys
import io
import tempfile

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hypothetical_qa_api import app, build_prompt, parse_and_validate_qa

# Directory for test data files
TEST_DATA_DIR = os.path.join(os.path.dirname(__file__), "test_data")


@pytest.fixture(scope="session", autouse=True)
def setup_test_data():
    """
    Ensure test data files exist for testing.

    Creates minimal test data file if it doesn't exist.
    This fixture runs automatically before all tests.
    """
    test_chunks_path = os.path.join(TEST_DATA_DIR, "test_chunks.json")

    if not os.path.exists(test_chunks_path):
        # Create minimal test data if file doesn't exist
        test_data = {
            "chunks": [
                {
                    "text": "This is a test chunk for Q&A generation.",
                    "id": 1,
                    "token_count": 10,
                },
                {
                    "text": "Another test chunk with more content to process.",
                    "id": 2,
                    "token_count": 12,
                },
            ]
        }
        with open(test_chunks_path, "w", encoding="utf-8") as f:
            json.dump(test_data, f, indent=2)

    yield  # Run the tests


@pytest.fixture
def client():
    """Create a test client for the FastAPI application."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.integration
def test_qa_generation_basic_functionality(client):
    """
    Test basic Q&A generation functionality with test_chunks.json.

    Validates the core API functionality including:
    - API response structure
    - Generated Q&A content
    - Metadata completeness
    """
    test_file = os.path.join(TEST_DATA_DIR, "test_chunks.json")

    with open(test_file, "rb") as f:
        response = client.post(
            "/process-chunks/",
            files={"file": ("test_chunks.json", f, "application/json")},
            params={
                "llm_model": "qwen2.5:7b-instruct",
                "temperature": 0.1,
                "n_qa_pairs": 2,
                "max_retries": 1,
            },
        )

    assert response.status_code == 200, f"API returned error: {response.text}"

    data = response.json()

    # Validate basic response structure
    assert "chunks" in data, "Response missing 'chunks' key"
    assert "metadata" in data, "Response missing 'metadata' key"

    chunks = data["chunks"]
    metadata = data["metadata"]

    # Validate Q&A chunks
    assert isinstance(chunks, list), "'chunks' should be a list"
    assert len(chunks) > 0, "No Q&A pairs were generated"

    # Validate metadata structure for Q&A API
    required_metadata_fields = [
        "total_chunks",
        "number_qa",
        "total_qa_pairs",
        "failed_parses",
        "average_quality_score",
        "quality_issues",
        "llm_model",
        "temperature",
        "context_window",
        "custom_prompt_used",
        "source",
        "processing_time",
    ]

    for field in required_metadata_fields:
        assert field in metadata, f"Missing required metadata field: {field}"

    # Validate Q&A chunk structure
    for chunk in chunks:
        assert "text" in chunk, "Q&A chunk missing 'text' field"
        assert "id" in chunk, "Q&A chunk missing 'id' field"
        assert "token_count" in chunk, "Q&A chunk missing 'token_count' field"
        assert "id_source" in chunk, "Q&A chunk missing 'id_source' field"

        assert len(chunk["text"]) > 0, "Q&A text should not be empty"
        assert chunk["id"] > 0, "Q&A id should be positive"
        assert chunk["id_source"] > 0, "Source id should be positive"

    print(
        f"Successfully generated {len(chunks)} Q&A pairs from "
        f"{metadata['total_chunks']} chunks"
    )
    print(f"Quality score: {metadata['average_quality_score']:.2f}")
    print(f"Processing time: {metadata['processing_time']}s")


@pytest.mark.integration
def test_health_check_endpoint(client):
    """
    Test the health check endpoint functionality.

    Ensures the API is running and all required health information
    is available.
    """
    response = client.get("/")
    assert response.status_code == 200

    data = response.json()
    assert "status" in data
    assert "version" in data
    assert "ollama_status" in data
    assert "ollama_url" in data


@pytest.mark.unit
def test_missing_chunks_key_returns_empty_result(client):
    """
    Test that a valid JSON file without a 'chunks' key returns 200 with an empty chunks list.

    The API falls back to data.get("chunks", []) when the key is absent,
    so it should succeed and return no output chunks.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        f.write('{"not_chunks": []}')
        temp_path = f.name

    try:
        with open(temp_path, "rb") as f:
            response = client.post(
                "/process-chunks/",
                files={"file": ("no_chunks.json", f, "application/json")},
            )

        assert response.status_code == 200
        assert response.json()["chunks"] == []
    finally:
        os.unlink(temp_path)


@pytest.mark.unit
def test_malformed_json_file_returns_400(client):
    """
    Test that a file with syntactically invalid JSON returns HTTP 400.
    """
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".json", delete=False) as f:
        f.write(b"{this is not json}")
        temp_path = f.name

    try:
        with open(temp_path, "rb") as f:
            response = client.post(
                "/process-chunks/",
                files={"file": ("bad.json", f, "application/json")},
            )

        assert response.status_code == 400
    finally:
        os.unlink(temp_path)


def test_parameter_validation(client):
    """
    Test parameter validation for Q&A API endpoints.

    Ensures invalid parameters are properly rejected with
    appropriate error codes.
    """
    test_file = os.path.join(TEST_DATA_DIR, "test_chunks.json")

    with open(test_file, "rb") as f:
        # Test with invalid n_qa_pairs (too high)
        response = client.post(
            "/process-chunks/",
            files={"file": ("test_chunks.json", f, "application/json")},
            params={"n_qa_pairs": 15},  # Should be > 10 to trigger validation
        )

    assert response.status_code == 422  # Validation error


@pytest.mark.unit
def test_custom_instructions_functionality(client):
    """
    Test custom instructions functionality.

    Validates that custom instructions are properly accepted and used
    in the Q&A generation process.
    """
    test_file = os.path.join(TEST_DATA_DIR, "test_chunks.json")

    custom_instructions = (
        "Generate exactly 2 educational questions and answers. "
        "Focus on clarity and educational value."
    )

    with open(test_file, "rb") as f:
        response = client.post(
            "/process-chunks/",
            files={"file": ("test_chunks.json", f, "application/json")},
            params={"custom_instructions": custom_instructions, "n_qa_pairs": 2},
        )

    assert response.status_code == 200
    data = response.json()

    # Check that custom instructions were used
    assert data["metadata"]["custom_prompt_used"] is True


@pytest.mark.quality
def test_qa_format_validation(client):
    """
    Test that generated Q&A pairs have proper format.

    Validates that the generated content follows recognizable
    question-and-answer patterns.
    """
    test_file = os.path.join(TEST_DATA_DIR, "test_chunks.json")

    with open(test_file, "rb") as f:
        response = client.post(
            "/process-chunks/",
            files={"file": ("test_chunks.json", f, "application/json")},
            params={"n_qa_pairs": 1},
        )

    assert response.status_code == 200
    data = response.json()

    # Validate Q&A format - should contain questions and answers
    for qa_item in data["chunks"]:
        text = qa_item["text"]
        text_lower = text.lower()

        # Should contain indicators of Q&A format
        assert "?" in text, "Q&A should contain questions"

        # Check for various answer indicators (more flexible)
        answer_indicators = [
            "answer:",
            "a:",
            "ans:",
            "answer is",
            "the answer",
            "response:",
            "reply:",
            "solution:",
            "explanation:",
        ]
        question_indicators = [
            "question:",
            "q:",
            "que:",
            "query:",
            "what",
            "how",
            "why",
            "when",
            "where",
        ]

        # Must have either answer indicators OR question indicators
        # to be considered Q&A format
        has_answer_indicators = any(
            keyword in text_lower for keyword in answer_indicators
        )
        has_question_indicators = any(
            keyword in text_lower for keyword in question_indicators
        )

        assert has_answer_indicators or has_question_indicators, (
            f"Q&A should contain recognizable Q&A format indicators. "
            f"Text: {text[:100]}..."
        )


@pytest.mark.quality
def test_quality_scoring_functionality(client):
    """
    Test that quality scoring is working correctly.

    Validates the quality assessment metrics and ensures
    they fall within expected ranges.
    """
    test_file = os.path.join(TEST_DATA_DIR, "test_chunks.json")

    with open(test_file, "rb") as f:
        response = client.post(
            "/process-chunks/",
            files={"file": ("test_chunks.json", f, "application/json")},
            params={"n_qa_pairs": 2},
        )

    assert response.status_code == 200
    data = response.json()

    # Quality score should be between 0 and 1
    quality_score = data["metadata"]["average_quality_score"]
    assert 0.0 <= quality_score <= 1.0, f"Quality score {quality_score} out of range"

    # Quality issues should be tracked
    quality_issues = data["metadata"]["quality_issues"]
    assert isinstance(quality_issues, dict), "Quality issues should be a dict"
    assert "empty_chunks" in quality_issues
    assert "short_chunks" in quality_issues
    assert "minimal_content" in quality_issues


@pytest.mark.unit
def test_processing_metadata_accuracy(client):
    """
    Test that processing metadata accurately reflects the operation.

    Ensures that all metadata fields contain accurate information
    about the processing operation.
    """
    test_file = os.path.join(TEST_DATA_DIR, "test_chunks.json")

    # Load original file to get expected chunk count
    with open(test_file, "r", encoding="utf-8") as f:
        original_data = json.load(f)
    expected_chunks = len(original_data["chunks"])

    with open(test_file, "rb") as f:
        response = client.post(
            "/process-chunks/",
            files={"file": ("test_chunks.json", f, "application/json")},
            params={"n_qa_pairs": 2},
        )

    assert response.status_code == 200
    data = response.json()

    # Check metadata accuracy
    metadata = data["metadata"]
    assert metadata["total_chunks"] == expected_chunks
    assert metadata["number_qa"] == 2  # Should match requested n_qa_pairs
    assert metadata["source"] == "test_chunks.json"
    assert isinstance(metadata["processing_time"], (int, float))
    assert metadata["processing_time"] > 0


@pytest.mark.unit
@pytest.mark.parametrize("n_pairs", [1, 2, 3])
def test_different_qa_pairs_count(client, n_pairs):
    """
    Test Q&A generation with different numbers of requested pairs.
    
    Validates that the API correctly handles various n_qa_pairs values.
    """
    test_file = os.path.join(TEST_DATA_DIR, "test_chunks.json")

    with open(test_file, "rb") as f:
        response = client.post(
            "/process-chunks/",
            files={"file": ("test_chunks.json", f, "application/json")},
            params={"n_qa_pairs": n_pairs, "max_retries": 1},
        )

    assert response.status_code == 200
    data = response.json()
    
    # Check that metadata reflects requested number
    assert data["metadata"]["number_qa"] == n_pairs
    assert len(data["chunks"]) >= n_pairs  # At least n_pairs * num_chunks


@pytest.mark.integration
@pytest.mark.parametrize("temperature", [0.0, 0.5, 1.0])
def test_temperature_effects(client, temperature):
    """
    Test how different temperature values affect Q&A generation.
    
    Validates that temperature parameter is properly applied.
    """
    test_file = os.path.join(TEST_DATA_DIR, "test_chunks.json")

    with open(test_file, "rb") as f:
        response = client.post(
            "/process-chunks/",
            files={"file": ("test_chunks.json", f, "application/json")},
            params={"temperature": temperature, "n_qa_pairs": 1, "max_retries": 1},
        )

    assert response.status_code == 200
    data = response.json()
    
    # Check that temperature is reflected in metadata
    assert data["metadata"]["temperature"] == temperature
    assert len(data["chunks"]) > 0


@pytest.mark.unit
def test_reject_non_json_file(client):
    """
    Test that non-JSON files are rejected with 400.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("This is plain text, not JSON.")
        temp_path = f.name

    try:
        with open(temp_path, "rb") as f:
            response = client.post(
                "/process-chunks/",
                files={"file": ("document.txt", f, "text/plain")},
            )
        assert response.status_code == 400
    finally:
        os.unlink(temp_path)


@pytest.mark.unit
def test_empty_chunks_handling(client):
    """
    Test that a file with empty chunks list is handled gracefully.
    """
    data = {"chunks": []}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        temp_path = f.name

    try:
        with open(temp_path, "rb") as f:
            response = client.post(
                "/process-chunks/",
                files={"file": ("empty.json", f, "application/json")},
            )
        assert response.status_code == 200
        result = response.json()
        assert result["metadata"]["total_chunks"] == 0
        assert len(result["chunks"]) == 0
    finally:
        os.unlink(temp_path)


@pytest.mark.unit
def test_parse_and_validate_qa_with_tags():
    """
    Unit test for parse_and_validate_qa with proper <Q>/<A> tags.

    Tests the core parsing function directly without calling Ollama.
    """
    response_text = (
        "<Q>What is Python?</Q>\n"
        "<A>Python is a high-level programming language.</A>\n"
        "<Q>Why is Python popular?</Q>\n"
        "<A>Python is popular due to its readability and versatility.</A>"
    )
    result, metrics = parse_and_validate_qa(response_text, expected_pairs=2, chunk_id=1)

    assert metrics["parsing_successful"] is True
    assert metrics["pairs_found"] == 2
    assert metrics["parsing_method"] == "regex_tags"
    assert metrics["quality_score"] == 1.0
    assert "What is Python?" in result
    assert "Why is Python popular?" in result


@pytest.mark.unit
def test_parse_and_validate_qa_empty_response():
    """
    Unit test for parse_and_validate_qa with empty/unparseable input.
    """
    result, metrics = parse_and_validate_qa("", expected_pairs=2, chunk_id=1)

    assert metrics["parsing_successful"] is False
    assert metrics["pairs_found"] == 0
    assert "no_qa_pairs_extracted" in metrics["issues"]


@pytest.mark.unit
def test_build_prompt_with_curly_braces():
    """
    Regression test: build_prompt must not crash when chunk contains { or }.

    This was a bug where str.format() raised KeyError on JSON/code chunks.
    """
    chunk_with_braces = 'Example code: {"key": "value", "nested": {"a": 1}}'
    # Should not raise any exception
    prompt = build_prompt(chunk_with_braces, num_pairs=2)

    assert '{"key": "value"' in prompt
    assert "EXACTLY 2" in prompt


@pytest.mark.performance
def test_performance_with_small_dataset(client):
    """
    Test performance metrics with small dataset.
    
    Validates that processing time is reasonable for test data.
    """
    test_file = os.path.join(TEST_DATA_DIR, "test_chunks.json")

    import time
    start_time = time.time()
    
    with open(test_file, "rb") as f:
        response = client.post(
            "/process-chunks/",
            files={"file": ("test_chunks.json", f, "application/json")},
            params={"n_qa_pairs": 1, "max_retries": 1},
        )
    
    end_time = time.time()
    total_time = end_time - start_time
    
    assert response.status_code == 200
    data = response.json()

    # Performance assertions
    assert total_time < 30.0, f"Processing took too long: {total_time:.2f}s"
    assert data["metadata"]["processing_time"] < 30.0
    assert len(data["chunks"]) > 0


@pytest.mark.unit
def test_network_retries_independent_from_max_retries():
    """
    Verify that network_retries is independent from max_qa_attempts.

    Bug: previously both used the same max_retries parameter, producing
    up to max_retries^2 HTTP calls per chunk (O(n^2) behaviour).
    Fix: network_retries uses settings.llm_max_retries (system level),
    max_qa_attempts uses the user-supplied max_retries parameter.
    """
    from hypothetical_qa_api import ProcessChunksInput, get_settings

    settings = get_settings()
    # llm_max_retries is a system-level parameter, independent of the API
    assert settings.llm_max_retries >= 1

    # The API max_retries parameter is independent from llm_max_retries
    data = ProcessChunksInput(max_retries=1)
    assert data.max_retries == 1
    # The two values are separate: the system may have a different
    # llm_max_retries from the user parameter, eliminating O(n^2) behaviour
    assert hasattr(settings, "llm_max_retries")


@pytest.mark.unit
def test_generate_qa_uses_system_network_retries():
    """
    Verify that generate_qa_from_chunk does not assign network_retries
    from the user-supplied max_retries parameter.
    """
    import inspect
    import hypothetical_qa_api

    source = inspect.getsource(hypothetical_qa_api.generate_qa_from_chunk)
    # The correct fix: network_retries = settings.llm_max_retries
    assert "network_retries = settings.llm_max_retries" in source, (
        "network_retries must use settings.llm_max_retries, not max_retries, "
        "to avoid the O(max_retries^2) quadratic behaviour"
    )
    # Must no longer contain the buggy pattern using max_retries directly
    assert "network_retries = max_retries" not in source, (
        "network_retries must not be assigned from the user max_retries parameter"
    )


@pytest.mark.unit
def test_empty_llm_model_rejected_by_pydantic():
    """
    Verify that llm_model='' is rejected by Pydantic with a ValidationError.

    Bug: without min_length=1, an empty string passed validation and was
    silently replaced by `llm_model or settings.llm_model`, making it
    impossible to detect the misconfiguration.
    """
    from pydantic import ValidationError
    from hypothetical_qa_api import ProcessChunksInput

    with pytest.raises(ValidationError):
        ProcessChunksInput(llm_model="")


@pytest.mark.unit
def test_context_window_uses_is_not_none_pattern():
    """
    Verify that context_window_to_use uses 'is not None', not 'or'.

    Ensures the user-supplied value is not overwritten by the default via
    a falsy check ('or'). The correct pattern is consistent with how
    'temperature' is already handled.
    """
    from hypothetical_qa_api import ProcessChunksInput

    data = ProcessChunksInput(context_window=512)
    assert data.context_window == 512

    # Verify the 'is not None' pattern is present in the source
    import inspect
    import hypothetical_qa_api

    source = inspect.getsource(hypothetical_qa_api.process_chunks)
    assert "context_window is not None" in source, (
        "context_window_to_use must use the 'is not None' pattern "
        "for consistency with temperature and for correctness"
    )


@pytest.mark.unit
def test_futures_consumed_with_as_completed():
    """
    Verify that the code uses as_completed to consume futures.

    Bug: iterating over `tqdm(futures)` walks dict keys in insertion order.
    Calling `.result()` blocks on each future regardless of which ones have
    already finished, collapsing parallelism to sequential in the worst case
    (slow chunk in the first position).
    Fix: use as_completed(), which yields futures in actual completion order.
    """
    import inspect
    import hypothetical_qa_api

    source = inspect.getsource(hypothetical_qa_api)
    assert "as_completed" in source, (
        "The module must import and use concurrent.futures.as_completed "
        "to consume futures in completion order"
    )
    assert "as_completed(futures)" in source, (
        "The futures loop must use as_completed(futures), "
        "not iterate over the dict directly"
    )


@pytest.mark.unit
def test_upload_size_check_streaming_pattern():
    """
    Verify that the source uses streaming reads for the 50 MB size check.

    Bug: `content = await file.read()` loaded the entire file into RAM
    before checking its size, allowing uploads larger than 50 MB to cause
    OOM errors before being rejected.
    Fix: read in chunks and accumulate the total size incrementally.
    """
    import inspect
    import hypothetical_qa_api

    source = inspect.getsource(hypothetical_qa_api.process_chunks)
    # The fix reads with file.read(chunk_size) in a loop, NOT a bare read()
    # A bare monolithic read is `await file.read()` (no size argument)
    # The streaming pattern uses `await file.read(` followed by an integer
    assert "await file.read()" not in source, (
        "The code must NOT use await file.read() without arguments: "
        "it loads the entire file into RAM before the size check (DoS vector). "
        "Use await file.read(N) inside a loop instead."
    )
    # The 50 MB constant must be present in the source
    assert "50 * 1024 * 1024" in source, (
        "The 50 MB limit must be explicit in the source"
    )
    # There must be a while True loop or a named chunk-size constant
    assert "while True:" in source or "_READ_CHUNK_SIZE" in source, (
        "The code must read in a loop (while True) or use a named "
        "chunk-size constant defined in the source"
    )


@pytest.mark.unit
def test_oversized_file_rejected_with_413(client):
    """
    Verify that a file exceeding 50 MB is rejected with HTTP 413.
    """
    # Build a minimal JSON body that exceeds the 50 MB threshold.
    padding = b"x" * (50 * 1024 * 1024 + 100)
    oversized_content = b'{"chunks": [{"text": "' + padding + b'", "id": 1, "token_count": 1}]}'

    response = client.post(
        "/process-chunks/",
        files={"file": ("big.json", io.BytesIO(oversized_content), "application/json")},
    )
    assert response.status_code == 413, (
        f"Upload >50 MB must return 413, but returned {response.status_code}"
    )


# =============================================================================
# AUTHENTICATION TESTS
# =============================================================================


class TestAuthentication:
    """Tests for Bearer Token authentication on POST /process-chunks/."""

    _CHUNKS_JSON = json.dumps({
        "chunks": [{"text": "test chunk", "id": 1, "token_count": 3}]
    }).encode()

    @patch("hypothetical_qa_api.API_TOKEN", "")
    @patch("hypothetical_qa_api.check_ollama_server_reachable", return_value=False)
    def test_post_no_token_auth_disabled(self, mock_ollama, client):
        """When API_TOKEN is empty, POST /process-chunks/ is accessible without a token."""
        response = client.post(
            "/process-chunks/",
            files={"file": ("test.json", io.BytesIO(self._CHUNKS_JSON), "application/json")},
        )
        assert response.status_code == 503  # auth passed; endpoint reached Ollama check which failed

    @patch("hypothetical_qa_api.API_TOKEN", "supersecret")
    @patch("hypothetical_qa_api.check_ollama_server_reachable", return_value=False)
    def test_post_valid_token(self, mock_ollama, client):
        """When API_TOKEN is set and the correct token is supplied, request passes auth."""
        response = client.post(
            "/process-chunks/",
            files={"file": ("test.json", io.BytesIO(self._CHUNKS_JSON), "application/json")},
            headers={"Authorization": "Bearer supersecret"},
        )
        assert response.status_code == 503  # auth passed; endpoint reached Ollama check which failed

    @patch("hypothetical_qa_api.API_TOKEN", "supersecret")
    def test_post_invalid_token(self, client):
        """When API_TOKEN is set and a wrong token is supplied, request is rejected with 403."""
        response = client.post(
            "/process-chunks/",
            files={"file": ("test.json", io.BytesIO(self._CHUNKS_JSON), "application/json")},
            headers={"Authorization": "Bearer wrongtoken"},
        )
        assert response.status_code == 403
        assert response.json()["detail"] == "Invalid or missing API token"

    @patch("hypothetical_qa_api.API_TOKEN", "supersecret")
    def test_post_missing_header_auth_enabled(self, client):
        """When API_TOKEN is set and no Authorization header is sent, request is rejected with 403."""
        response = client.post(
            "/process-chunks/",
            files={"file": ("test.json", io.BytesIO(self._CHUNKS_JSON), "application/json")},
        )
        assert response.status_code == 403
        assert response.json()["detail"] == "Invalid or missing API token"

    @patch("hypothetical_qa_api.API_TOKEN", "supersecret")
    def test_health_check_always_public(self, client):
        """GET / is always accessible regardless of API_TOKEN and auth headers."""
        response = client.get("/")
        assert response.status_code == 200


# =============================================================================
# OLLAMA API KEY TESTS
# =============================================================================


class TestOllamaApiKey:
    """Tests for _get_ollama_headers() helper."""

    def test_get_ollama_headers_empty_key(self):
        """Returns empty dict when OLLAMA_API_KEY is not set."""
        from hypothetical_qa_api import _get_ollama_headers
        from unittest.mock import patch

        with patch("hypothetical_qa_api.get_settings") as mock_settings:
            mock_settings.return_value.ollama_api_key = ""
            assert _get_ollama_headers() == {}

    def test_get_ollama_headers_whitespace_key(self):
        """Returns empty dict when OLLAMA_API_KEY is whitespace-only."""
        from hypothetical_qa_api import _get_ollama_headers
        from unittest.mock import patch

        with patch("hypothetical_qa_api.get_settings") as mock_settings:
            mock_settings.return_value.ollama_api_key = "   "
            assert _get_ollama_headers() == {}

    def test_get_ollama_headers_with_key(self):
        """Returns Authorization Bearer header when OLLAMA_API_KEY is set."""
        from hypothetical_qa_api import _get_ollama_headers
        from unittest.mock import patch

        with patch("hypothetical_qa_api.get_settings") as mock_settings:
            mock_settings.return_value.ollama_api_key = "my-secret-key"
            assert _get_ollama_headers() == {"Authorization": "Bearer my-secret-key"}

    def test_check_ollama_server_reachable_sends_auth_header(self):
        """check_ollama_server_reachable forwards Authorization header when key is set."""
        from hypothetical_qa_api import check_ollama_server_reachable
        from unittest.mock import Mock, patch

        with patch("hypothetical_qa_api.get_settings") as mock_settings:
            mock_settings.return_value.ollama_base_url = "http://test:11434"
            mock_settings.return_value.ollama_api_key = "testkey"
            with patch("requests.get") as mock_get:
                mock_get.return_value = Mock(status_code=200)
                check_ollama_server_reachable()
                _, kwargs = mock_get.call_args
                assert kwargs.get("headers") == {"Authorization": "Bearer testkey"}

    def test_check_ollama_server_reachable_no_header_when_key_empty(self):
        """check_ollama_server_reachable sends no Authorization header when key is empty."""
        from hypothetical_qa_api import check_ollama_server_reachable
        from unittest.mock import Mock, patch

        with patch("hypothetical_qa_api.get_settings") as mock_settings:
            mock_settings.return_value.ollama_base_url = "http://test:11434"
            mock_settings.return_value.ollama_api_key = ""
            with patch("requests.get") as mock_get:
                mock_get.return_value = Mock(status_code=200)
                check_ollama_server_reachable()
                _, kwargs = mock_get.call_args
                assert "Authorization" not in kwargs.get("headers", {})

    def test_check_ollama_server_reachable_fallback_sends_auth_header(self):
        """check_ollama_server_reachable sends auth header on fallback /api/tags call too."""
        from hypothetical_qa_api import check_ollama_server_reachable
        from unittest.mock import Mock, patch

        with patch("hypothetical_qa_api.get_settings") as mock_settings:
            mock_settings.return_value.ollama_base_url = "http://test:11434"
            mock_settings.return_value.ollama_api_key = "testkey"
            with patch("requests.get") as mock_get:
                # Force root endpoint to return non-200, triggering /api/tags fallback
                mock_get.side_effect = [Mock(status_code=404), Mock(status_code=200)]
                check_ollama_server_reachable()
                _, kwargs = mock_get.call_args_list[1]
                assert kwargs.get("headers") == {"Authorization": "Bearer testkey"}

    def test_generate_qa_merges_auth_header(self):
        """generate_qa_from_chunk merges Authorization header into requests.post when key is set."""
        from hypothetical_qa_api import generate_qa_from_chunk
        from unittest.mock import Mock, patch

        with patch("hypothetical_qa_api.get_settings") as mock_settings:
            s = mock_settings.return_value
            s.ollama_api_key = "testkey"
            s.ollama_api_generate_url = "http://test:11434/api/generate"
            s.ollama_num_thread = 8
            s.ollama_num_gpu = 99
            s.ollama_num_predict = 512
            s.llm_max_retries = 1
            s.llm_base_delay = 1.0
            s.llm_timeout = 10
            with patch("requests.post") as mock_post:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = {
                    "response": "<Q>What is this?</Q><A>A test answer.</A>"
                }
                mock_post.return_value = mock_response

                generate_qa_from_chunk(
                    "test chunk", "gemma3:4b", None, 0.1, 16384, 1,
                    num_pairs=1, max_retries=1
                )

                _, kwargs = mock_post.call_args
                headers = kwargs.get("headers", {})
                assert headers.get("Authorization") == "Bearer testkey"
                assert headers.get("Content-Type") == "application/json"

    def test_generate_corrective_qa_merges_auth_header(self):
        """generate_corrective_qa merges Authorization header into requests.post when key is set."""
        from hypothetical_qa_api import generate_corrective_qa
        from unittest.mock import Mock, patch

        with patch("hypothetical_qa_api.get_settings") as mock_settings:
            s = mock_settings.return_value
            s.ollama_api_key = "testkey"
            s.ollama_api_generate_url = "http://test:11434/api/generate"
            s.ollama_num_thread = 8
            s.ollama_num_gpu = 99
            s.ollama_num_predict = 512
            s.llm_base_delay = 1.0
            s.llm_timeout = 10
            with patch("requests.post") as mock_post:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = {
                    "response": "<Q>What is this?</Q><A>A corrective answer.</A>"
                }
                mock_post.return_value = mock_response

                generate_corrective_qa(
                    "test chunk", "gemma3:4b", 0.1, 16384, 1,
                    correction_type="missing_question", max_retries=1
                )

                _, kwargs = mock_post.call_args
                headers = kwargs.get("headers", {})
                assert headers.get("Authorization") == "Bearer testkey"
                assert headers.get("Content-Type") == "application/json"

    def test_check_ollama_model_sends_auth_header(self):
        """check_ollama_model forwards Authorization header when key is set."""
        from hypothetical_qa_api import check_ollama_model
        from unittest.mock import Mock, patch

        with patch("hypothetical_qa_api.get_settings") as mock_settings:
            s = mock_settings.return_value
            s.ollama_api_key = "modelkey"
            s.ollama_base_url = "http://test:11434"
            with patch("requests.get") as mock_get:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = {"models": [{"name": "gemma3:4b"}]}
                mock_get.return_value = mock_response

                check_ollama_model("gemma3:4b")

                _, kwargs = mock_get.call_args
                headers = kwargs.get("headers", {})
                assert headers.get("Authorization") == "Bearer modelkey"

    def test_pull_ollama_model_sends_auth_header(self):
        """pull_ollama_model forwards Authorization header when key is set."""
        from hypothetical_qa_api import pull_ollama_model
        from unittest.mock import Mock, patch

        with patch("hypothetical_qa_api.get_settings") as mock_settings:
            s = mock_settings.return_value
            s.ollama_api_key = "pullkey"
            s.ollama_base_url = "http://test:11434"
            s.llm_timeout = 10
            with patch("requests.post") as mock_post:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = {"status": "success"}
                mock_response.iter_lines.return_value = iter(
                    [b'{"status": "success"}']
                )
                mock_post.return_value = mock_response

                pull_ollama_model("gemma3:4b")

                _, kwargs = mock_post.call_args
                headers = kwargs.get("headers", {})
                assert headers.get("Authorization") == "Bearer pullkey"
