"""
Pytest configuration and shared fixtures for Q&A API tests.

This module provides common fixtures and configuration for all test modules,
following pytest best practices for maintainable test suites.
"""

import os
import tempfile
import json
import pytest
from pathlib import Path

# Test data directory
TEST_DATA_DIR = Path(__file__).parent / "test_data"


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """
    Set up test environment for all test sessions.
    
    This fixture runs once per test session and ensures:
    - Test data directory exists
    - Required test files are available
    - Environment is properly configured
    """
    # Ensure test data directory exists
    TEST_DATA_DIR.mkdir(exist_ok=True)
    
    # Create minimal test data if missing
    test_chunks_path = TEST_DATA_DIR / "test_chunks.json"
    
    if not test_chunks_path.exists():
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
    
    yield
    
    # Cleanup if needed (session teardown)
    pass


@pytest.fixture
def sample_chunks_data():
    """
    Provide sample chunks data for testing.
    
    Returns a dictionary with sample chunks that can be used
    across multiple test functions.
    """
    return {
        "chunks": [
            {
                "text": "The quick brown fox jumps over the lazy dog.",
                "id": 1,
                "token_count": 8,
            },
            {
                "text": "Python is a high-level programming language.",
                "id": 2,
                "token_count": 7,
            },
        ]
    }


@pytest.fixture
def invalid_json_file():
    """
    Provide a temporary invalid JSON file for testing error handling.
    
    Returns the path to a temporary file with invalid JSON content.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        f.write('{"invalid": json content}')  # Invalid JSON
        temp_path = f.name
    
    yield temp_path
    
    # Cleanup
    try:
        os.unlink(temp_path)
    except OSError:
        pass


@pytest.fixture
def empty_json_file():
    """
    Provide a temporary empty JSON file for testing edge cases.
    
    Returns the path to a temporary empty JSON file.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        f.write('{"chunks": []}')  # Valid but empty JSON
        temp_path = f.name
    
    yield temp_path
    
    # Cleanup
    try:
        os.unlink(temp_path)
    except OSError:
        pass


@pytest.fixture
def large_json_file():
    """
    Provide a temporary JSON file with many chunks for performance testing.
    
    Returns the path to a temporary file with multiple chunks.
    """
    chunks = []
    for i in range(10):
        chunks.append({
            "text": f"This is test chunk number {i+1} with some content to process.",
            "id": i+1,
            "token_count": 10,
        })
    
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump({"chunks": chunks}, f, indent=2)
        temp_path = f.name
    
    yield temp_path
    
    # Cleanup
    try:
        os.unlink(temp_path)
    except OSError:
        pass


def pytest_configure(config):
    """
    Pytest configuration hook.
    
    Called after command line options have been parsed and all plugins
    and initial conftest files been loaded.
    """
    # Add custom markers (already defined in pytest.ini, but this ensures they're registered)
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests (fast, no external dependencies)"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests (may require external services)"
    )
    config.addinivalue_line(
        "markers", "quality: marks tests that validate QA output quality"
    )
    config.addinivalue_line(
        "markers", "performance: marks tests that measure performance"
    )
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )


def pytest_collection_modifyitems(config, items):
    """
    Pytest hook to modify test items after collection.
    
    This can be used to automatically add markers, skip tests, or modify
    test items based on configuration.
    """
    # Example: Automatically mark tests that take longer than 5 seconds as slow
    for item in items:
        if "performance" in item.keywords:
            item.add_marker(pytest.mark.slow)
        
        # Add unit marker to tests that don't require external services
        if "test_health_check_endpoint" not in item.name and "test_qa_generation" not in item.name:
            if not any(marker in item.keywords for marker in ["integration", "quality", "performance"]):
                item.add_marker(pytest.mark.unit)
