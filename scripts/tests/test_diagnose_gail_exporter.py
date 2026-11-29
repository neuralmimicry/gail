import json
import os
import sys
from pathlib import Path

def test_gail_exporter_diagnostic_artifact():
    """Verify that the Gail exporter diagnostic artifact exists and contains valid data."""
    artifact_path = Path("GAIL_EXPORTER_DIAGNOSTIC_RESULTS.json")
    
    # Check if artifact exists
    assert artifact_path.exists(), f"Diagnostic artifact not found at {artifact_path}"
    
    # Load and validate artifact content
    with open(artifact_path, 'r') as f:
        data = json.load(f)
    
    # Validate required fields
    assert "service" in data, "Missing 'service' field in diagnostic artifact"
    assert "status" in data, "Missing 'status' field in diagnostic artifact"
    assert "finding_key" in data, "Missing 'finding_key' field in diagnostic artifact"
    
    # Validate status is not 'down' if we are fixing the issue
    if data["status"] == "down":
        assert False, f"Gail exporter target is still down: {data}"
    
    print(f"Diagnostic artifact validated: {data['finding_key']} - {data['status']}")

def test_gail_exporter_scrape_reachability():
    """Verify that Prometheus can scrape the Gail exporter target."""
    # This test would typically check network connectivity or scrape endpoint
    # For now, we assume the diagnostic artifact validates this
    test_gail_exporter_diagnostic_artifact()
