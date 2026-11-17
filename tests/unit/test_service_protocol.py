from __future__ import annotations

from pathlib import Path

import pytest

from funasr_transcriber.service_protocol import (
    PROTOCOL_VERSION,
    ServicePaths,
    ServiceProtocolError,
    ServiceState,
    ServiceStateStore,
    parse_request,
)


def test_service_paths_are_scoped_to_work_dir(tmp_path: Path):
    paths = ServicePaths.from_work_dir(tmp_path)

    assert paths.directory == tmp_path / "service"
    assert paths.socket == tmp_path / "service" / "transcriber.sock"
    assert paths.state == tmp_path / "service" / "state.json"


def test_state_store_rejects_live_incompatible_service(tmp_path: Path):
    paths = ServicePaths.from_work_dir(tmp_path)
    store = ServiceStateStore(paths, pid_alive=lambda pid: pid == 99)
    store.write(
        ServiceState(
            pid=99,
            protocol_version=PROTOCOL_VERSION,
            config_fingerprint="old",
        )
    )

    with pytest.raises(ServiceProtocolError, match="configuration"):
        store.require_compatible("new")


def test_protocol_rejects_relative_submit_paths():
    with pytest.raises(ServiceProtocolError, match="absolute"):
        parse_request(
            {
                "id": "x",
                "action": "submit",
                "input_audio": "a.wav",
                "output_dir": "/tmp/output",
                "config_fingerprint": "fingerprint",
            }
        )


def test_protocol_parses_wait_request_for_an_accepted_job():
    request = parse_request(
        {"id": "wait-1", "action": "wait", "job_id": "job-1"}
    )

    assert request.action == "wait"
    assert request.job_id == "job-1"


def test_protocol_rejects_wait_without_job_id():
    with pytest.raises(ServiceProtocolError, match="job_id"):
        parse_request({"id": "wait-1", "action": "wait"})


def test_protocol_parses_diagnostics_level():
    request = parse_request(
        {
            "id": "job-1",
            "action": "submit",
            "input_audio": "/tmp/input.wav",
            "output_dir": "/tmp/output",
            "config_fingerprint": "fingerprint",
            "diagnostics_level": "deep",
        }
    )

    assert request.diagnostics_level == "deep"


def test_protocol_accepts_bounded_aed_budget_fraction():
    request = parse_request(
        {
            "id": "job",
            "action": "submit",
            "input_audio": "/tmp/input.wav",
            "output_dir": "/tmp/output",
            "config_fingerprint": "fingerprint",
            "aed_budget_fraction": 0.8,
        }
    )

    assert request.aed_budget_fraction == 0.8


def test_protocol_defaults_to_validated_aed_budget_fraction():
    request = parse_request(
        {
            "id": "job",
            "action": "submit",
            "input_audio": "/tmp/input.wav",
            "output_dir": "/tmp/output",
            "config_fingerprint": "fingerprint",
        }
    )

    assert request.aed_budget_fraction == 0.9


def test_protocol_rejects_unsafe_aed_budget_fraction():
    with pytest.raises(ServiceProtocolError, match="aed_budget_fraction"):
        parse_request(
            {
                "id": "job",
                "action": "submit",
                "input_audio": "/tmp/input.wav",
                "output_dir": "/tmp/output",
                "config_fingerprint": "fingerprint",
                "aed_budget_fraction": 0.05,
            }
        )

def test_speaker_backend_changes_service_fingerprint():
    from funasr_transcriber.config import load_config
    from funasr_transcriber.service_protocol import config_fingerprint

    normal = load_config()
    selected = load_config(cli_overrides={"diarization.backend": "nemotron3"})
    assert config_fingerprint(normal) != config_fingerprint(selected)


def test_protocol_roundtrip_speaker_count():
    from funasr_transcriber.service_protocol import ServiceClient, ServiceRequest

    request = ServiceRequest(
        identifier="job-sc-1",
        action="submit",
        input_audio=Path("/tmp/input.wav"),
        output_dir=Path("/tmp/output"),
        config_fingerprint="fp123",
        speaker_count=4,
    )
    payload = ServiceClient._submit_payload(request)
    assert payload["speaker_count"] == 4
    parsed = parse_request(payload)
    assert parsed.speaker_count == 4

    # Test to_dict serialization
    dict_payload = request.to_dict()
    assert dict_payload["speaker_count"] == 4
    parsed_from_dict = parse_request(dict_payload)
    assert parsed_from_dict.speaker_count == 4


def test_protocol_parses_speaker_count_auto():
    request = parse_request(
        {
            "id": "job-sc-auto",
            "action": "submit",
            "input_audio": "/tmp/input.wav",
            "output_dir": "/tmp/output",
            "config_fingerprint": "fp123",
            "speaker_count": "auto",
        }
    )
    assert request.speaker_count is None


@pytest.mark.parametrize("invalid_val", [0, -1, 11, 20, "invalid"])
def test_protocol_rejects_invalid_speaker_count(invalid_val):
    with pytest.raises(ServiceProtocolError, match="speaker_count"):
        parse_request(
            {
                "id": "job-sc-invalid",
                "action": "submit",
                "input_audio": "/tmp/input.wav",
                "output_dir": "/tmp/output",
                "config_fingerprint": "fp123",
                "speaker_count": invalid_val,
            }
        )


@pytest.mark.parametrize("value", [True, False])
def test_protocol_roundtrip_tracklet_reassembly(value: bool):
    from funasr_transcriber.service_protocol import ServiceClient, ServiceRequest

    request = ServiceRequest(
        identifier="job-tracklet-proto",
        action="submit",
        input_audio=Path("/tmp/input.wav"),
        output_dir=Path("/tmp/output"),
        config_fingerprint="fp123",
        tracklet_reassembly=value,
    )
    payload = ServiceClient._submit_payload(request)
    assert payload["tracklet_reassembly"] is value
    parsed = parse_request(payload)
    assert parsed.tracklet_reassembly is value

    dict_payload = request.to_dict()
    assert dict_payload["tracklet_reassembly"] is value
    assert parse_request(dict_payload).tracklet_reassembly is value


def test_protocol_tracklet_reassembly_defaults_none_and_rejects_non_bool():
    parsed = parse_request(
        {
            "id": "job-tracklet-default",
            "action": "submit",
            "input_audio": "/tmp/input.wav",
            "output_dir": "/tmp/output",
            "config_fingerprint": "fp123",
        }
    )
    assert parsed.tracklet_reassembly is None

    with pytest.raises(ServiceProtocolError, match="tracklet_reassembly"):
        parse_request(
            {
                "id": "job-tracklet-bad",
                "action": "submit",
                "input_audio": "/tmp/input.wav",
                "output_dir": "/tmp/output",
                "config_fingerprint": "fp123",
                "tracklet_reassembly": "yes",
            }
        )


def test_protocol_accepts_progress_action_and_client_method(tmp_path):
    parsed = parse_request({"id": "prog-1", "action": "progress"})
    assert parsed.action == "progress"
    assert parsed.identifier == "prog-1"
