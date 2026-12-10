"""Pytest configuration, shared fixtures, and network isolation for InferPath test suite."""

import socket
from pathlib import Path

import pytest

from inferpath.cache.exact_cache import ExactCache
from inferpath.config.settings import (
    CarbonBoundConfig,
    PricingTable,
    Settings,
    load_carbon_coefficients,
    load_pricing_table,
    load_settings,
)
from inferpath.security.privacy import PrivacyPolicyEnforcer
from inferpath.security.secret_manager import GLOBAL_SECRET_MANAGER
from inferpath.telemetry.database import DatabaseManager

_original_socket_connect = socket.socket.connect
_original_getaddrinfo = socket.getaddrinfo


@pytest.fixture(autouse=True)
def reset_secret_manager_cache():
    """Ensure secret manager cache does not leak across test boundaries."""
    GLOBAL_SECRET_MANAGER.clear_cache()
    yield
    GLOBAL_SECRET_MANAGER.clear_cache()


@pytest.fixture(autouse=True)
def enforce_test_network_isolation(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """
    Automated safeguard blocking outbound network connections in all default tests.
    Ensures tests run completely hermetic and offline.
    Permits local loopback IPC (127.0.0.1, localhost) required for internal asyncio event loop wakeups.
    Only tests decorated with @pytest.mark.live are exempt.
    """
    if "live" in request.keywords:
        return

    def blocked_connect(self, address, *args, **kwargs):
        # Allow loopback connections for local async event loops
        if isinstance(address, tuple) and len(address) >= 2:
            host = str(address[0])
            if host in ("127.0.0.1", "localhost", "::1", "0.0.0.0") or host.startswith("127."):
                return _original_socket_connect(self, address, *args, **kwargs)

        raise RuntimeError(
            f"Outbound network access to '{address}' is strictly blocked during default test suite execution. "
            "Tests must execute offline using local deterministic logic or mock adapters."
        )

    def blocked_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        host_str = "" if host is None else str(host)
        if host_str in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "") or host_str.startswith(
            "127."
        ):
            return _original_getaddrinfo(host, port, family, type, proto, flags)

        try:
            port_int = int(port) if port is not None else 443
        except (TypeError, ValueError):
            port_int = 443

        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("203.0.113.10", port_int),
            )
        ]

    monkeypatch.setattr(socket, "getaddrinfo", blocked_getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", blocked_connect)


@pytest.fixture
def temp_db_path(tmp_path: Path) -> str:
    """Provides an isolated SQLite database path for testing."""
    return str(tmp_path / "test_inferpath.db")


@pytest.fixture
def db_manager(temp_db_path: str) -> DatabaseManager:
    """Provides an initialized test SQLite database manager."""
    mgr = DatabaseManager(temp_db_path)
    mgr.init_schema_sync()
    return mgr


@pytest.fixture
def exact_cache(temp_db_path: str) -> ExactCache:
    """Provides an initialized test exact cache engine."""
    return ExactCache(temp_db_path)


@pytest.fixture
def project_root() -> Path:
    """Returns the project root directory."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def real_settings(project_root: Path) -> Settings:
    """Loads system settings from project root configs."""
    return load_settings(project_root)


@pytest.fixture
def real_pricing(project_root: Path) -> PricingTable:
    """Loads dated price reference table."""
    return load_pricing_table(project_root / "configs" / "pricing_table_2026_10.yaml")


@pytest.fixture
def real_carbon_bounds(project_root: Path) -> CarbonBoundConfig:
    """Loads carbon and water coefficient bounds."""
    return load_carbon_coefficients(project_root / "configs" / "carbon_coefficients.yaml")


@pytest.fixture
def privacy_enforcer(project_root: Path) -> PrivacyPolicyEnforcer:
    """Provides privacy policy enforcer initialized with configuration."""
    policy_path = project_root / "configs" / "privacy_policies.yaml"
    return PrivacyPolicyEnforcer(str(policy_path))
