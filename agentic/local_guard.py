"""Block every network connection that would leave this machine while the agent runs.

Inputs: Python audit events (PEP 578) raised by this process.
Created: 2026-12-22
Limits: covers this Python process only. A separate program (for example a local model server) needs an
outbound firewall rule; see docs/local_triage_agent.md.
"""
from __future__ import annotations

import ipaddress
import sys

_ADDRESS_EVENTS = {"socket.connect", "socket.sendto", "socket.sendmsg"}
_PROCESS_EVENTS = {"subprocess.Popen", "os.system", "os.posix_spawn", "os.exec"}
_active: list["LocalOnly"] = []
_installed = False


class EgressBlocked(PermissionError):
    """The agent tried to reach something that is not this machine."""


def is_loopback(host) -> bool:
    text = host.decode("ascii", "replace") if isinstance(host, bytes) else str(host)
    if text == "localhost":
        return True
    try:
        return ipaddress.ip_address(text.split("%")[0]).is_loopback
    except ValueError:
        return False


def _target(event: str, args: tuple):
    """The host an audit event wants to reach; None when it is not a network address."""
    if event == "socket.getaddrinfo":
        return args[0]
    address = args[1] if event in _ADDRESS_EVENTS and len(args) > 1 else None
    return address[0] if isinstance(address, tuple) and address else None


def _hook(event: str, args: tuple) -> None:
    if not _active:
        return
    if event in _PROCESS_EVENTS:
        _active[-1].refuse(event)
    host = _target(event, args)
    if host is not None:
        _active[-1].check(host)


class LocalOnly:
    """Context manager: loopback passes and is counted, anything else raises :class:`EgressBlocked`."""

    def __init__(self):
        self.loopback_calls = 0
        self.blocked: list[str] = []

    def __enter__(self) -> "LocalOnly":
        global _installed
        if not _installed:  # audit hooks cannot be removed, so one is installed and it reads _active
            sys.addaudithook(_hook)
            _installed = True
        _active.append(self)
        return self

    def __exit__(self, *_exc) -> None:
        _active.remove(self)

    def refuse(self, what: str) -> None:
        self.blocked.append(what)
        raise EgressBlocked(f"the local triage agent may not use {what}; no data may leave this machine")

    def check(self, host) -> None:
        if not is_loopback(host):
            self.refuse(f"network address {host!r}")
        self.loopback_calls += 1

    def assert_clean(self) -> None:
        """Libraries can swallow the refusal (urllib wraps it), so the run also stops here."""
        if self.blocked:
            raise EgressBlocked(f"the run tried to leave this machine: {self.blocked[0]}")

    def summary(self) -> dict:
        return {"blocked_attempts": len(self.blocked), "loopback_calls": self.loopback_calls}
