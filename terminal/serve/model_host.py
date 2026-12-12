"""Several models behind one server (opt-in: `server.py --models FILE`).

One process, one port, one API key, and one complete Service per model: each member is built by server.py's own
`_main` from its ordinary run config (so every per-model setting is exactly what a one-model server of that config
would have), with its engine not started.  Only one member owns the GPU at a time.  A switch waits for the running
requests of the member that holds it (never cuts a stream), unloads it, then loads the other one; a failed load brings
the previous member back.

Requests go to the member their JSON "model" names (name or alias, any case); anything else goes to the member that
holds the GPU, whose own model check answers exactly as a one-model server does.  GET routes take `?model=NAME`.
A request for a member that does not hold the GPU gets 409 model_not_loaded unless the models file says
"auto_swap": true, which switches to it first.

The models file:

    {"models": [{"config": "strata-qwen.json"}, {"config": "strata-inkling.json", "args": ["--parallel", "2"]}],
     "default": "qwen3.8-flash-next-iq3_s", "auto_swap": false, "swap_wait_s": 120, "settle_s": 0}

"config" paths are relative to the models file; "args" are server arguments for that member only; "default" is the
member loaded at start (null: none, the first request or POST /v1/load {"model": ...} loads one; absent: the first
member).  Process arguments (--host, --port, --api-key, --offline, ...) apply to every member.
"""
from __future__ import annotations

import io
import ipaddress
import json
import math
import threading
import time
from collections import Counter
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from serve.server_parts.base import V1_V1_ALIASES
from serve.server_parts.http_api import matched_key

FILE_KEYS = {"models", "default", "auto_swap", "swap_wait_s", "settle_s", "api_key_policies", "local_drain_probe"}
MEMBER_KEYS = {"config", "args", "idle_protection_s", "proactive_return_s"}
# server arguments that belong to the process, not to one member
PROCESS_ONLY = {"--models": 1, "--default-model": 1, "--owner-fd": 1, "--ready-file": 1, "--config": 1, "--open": 0,
                "--lazy": 0}
SWITCH_RETRY_S = 5
TEXT_ROUTES = {"/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses"}
INFERENCE_ROUTES = (TEXT_ROUTES - {"/v1/completions"}) | {"/completion"}
KEY_MONITOR_ROUTES = {"/health", "/api/health", "/v1/status"}
AUTOMATIC_RETRY_S = 60


class ModelsFileError(ValueError):
    pass


def _number(raw, key, lo, hi, default):
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not lo <= raw <= hi:
        raise ModelsFileError(f'"{key}" must be a number of seconds in {lo}..{hi}, not {raw!r}')
    return float(raw)


def load_models_file(path) -> dict:
    """The models file, checked: {"models": [{"config": abs path, "args": [...]}, ...], "default", "auto_swap",
    "swap_wait_s", "settle_s"}.  ModelsFileError with the reason for anything else."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise ModelsFileError(f"cannot read the models file {p}: {e}") from None
    if not isinstance(data, dict):
        raise ModelsFileError("the models file must be a JSON object")
    unknown = sorted(set(data) - FILE_KEYS)
    if unknown:
        raise ModelsFileError(f"the models file has unknown keys: {', '.join(unknown)}")
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise ModelsFileError('"models" must be a non-empty list')
    out = []
    for i, m in enumerate(models):
        if not isinstance(m, dict) or not isinstance(m.get("config"), str) or not m["config"].strip():
            raise ModelsFileError(f'models entry {i} needs "config": the path of a run config')
        bad = sorted(set(m) - MEMBER_KEYS)
        if bad:
            raise ModelsFileError(f"models entry {i} has unknown keys: {', '.join(bad)}")
        args = m.get("args", [])
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ModelsFileError(f'models entry {i}: "args" must be a list of strings')
        for a in args:
            if a.split("=", 1)[0] in PROCESS_ONLY or a in ("--host", "--port", "--api-key"):
                raise ModelsFileError(f"models entry {i}: {a} belongs to the whole server, not to one model")
        cfg = Path(m["config"])
        entry = {"config": str(cfg if cfg.is_absolute() else (p.parent / cfg)), "args": list(args)}
        if "idle_protection_s" in m:
            entry["idle_protection_s"] = _number(m["idle_protection_s"], "idle_protection_s", 0, 86400, 0)
        if "proactive_return_s" in m:
            entry["proactive_return_s"] = _number(m["proactive_return_s"], "proactive_return_s", 1, 86400, None)
        out.append(entry)
    default = data.get("default", ...)
    if default is not ... and default is not None and not isinstance(default, str):
        raise ModelsFileError('"default" must be a model name or null')
    auto = data.get("auto_swap", False)
    if not isinstance(auto, bool):
        raise ModelsFileError('"auto_swap" must be true or false')
    policies = data.get("api_key_policies", {})
    if not isinstance(policies, dict):
        raise ModelsFileError("api_key_policies must be an object")
    drain_probe = data.get("local_drain_probe", False)
    if not isinstance(drain_probe, bool):
        raise ModelsFileError("local_drain_probe must be true or false")
    return {"models": out, "default": default, "auto_swap": auto,
             "swap_wait_s": _number(data.get("swap_wait_s"), "swap_wait_s", 0, 3600, 120.0),
             "settle_s": _number(data.get("settle_s"), "settle_s", 0, 600, 0.0),
             "api_key_policies": policies, "local_drain_probe": drain_probe}


def member_argv(argv: list[str], member: dict) -> list[str]:
    """The server arguments one member is built with: the process's own minus the process-only ones, its config,
    --lazy (no engine starts while the members are built) and the member's own "args"."""
    out, skip = [], 0
    for a in argv:
        if skip:
            skip -= 1
            continue
        key = a.split("=", 1)[0]
        if key in PROCESS_ONLY:
            skip = PROCESS_ONLY[key] if "=" not in a else 0
            continue
        out.append(a)
    return [*out, "--config", member["config"], "--lazy", *member["args"]]


class Member:
    def __init__(self, svc, handler_class, closers=(), activate=None, *, idle_protection_s=0, proactive_return_s=None):
        self.svc = svc
        self.name = svc.model
        self.handler_class = handler_class
        self.closers = list(closers)
        self.inflight = 0                               # requests the router handed to this member and not yet back
        self.idle_protection_s = idle_protection_s
        self.proactive_return_s = proactive_return_s
        # the serve settings its run config keeps in modules (server.py _process_state: the family's effort words,
        # env_to_user, engine_ready_s), put back each time this member takes the GPU; one process holds them all
        self.activate = activate or (lambda: None)

    def names(self) -> set[str]:
        return {n.strip().lower() for n in [self.svc.model, *(self.svc.aliases or [])] if isinstance(n, str) and n.strip()}


class SwitchError(Exception):
    """A switch that did not happen: the HTTP status, a code and the sentence."""

    def __init__(self, status: int, code: str, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.status, self.code, self.retry_after = status, code, retry_after


@dataclass(frozen=True)
class KeyPolicy:
    switch: str
    models: frozenset[str] | None
    timeout_s: float | None


class ModelHost:
    """The members and which one holds the GPU.  `active` is the member that owns the cards (loaded, loading, or
    unloaded by its own idle timer); `switching` the member a switch is bringing up."""

    def __init__(self, members: list[Member], *, default=..., auto_swap: bool = False, swap_wait_s: float = 120.0,
                 settle_s: float = 0.0, api_key_policies=None, local_drain_probe=False, clock=time.monotonic):
        if not members:
            raise ModelsFileError("no models")
        self.members: list[Member] = []
        seen: dict[str, str] = {}
        for m in members:
            for n in m.names():
                if n in seen:
                    raise ModelsFileError(f"two models answer to the name {n!r} ({seen[n]} and {m.name})")
                seen[n] = m.name
            self.members.append(m)
        keys = {tuple(sorted(_keys(m.svc.api_key))) for m in members}
        if len(keys) > 1:
            raise ModelsFileError("every model must use the same API key(s): give the key to the server "
                                  "(--api-key / STRATA_API_KEY), not in one model's config")
        if default is ...:
            default = self.members[0].name
        if default is not None and self.find(default) is None:
            raise ModelsFileError(f"default model {default!r} is not in the models file "
                                  f"({', '.join(m.name for m in self.members)})")
        self.default = self.find(default).name if default is not None else None
        self.policies = self._key_policies({} if api_key_policies is None else api_key_policies, keys.pop())
        self.local_drain_probe = local_drain_probe
        self.admission_enabled = bool(self.policies or local_drain_probe or
                                      any(m.idle_protection_s or m.proactive_return_s is not None for m in members))
        for m in members:
            if m.proactive_return_s is not None and (
                    not self.default or m.proactive_return_s < m.idle_protection_s):
                raise ModelsFileError("proactive_return_s needs a default model and must be at least idle_protection_s")
        self.auto_swap, self.swap_wait_s, self.settle_s = auto_swap, swap_wait_s, settle_s
        self.clock = clock
        self.cond = threading.Condition()
        self.active: str | None = None
        self.switching: str | None = None
        self.last_switch: dict = {}
        self.idle_since: float | None = None
        self.protected_inflight = 0
        self.retry_automatic_at = 0.0
        self.admission = Counter()
        self.closing = False
        self.automatic_worker: threading.Thread | None = None
        self.proactive_worker: threading.Thread | None = None

    def _key_policies(self, raw, keys) -> dict[str, KeyPolicy]:
        if not isinstance(raw, dict):
            raise ModelsFileError("api_key_policies must map configured API keys to policy objects")
        policies = {}
        for i, (key, row) in enumerate(raw.items(), 1):
            label = f"api_key_policies entry {i}"          # configuration errors must never print keys
            if key not in keys:
                raise ModelsFileError(f"{label} must refer to an existing server API key")
            if not isinstance(row, dict) or set(row) - {"switch", "models", "timeout_s"}:
                raise ModelsFileError(f"{label} expects switch, models and optional timeout_s")
            mode = row.get("switch", "never")
            if mode not in ("always", "when_idle", "never"):
                raise ModelsFileError(f"{label}: switch must be always, when_idle or never")
            names = row.get("models")
            if names is not None and (not isinstance(names, list) or not names or
                                      any(self.find(name) is None for name in names)):
                raise ModelsFileError(f"{label}: models must list configured model names or aliases")
            policies[key] = KeyPolicy(mode, None if names is None else frozenset(self.find(name).name for name in names),
                                      _number(row.get("timeout_s"), "timeout_s", 1, 600, None))
        return policies

    # ------------------------------------------------------------------ lookup
    def find(self, name) -> Member | None:
        if not isinstance(name, str) or not name.strip():
            return None
        n = name.strip().lower()
        return next((m for m in self.members if n in m.names()), None)

    def member(self, name: str) -> Member:
        return next(m for m in self.members if m.name == name)

    def current(self) -> Member:
        """The member a request without a model of its own goes to: the one a switch brings up, else the GPU's owner,
        else the default one, else the first."""
        name = self.switching or self.active or self.default
        return self.member(name) if name else self.members[0]

    def route(self, asked, *, strict: bool = False) -> Member:
        member = self.find(asked)
        if member is not None:
            return member
        current = self.current()
        if strict and asked is not None and current.svc.strict_model:
            raise SwitchError(404, "model_not_found", f"model {asked!r} is not one of this server's models")
        return current

    # ------------------------------------------------------------------ admission
    def admit(self, m: Member, deadline_s: float | None = None, *, mode="always", protected=True) -> None:
        """Before a request goes to member m: count it in, or raise SwitchError.  A request for the member a switch is
        bringing up waits for it; one for any other member is refused while a switch runs."""
        deadline = time.monotonic() + (deadline_s if deadline_s is not None else self.swap_wait_s + 1800.0)
        while True:
            with self.cond:
                if self.closing:
                    raise SwitchError(503, "server_draining", "the model host is draining")
                if mode != "always":
                    self._admit_automation(m, mode)
                    return
                while self.switching is not None:
                    if self.switching != m.name:
                        raise SwitchError(503, "model_switching",
                                          f"the server is switching to {self.switching}; retry shortly",
                                          retry_after=SWITCH_RETRY_S)
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise SwitchError(503, "model_switching", f"{m.name} is still loading; retry shortly",
                                          retry_after=SWITCH_RETRY_S)
                    self.cond.wait(min(1.0, left))
                if self.active in (None, m.name):
                    if self.active is None:
                        m.activate()
                        self.idle_since = self.clock()
                    self.active = m.name
                    m.inflight += 1
                    if protected:
                        self.protected_inflight += 1
                        self.idle_since = None
                    return
                if not self.auto_swap:
                    raise SwitchError(409, "model_not_loaded",
                                      f'model {m.name} is configured but not loaded ({self.active} is); load it with '
                                      f'POST /v1/load {{"model": "{m.name}"}}')
            self.switch(m.name, reason="interactive")    # auto_swap: this request brings its model up, then goes in

    def _admit_automation(self, m: Member, mode: str) -> None:
        # Caller holds cond. Neither the readiness check nor the reservation can race a switch.
        if self.switching or self.closing:
            self.admission["busy"] += 1
            raise SwitchError(409, "model_busy", "the model host is switching or draining")
        resident = self.member(self.active) if self.active is not None else None
        if resident is m and m.svc.loaded() and not m.svc._vision_down():
            if m.inflight:
                self.admission["busy"] += 1
                raise SwitchError(409, "model_busy", f"{m.name} already has work running or queued")
            m.inflight += 1
            self.admission["admitted"] += 1
            return
        if mode == "when_idle" and self.auto_swap and self._eligible(resident):
            self._start_automatic(m, resident, "automation")
            self.admission["warming"] += 1
            raise SwitchError(409, "model_not_loaded", f"{m.name} is warming for a later request")
        self.admission["not_resident"] += 1
        self.admission["switch_denied"] += 1
        if resident and (resident.inflight or self._protection_left(resident) > 0) and mode == "when_idle":
            self.admission["busy"] += 1
            raise SwitchError(409, "model_busy", "the resident model still has work or idle protection")
        raise SwitchError(409, "model_not_loaded", f"{m.name} is not ready as the resident model")

    def leave(self, m: Member, *, protected=True) -> None:
        with self.cond:
            m.inflight -= 1
            if protected:
                self.protected_inflight -= 1
                if not self.protected_inflight:
                    self.idle_since = self.clock()
            self.cond.notify_all()

    def _protection_left(self, resident: Member) -> float:
        if self.protected_inflight:
            return resident.idle_protection_s
        if self.idle_since is None:
            return 0
        return max(0, resident.idle_protection_s - (self.clock() - self.idle_since))

    def _eligible(self, resident: Member | None) -> bool:
        return (not self.closing and self.switching is None and self.automatic_worker is None and
                self.clock() >= self.retry_automatic_at and
                (resident is None or (not resident.inflight and self._protection_left(resident) <= 0)))

    def _start_automatic(self, target: Member, resident: Member | None, reason: str) -> None:
        # Commit while holding cond. A later arrival sees switching instead of starting a competing load.
        old = resident if resident is not target else None
        self.switching = target.name
        self.cond.notify_all()

        def warm():
            try:
                self._finish_switch(target, old, 0, time.monotonic(), reason)
            except SwitchError as error:
                print(f"[strata] models: {reason} switch failed ({error.code})", flush=True)
            finally:
                with self.cond:
                    self.automatic_worker = None
                    self.cond.notify_all()

        self.automatic_worker = threading.Thread(target=warm, name="strata-model-warm", daemon=True)
        self.automatic_worker.start()

    def maybe_return(self) -> bool:
        with self.cond:
            resident = self.member(self.active) if self.active is not None else None
            if (not self.auto_swap or resident is None or resident.name == self.default or
                    resident.proactive_return_s is None or self.idle_since is None or not self._eligible(resident) or
                    self.clock() - self.idle_since < resident.proactive_return_s):
                return False
            self._start_automatic(self.member(self.default), resident, "proactive")
            return True

    def start_proactive(self) -> None:
        if not self.auto_swap or not any(m.proactive_return_s is not None for m in self.members):
            return

        def run():
            with self.cond:
                while not self.closing:
                    self.maybe_return()
                    self.cond.wait(1.0)

        self.proactive_worker = threading.Thread(target=run, name="strata-model-return", daemon=True)
        self.proactive_worker.start()

    # ------------------------------------------------------------------ switching
    def _drain(self, member: Member, deadline: float) -> None:
        with self.cond:
            while member.inflight:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise SwitchError(409, "model_busy", f"{member.name} still has {member.inflight} request(s) "
                                      "running or queued; try again after they finish")
                self.cond.wait(min(0.25, left))

    def _release(self, member: Member, wait_s: float = 0.0) -> str:
        try:
            result = member.svc.unload_waiting(wait_s) if wait_s else member.svc.unload()
        except (OSError, RuntimeError) as exc:
            raise SwitchError(503, "model_unload_failed", f"{member.name} could not unload: {exc}",
                              retry_after=SWITCH_RETRY_S) from exc
        if result == "busy":
            raise SwitchError(409, "model_busy", f"{member.name} is busy; try again when it has finished")
        if result not in ("unloaded", "not loaded", "asleep"):
            raise SwitchError(503, "model_unload_failed", f"{member.name} did not unload ({result})",
                              retry_after=SWITCH_RETRY_S)
        return result

    def switch(self, name: str, wait_s: float | None = None, *, reason="manual") -> dict:
        """Make member `name` the one that holds the GPU and load it.  -> {"status": "loaded", "model", "from",
        "seconds"}; SwitchError when it cannot (busy, another switch, a load that failed: the previous member is
        loaded back first)."""
        target = self.find(name)
        if target is None:
            raise SwitchError(404, "model_not_found", f"model {name!r} is not one of this server's models")
        wait_s = self.swap_wait_s if wait_s is None else max(0.0, wait_s)
        t0 = time.monotonic()
        with self.cond:
            while self.switching == target.name:      # the same switch is already on its way: wait for its outcome
                self.cond.wait(1.0)
            if self.closing:
                raise SwitchError(503, "server_draining", "the model host is draining")
            if self.switching is not None:
                raise SwitchError(409, "model_switching", f"the server is already switching to {self.switching}",
                                  retry_after=SWITCH_RETRY_S)
            old = self.member(self.active) if self.active not in (None, target.name) else None
            self.switching = target.name
            self.cond.notify_all()
        return self._finish_switch(target, old, wait_s, t0, reason)

    def _finish_switch(self, target: Member, old: Member | None, wait_s: float, t0: float, reason: str) -> dict:
        deadline = time.monotonic() + wait_s
        automatic = reason in ("automation", "proactive")
        ok = False
        try:
            if old is not None:
                self._drain(old, deadline)
                r = self._release(old, max(0.0, deadline - time.monotonic()))
                print(f"[strata] models: {old.name} {r} ({time.monotonic() - t0:.1f} s)", flush=True)
                if self.settle_s:
                    time.sleep(self.settle_s)
            try:
                target.activate()
                target.svc.load()
            except Exception as e:                      # noqa: BLE001 - every failure takes the rollback below
                self._rollback(target, old, e)
            ok = True
        finally:
            with self.cond:
                self.switching = None
                if ok:
                    self.active = target.name
                    if old is not None or self.idle_since is None:
                        self.idle_since = self.clock()
                elif automatic:
                    self.retry_automatic_at = self.clock() + AUTOMATIC_RETRY_S
                    self.last_switch["reason"] = reason
                if ok:
                    out = {"status": "loaded", "model": target.name, "from": old.name if old else None,
                           "seconds": round(time.monotonic() - t0, 2)}
                    if self.admission_enabled:
                        out["reason"] = reason
                    self.last_switch = {**out, "at": time.time()}
                self.cond.notify_all()
        suffix = f" ({reason})" if self.admission_enabled else ""
        print(f"[strata] models: {target.name} loaded{f' (was {old.name})' if old else ''} in {out['seconds']} s{suffix}",
              flush=True)
        return out

    def _rollback(self, target: Member, old: Member | None, e: Exception):
        print(f"[strata] models: {target.name} could not be loaded ({e})", flush=True)
        back = None
        pending = None
        try:
            self._release(target)
        except SwitchError as cleanup:
            # Keep ownership even if the child is unusable; a later switch must retry its teardown.
            pending = target.name
            print(f"[strata] models: {cleanup}", flush=True)
        if pending is None and old is not None:
            try:
                old.activate()
                old.svc.load()
                back = old.name
            except Exception as e2:                     # noqa: BLE001
                print(f"[strata] models: {old.name} could not be loaded again either ({e2})", flush=True)
                try:
                    self._release(old)
                except SwitchError as cleanup:
                    pending = old.name
                    print(f"[strata] models: {cleanup}", flush=True)
        with self.cond:
            self.active = pending or back
            self.last_switch = {"status": "failed", "model": target.name, "error": str(e), "back": back,
                                "at": time.time()}
        detail = (f"; {pending} still needs to finish unloading" if pending else
                  f"; {back} is loaded again" if back else "; no model is loaded")
        raise SwitchError(503, "model_load_failed", f"{target.name} could not be loaded: {e}"
                          + detail, retry_after=SWITCH_RETRY_S if pending else None) from e

    def unload(self, name: str, wait_s: float = 0.0) -> str:
        """POST /v1/unload {"model": name}: the member's own unload; it keeps the GPU's ownership only while loaded."""
        m = self.find(name)
        if m is None:
            raise SwitchError(404, "model_not_found", f"model {name!r} is not one of this server's models")
        with self.cond:
            if self.switching is not None:
                raise SwitchError(409, "model_switching", f"the server is switching to {self.switching}",
                                  retry_after=SWITCH_RETRY_S)
            if self.active != m.name:
                return "not loaded"
            self.switching = m.name
        deadline = time.monotonic() + wait_s
        try:
            self._drain(m, deadline)
            result = self._release(m, max(0.0, deadline - time.monotonic()))
            with self.cond:
                self.active = None
                self.idle_since = None
            return result
        finally:
            with self.cond:
                self.switching = None
                self.cond.notify_all()

    # ------------------------------------------------------------------ status
    def model_list(self) -> list[dict]:
        data = []
        for m in self.members:
            entries = m.svc.model_list() or [{"id": m.name, "object": "model", "owned_by": "strata"}]
            state = ("loading" if self.switching == m.name else
                     "loaded" if self.active == m.name and m.svc.loaded() else "unloaded")
            for e in entries:
                if e.get("id") == m.name or e.get("alias_of") == m.name:     # not the image model a config may add
                    e = {**e, "status": {"value": state}}
                data.append(e)
        return data

    def status(self) -> dict:
        with self.cond:
            resident = self.member(self.active) if self.active is not None else None
            idle_s = self.clock() - self.idle_since if self.idle_since is not None and not self.protected_inflight else None
            proactive_in = None
            if (self.auto_swap and resident is not None and resident.name != self.default and
                    resident.proactive_return_s is not None and idle_s is not None):
                proactive_in = max(0, resident.proactive_return_s - idle_s, self.retry_automatic_at - self.clock())
            return {"active": self.active, "switching": self.switching, "default": self.default,
                    "auto_swap": self.auto_swap, "models": [m.name for m in self.members],
                    "last_switch": self.last_switch, "admission": dict(self.admission),
                    "inflight": {m.name: m.inflight for m in self.members},
                    "protected_inflight": self.protected_inflight, "idle_s": idle_s,
                    "protection_remaining_s": self._protection_left(resident) if resident is not None else 0,
                    "automation_can_switch": self.auto_swap and self._eligible(resident),
                    "proactive_return_in_s": proactive_in}

    def drain_status(self) -> dict:
        with self.cond:
            svc = self.current().svc
            with svc.status_lock:
                queued = svc.status.get("queued", 0)
                busy = svc.status.get("busy") or any(m.inflight for m in self.members)
            return {"live": {"state": "switching" if self.switching else "busy" if busy else "idle", "queued": queued}}

    def close(self) -> None:
        self.begin_drain()
        with self.cond:
            workers = self.automatic_worker, self.proactive_worker
        for worker in workers:
            if worker is not None:
                worker.join()
        for m in self.members:
            for close in m.closers:
                try:
                    close()
                except Exception as e:                  # noqa: BLE001 - the other members still close
                    print(f"[strata] models: closing {m.name}: {e}", flush=True)

    def begin_drain(self) -> None:
        with self.cond:
            self.closing = True
            self.cond.notify_all()


def _keys(key) -> list[str]:
    if not key:
        return []
    if isinstance(key, (list, tuple)):
        return [str(k) for k in key]
    return [k.strip() for k in str(key).split(",") if k.strip()]


def make_router_handler(host: ModelHost, bad_body=Exception):
    """The HTTP handler of a models server: reads the request line and headers with the first member's handler (its
    Host check, its limits), picks the member, and lets that member's own handler answer the request."""
    base = host.members[0].handler_class

    class Router(BaseHTTPRequestHandler):
        timeout = getattr(base, "timeout", None)
        protocol_version = "HTTP/1.0"

        def log_message(self, fmt, *args):
            pass

        def _delegate(self, member: Member, parsed=None, body: bytes | None = None):
            cls = member.handler_class
            d = cls.__new__(cls)
            for k in ("request", "client_address", "server", "connection", "rfile", "wfile"):
                setattr(d, k, getattr(self, k))
            d.close_connection = True
            d.answer_started = False
            if parsed is not None:
                for k in ("raw_requestline", "requestline", "command", "path", "request_version", "headers"):
                    setattr(d, k, getattr(parsed, k))
            if body is not None:                        # the body the router read, handed over from memory
                d.rfile = io.BytesIO(body)
                for h in ("Transfer-Encoding", "Content-Length"):
                    del d.headers[h]
                d.headers["Content-Length"] = str(len(body))
            return d

        def handle(self):
            self.close_connection = True
            p = self._delegate(host.current())
            p.raw_requestline = p.rfile.readline(65537)
            if len(p.raw_requestline) > 65536:
                p.requestline, p.request_version, p.command = "", "", ""
                p.send_error(414)
                return
            if not p.raw_requestline:
                return
            if not p.parse_request():                   # the member's own check (Host header, malformed lines)
                return
            try:
                self._route(p)
            finally:
                try:
                    p.wfile.flush()
                except OSError:
                    pass

        def _dispatch(self, d):
            method = getattr(d, "do_" + d.command, None)
            if method is None:
                d.send_error(501, f"Unsupported method ({d.command!r})")
                return
            method()
            d._drain_body()

        def _route(self, p):
            path = p.path.split("?")[0].rstrip("/")
            path = V1_V1_ALIASES.get(path, path)
            query = parse_qs(urlsplit(p.path).query)
            if p.command == "POST":
                if not p._authorized():
                    p._drain_body()                    # deliver the 401 even when the client is still uploading
                    return
                policy = host.policies.get(p.key_id)
                no_swap = any(value.strip().lower() == "false"
                              for value in p.headers.get_all("X-Strata-Allow-Swap", []))
                mode = "never" if no_swap else policy.switch if policy else "always"
                restricted = policy is not None or no_swap
                if restricted and path not in INFERENCE_ROUTES:
                    self._policy_denied(p, path, "this client is not allowed to perform that operation")
                    p._drain_body()
                    return
                if restricted and p._foreign_page():
                    p._drain_body()
                    return
                try:
                    body = p._body()
                except bad_body as e:
                    p._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})
                    return
                try:
                    req = json.loads(body or b"{}")
                except ValueError:
                    req = None
                asked = req.get("model") if isinstance(req, dict) else None
                if restricted and isinstance(req, dict) and req.get("strata_mcp") is True:
                    self._policy_denied(p, path, "this client is not allowed to invoke server-side MCP tools")
                    return
                if restricted and path == "/completion" and asked is None:
                    asked = (query.get("model") or [None])[0]  # raw /completion has no model field
                if path in ("/load", "/unload", "/v1/load", "/v1/unload"):
                    self._load_unload(p, path, req, asked)
                    return
                try:
                    if restricted and asked is None:
                        raise SwitchError(400, "model_required", "this client must specify a model")
                    if restricted:
                        m = host.find(asked)
                        if m is None:
                            raise SwitchError(404, "model_not_found", "this model is not configured")
                        if policy and policy.models is not None and m.name not in policy.models:
                            self._policy_denied(p, path, "this client is not allowed to use that model")
                            return
                    else:
                        m = host.route(asked, strict=path in TEXT_ROUTES)
                    protected = not restricted and path in INFERENCE_ROUTES | {"/v1/images/generations"} \
                        and path != "/v1/messages/count_tokens"
                    host.admit(m, mode=mode, protected=protected)
                except SwitchError as e:
                    self._refuse(p, path, e, no_retry=restricted)
                    return
                try:
                    delegate = self._delegate(m, p, body)
                    if restricted:
                        delegate.no_retry = True
                    if policy and policy.timeout_s is not None:
                        delegate.request_deadline = time.monotonic() + policy.timeout_s
                    if mode != "always":
                        m.svc.request_trace.resident_only = True
                    self._dispatch(delegate)
                finally:
                    if mode != "always":
                        m.svc.request_trace.resident_only = False
                    host.leave(m, protected=protected)
                return
            if p.command == "GET" and (path in ("/v1/models", "/models") or path.startswith(("/v1/models/", "/models/"))):
                if path.startswith("/v1/") and p._foreign_page(body=False):
                    return
                if not p._authorized():
                    return
                with host.cond:
                    data = host.model_list()
                    catalog = {"object": "list", "data": data, "active": host.active, "switching": host.switching,
                               "last_switch": host.last_switch}
                    if host.admission_enabled:
                        catalog["host"] = host.status()
                if path in ("/v1/models", "/models"):
                    p._json(200, catalog)
                    return
                asked = unquote(path[len("/v1/models/" if path.startswith("/v1/") else "/models/"):])
                item = next((x for x in data if x.get("id") == asked), None)
                if item is None:
                    p._json(404, {"error": {"message": f"The model '{asked}' does not exist",
                                            "type": "invalid_request_error", "param": "model", "code": "model_not_found"}})
                else:
                    p._json(200, item)
                return
            if host.policies and p.command != "OPTIONS":
                # With scoped credentials, delegate only harmless reads. Otherwise a new admin route
                # could silently become callable by an automation key.
                auth = p.headers.get("Authorization", "")
                given = auth[7:].strip() if auth.lower().startswith("bearer ") else p.headers.get("x-api-key", "")
                if matched_key(given, host.current().svc.api_key) in host.policies and (
                        p.command != "GET" or path not in KEY_MONITOR_ROUTES):
                    self._policy_denied(p, path, "this client is not allowed to perform that operation")
                    return
            if (host.local_drain_probe and path == "/metrics" and p.command == "GET" and
                    "Authorization" not in p.headers and "x-api-key" not in p.headers and
                    ipaddress.ip_address(p.client_address[0]).is_loopback):
                p._json(200, host.drain_status())        # no history or request data in the maintenance probe
                return
            m = host.find((query.get("model") or [None])[0]) or host.current()
            self._dispatch(self._delegate(m, p))

        def _policy_denied(self, p, path, message):
            with host.cond:
                host.admission["policy_denied"] += 1
            self._refuse(p, path, SwitchError(403, "client_policy_denied", message), no_retry=True)

        def _refuse(self, p, path, e: SwitchError, *, no_retry=False):
            error = {"type": "server_error" if e.status >= 500 else "invalid_request_error", "code": e.code,
                     "message": str(e)}
            if path == "/v1/responses":
                body = {"error": {**error, "param": None}}
            else:
                body = {"error": error}
            p._json(e.status, body, retry_after=e.retry_after,
                    headers={"x-should-retry": "false"} if no_retry else None)

        def _load_unload(self, p, path, req, asked):
            if p._foreign_page():
                return
            if not p._own_page("the model can be loaded or unloaded"):
                return
            if not isinstance(req, dict):
                p._json(400, {"error": {"message": "send a JSON object"}})
                return
            name = host.current().name if asked is None else asked
            try:
                wait = parse_qs(urlsplit(p.path).query).get("wait", [None])[0]
                wait_s = float(wait) if wait not in (None, "", "0") else 0.0
                if not math.isfinite(wait_s) or not 0 <= wait_s <= 3600:
                    raise ValueError("invalid wait")
                if path.endswith("/load"):
                    out = host.switch(name, wait_s=wait_s or None)
                    m = host.member(out["model"])
                    p._json(200, {**out, **m.svc.v1_status()})
                else:
                    r = host.unload(name, wait_s)
                    p._json(200, {"status": r, "model": host.find(name).name})
            except SwitchError as e:
                self._refuse(p, path, e)
            except ValueError:
                p._json(400, {"error": {"type": "invalid_request_error", "message": "wait must be a number of seconds"}})

    return Router
