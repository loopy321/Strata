"""Native model-host admission and idle protection, using the GPU-free HTTP fixtures."""
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from serve import model_host as mh, test_server as fixtures
from serve.server import EngineDied, MockEngine
from serve.test_model_host import Base, member


ADMIN = {"Authorization": "Bearer interactive-test-key"}
IDLE = {"Authorization": "Bearer idle-test-key"}
NEVER = {"x-api-key": "resident-test-key"}
KEYS = ["interactive-test-key", "idle-test-key", "resident-test-key"]
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jK8UAAAAASUVORK5CYII="


class Admission(Base):
    def setup_host(self, *, auto_swap=True, proactive=None, timeout=None, local_drain_probe=False):
        self.fast = member("fast", "door.", key=KEYS, aliases=["vision"])
        self.medium = member("medium", "calendar.", key=KEYS)
        self.deep = member("deep", "answer.", key=KEYS, aliases=["deep-old"])
        self.medium.idle_protection_s = 10
        self.deep.idle_protection_s = 15
        self.deep.proactive_return_s = proactive
        self.now = 100.0
        self.start([self.fast, self.medium, self.deep], default="fast", auto_swap=auto_swap, clock=lambda: self.now,
                   local_drain_probe=local_drain_probe,
                   api_key_policies={"idle-test-key": {"switch": "when_idle", "models": ["vision"], "timeout_s": timeout},
                                     "resident-test-key": {"switch": "never", "models": ["fast"]}})
        self.addCleanup(self.host.close)

    def expect_error(self, reply, status, code):
        self.assertEqual((reply[0], reply[1].get("error", {}).get("code")), (status, code))
        self.assertEqual(reply[2].get("x-should-retry"), "false")

    def wait_automatic(self):
        with self.host.cond:
            self.assertTrue(self.host.cond.wait_for(lambda: self.host.automatic_worker is None, 5))

    def test_resident_only_text_and_images_never_start_an_engine(self):
        self.setup_host()
        self.expect_error(self.chat("fast", headers=NEVER), 409, "model_not_loaded")
        self.assertEqual(self.fast.svc.engine.starts, 0)
        with tempfile.TemporaryDirectory() as directory:
            self.fast.svc.vision = fixtures.ImageMarkers.FakeVision(directory)
            image = {"model": "vision", "messages": [{"role": "user", "content": [
                {"type": "text", "text": "What is pictured?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG}},
            ]}], "max_tokens": 16}
            with patch.object(self.fast.svc.vision, "encode", wraps=self.fast.svc.vision.encode) as encode:
                for resident in ("medium", "deep"):
                    self.assertEqual(self.chat(resident, headers=ADMIN)[0], 200)
                    self.expect_error(self.request("/v1/chat/completions", image, NEVER), 409, "model_not_loaded")
                    self.assertEqual(self.host.active, resident)
                encode.assert_not_called()
                self.assertEqual(self.chat("fast", headers=ADMIN)[0], 200)
                self.assertEqual(self.chat("vision", headers=NEVER)[0], 200)
                self.assertEqual(self.request("/v1/chat/completions", image, NEVER)[0], 200)
                encode.assert_called_once()
                self.assertEqual(self.fast.svc.engine.starts, 1)
        self.assertEqual(self.host.status()["admission"]["admitted"], 2)

    def test_scoped_key_cannot_override_identity_or_use_management(self):
        self.setup_host()
        for path in ("/v1/load", "/unload", "/v1/unload", "/load", "/config", "/settings", "/slots/0",
                     "/v1/vram", "/v1/images/generations"):
            with self.subTest(path=path):
                self.expect_error(self.request(path, {"model": "fast"}, IDLE), 403, "client_policy_denied")
        self.expect_error(self.request("/config", headers=IDLE), 403, "client_policy_denied")
        self.expect_error(self.request("/v1/chat/completions", {"model": "fast", "strata_mcp": True}, IDLE),
                          403, "client_policy_denied")
        self.expect_error(self.chat("deep-old", headers={**IDLE, "X-Strata-Allow-Swap": "true"}),
                          403, "client_policy_denied")
        self.expect_error(self.chat(None, headers=IDLE), 400, "model_required")
        self.expect_error(self.chat("fake", headers=IDLE), 404, "model_not_found")
        self.expect_error(self.request("/v1/chat/completions",
                                       {"model": "fast", "allow_swap": True, "switch": "always"},
                                       {**NEVER, "X-Strata-Allow-Swap": "true"}), 409, "model_not_loaded")
        self.assertEqual(self.request("/v1/models")[0], 401)
        self.assertEqual(self.request("/v1/chat/completions", {"model": "fast", "messages": [
            {"role": "user", "content": "x" * 256_000},
        ]})[0], 401)
        self.assertEqual(self.request("/v1/models", headers=IDLE)[0], 200)
        self.assertIsNone(self.host.active)

    def test_registry_without_admission_preserves_catalog_and_load_fields(self):
        self.start([member("fast", "ok")])
        code, loaded, _ = self.request("/v1/load", {"model": "fast"})
        self.assertEqual(code, 200)
        self.assertNotIn("reason", loaded)
        code, catalog, _ = self.request("/v1/models")
        self.assertEqual(code, 200)
        self.assertEqual(set(catalog), {"object", "data", "active", "switching", "last_switch"})
        self.assertEqual(set(catalog["last_switch"]), {"status", "model", "from", "seconds", "at"})

    def test_header_can_only_reduce_permission_and_auto_swap_is_upper_bound(self):
        self.setup_host(auto_swap=False)
        self.assertEqual(self.request("/v1/load", {"model": "deep"}, ADMIN)[0], 200)
        self.now += 20
        self.expect_error(self.chat("fast", headers=IDLE), 409, "model_not_loaded")
        self.expect_error(self.chat("fast", headers={**ADMIN, "X-Strata-Allow-Swap": "false"}),
                          409, "model_not_loaded")
        self.assertEqual(self.host.active, "deep")

    def test_idle_protection_resets_on_inference_but_not_monitoring_or_refusal(self):
        self.setup_host()
        self.assertEqual(self.chat("deep", headers=ADMIN)[0], 200)
        self.now += 14
        self.expect_error(self.chat("fast", headers=IDLE), 409, "model_busy")
        self.assertEqual(self.request("/health", headers=IDLE)[0], 200)
        self.assertEqual(self.request("/metrics", headers=ADMIN)[0], 200)
        catalog = self.request("/v1/models", headers=IDLE)[1]
        self.assertEqual(catalog["host"]["protection_remaining_s"], 1)
        self.assertEqual(self.chat("deep-old", headers=ADMIN)[0], 200)
        self.now += 14
        self.expect_error(self.chat("fast", headers=IDLE), 409, "model_busy")
        self.now += 1
        self.expect_error(self.chat("fast", headers={**IDLE, "X-Strata-Allow-Swap": "false"}), 409, "model_not_loaded")
        self.expect_error(self.chat("fast", headers=IDLE), 409, "model_not_loaded")
        self.wait_automatic()
        self.assertEqual(self.host.active, "fast")
        self.assertEqual(self.host.last_switch["reason"], "automation")
        self.assertEqual(self.chat("fast", headers=IDLE)[0], 200)
        self.assertFalse(self.deep.svc.engine.running)

    def test_active_queued_and_transition_requests_are_not_evicted(self):
        self.setup_host()
        self.host.switch("deep")
        entered, release = threading.Event(), threading.Event()
        generate = self.deep.svc.engine.generate

        def gated_generate(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(5))
            yield from generate(*args, **kwargs)

        with patch.object(self.deep.svc.engine, "generate", gated_generate), ThreadPoolExecutor(3) as pool:
            try:
                active = pool.submit(self.chat, "deep", headers=ADMIN)
                self.assertTrue(entered.wait(5))
                queued = pool.submit(self.chat, "deep", headers=ADMIN)
                with self.host.cond:
                    # notify is not needed for admission; periodically recheck the fixture's queued reservation.
                    self.host.cond.wait_for(lambda: self.deep.inflight == 2, 2)
                    self.assertEqual(self.deep.inflight, 2)
                self.now += 30
                self.expect_error(self.chat("fast", headers=IDLE), 409, "model_busy")
                switching = pool.submit(self.host.switch, "medium")
                with self.host.cond:
                    self.assertTrue(self.host.cond.wait_for(lambda: self.host.switching == "medium", 5))
                self.expect_error(self.chat("fast", headers=IDLE), 409, "model_busy")
                self.assertEqual(self.fast.svc.engine.starts, 0)
            finally:
                release.set()
            self.assertEqual((active.result(5)[0], queued.result(5)[0], switching.result(5)["model"]),
                             (200, 200, "medium"))

    def test_proactive_uses_same_lock_and_respects_config(self):
        self.setup_host(proactive=30)
        self.host.switch("deep")
        self.now += 29
        self.assertFalse(self.host.maybe_return())
        self.now += 1
        self.host.admit(self.deep)
        self.assertFalse(self.host.maybe_return())      # interactive reservation won before switch committed
        self.host.leave(self.deep)
        self.assertFalse(self.host.maybe_return())      # protected idle window restarted
        self.now += 30
        entered, release = threading.Event(), threading.Event()
        load = self.fast.svc.load

        def gated_load():
            self.assertFalse(self.deep.svc.engine.running)
            entered.set()
            self.assertTrue(release.wait(5))
            return load()

        with patch.object(self.fast.svc, "load", gated_load):
            try:
                self.assertTrue(self.host.maybe_return())
                self.assertTrue(entered.wait(5))
                self.expect_error(self.chat("fast", headers=IDLE), 409, "model_busy")
                self.assertEqual(self.chat("deep", headers=ADMIN)[0], 503)
            finally:
                release.set()
            self.wait_automatic()
        self.assertEqual(self.host.last_switch["reason"], "proactive")
        self.host.switch("medium")
        self.now += 500
        self.assertFalse(self.host.maybe_return())      # no proactive interval on Medium

    def test_failed_automatic_switch_rolls_back_and_has_cooldown(self):
        self.setup_host()
        self.host.switch("deep")
        self.now += 15
        self.fast.svc.engine.fail_start = EngineDied("test load failure")
        self.expect_error(self.chat("fast", headers=IDLE), 409, "model_not_loaded")
        self.wait_automatic()
        self.assertEqual(self.host.active, "deep")
        self.assertEqual(self.host.last_switch["reason"], "automation")
        restored_starts = self.deep.svc.engine.starts
        self.fast.svc.engine.fail_start = None
        self.expect_error(self.chat("fast", headers=IDLE), 409, "model_not_loaded")
        self.assertEqual(self.deep.svc.engine.starts, restored_starts)
        self.now += mh.AUTOMATIC_RETRY_S
        self.expect_error(self.chat("fast", headers=IDLE), 409, "model_not_loaded")
        self.wait_automatic()
        self.assertEqual(self.host.active, "fast")

    def test_reader_or_language_engine_loss_does_not_restart_on_restricted_request(self):
        self.setup_host()
        self.host.switch("fast")
        prepare = self.fast.svc.prepare

        def fail_after_admission(*args, **kwargs):
            self.fast.svc.engine.close()
            return prepare(*args, **kwargs)

        with patch.object(self.fast.svc, "prepare", fail_after_admission):
            self.expect_error(self.chat("fast", headers=NEVER), 409, "model_busy")
        self.expect_error(self.chat("fast", headers=NEVER), 409, "model_not_loaded")
        self.assertEqual(self.fast.svc.engine.starts, 1)
        self.assertEqual(self.chat("fast", headers=ADMIN)[0], 200)
        self.assertEqual(self.fast.svc.engine.starts, 2)

    def test_deadline_cancels_resident_generation_and_releases_reservation(self):
        self.setup_host(timeout=1)
        self.host.switch("fast")
        self.fast.svc.engine.reply = MockEngine(self.fast.svc.tok, "x" * 30, delay_s=0.2)
        self.expect_error(self.chat("fast", headers=IDLE), 408, "request_timeout")
        with self.host.cond:
            self.assertTrue(self.host.cond.wait_for(lambda: self.fast.inflight == 0, 3))
        self.assertEqual(self.host.active, "fast")

    def test_unregistered_keys_and_invalid_configs_are_rejected(self):
        fast = member("fast", "ok", key=KEYS)
        for policy in ({"not-registered": {}}, {"idle-test-key": {"switch": "sometimes"}},
                       {"idle-test-key": {"models": ["unknown"]}}, {"idle-test-key": {"timeout_s": -1}}):
            with self.subTest(policy=policy), self.assertRaises(mh.ModelsFileError):
                mh.ModelHost([fast], api_key_policies=policy)

    def test_opt_in_loopback_maintenance_probe_redacts_normal_metrics(self):
        self.setup_host(local_drain_probe=True)
        self.host.switch("deep")
        self.assertEqual(self.request("/metrics")[1], {"live": {"state": "idle", "queued": 0}})
        self.host.admit(self.deep)
        try:
            self.assertEqual(self.request("/metrics")[1], {"live": {"state": "busy", "queued": 0}})
        finally:
            self.host.leave(self.deep)
        self.assertIn("engine", self.request("/metrics", headers=ADMIN)[1])
        self.expect_error(self.request("/metrics", headers=IDLE), 403, "client_policy_denied")
