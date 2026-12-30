"""Install optional native-aux capture on the process-local vLLM runner."""

import ast
import hashlib
import inspect
import logging
import os
from contextlib import suppress
from pathlib import Path

RUNNER_SHA256 = "25d555c2d2b7d25bea48bba4696d47f343a228eab29ef2631f231d60128817f2"
METHODS = ("load_model", "execute_model", "sample_tokens")
log = logging.getLogger(__name__)


def _capture_hooks(s):
    def before(anchor, code):
        nonlocal s
        if s.count(anchor) != 1:
            raise ValueError(anchor)
        s = s.replace(anchor, code + "\n" + anchor)

    before(
        "        time_after_load = time.perf_counter()",
        """
            import os
            self._hs = self._hs_pending = self._hs_draft = None
            if os.getenv("VLLM_HS_DIR"):
                try:
                    from xds.hs_capture.xds_hs import configure
                    self._hs_native_aux = self.use_aux_hidden_state_outputs
                    self._hs = configure(self)
                    if self._hs is not None:
                        self._hs_draft = self._hs.draft
                except Exception:
                    from contextlib import suppress as hs_suppress
                    with hs_suppress(Exception):
                        logger.exception("Hidden state capture unavailable")""",
    )
    before(
        "            if self.use_aux_hidden_state_outputs:\n                assert isinstance(model_output, tuple)",
        """
            if (
                self._hs_draft is not None
                and not self._hs_native_aux
                and isinstance(model_output, torch.Tensor)
            ):
                model_output = (model_output, None)""",
    )
    before(
        "            output_intermediate_tensors = None",
        """
            if self._hs_draft is not None:
                self._hs_pending = None
                try:
                    native_aux = self._hs_draft(aux_hidden_states)
                    source_aux, aux_hidden_states = aux_hidden_states, native_aux
                    if self._hs is not None:
                        self._hs_pending = self._hs.select(source_aux, dummy_run)
                except Exception:
                    self._hs = None
                    from contextlib import suppress as hs_suppress
                    with hs_suppress(Exception):
                        logger.exception("HS disabled: layer selection failed")""",
    )
    before(
        "        if self.pp_handler is not None:\n            # Broadcast to non-",
        """
        if self._hs_pending is not None:
            states, self._hs_pending = self._hs_pending, None
            try:
                self._hs.submit(input_batch, states, num_rejected)
            except Exception:
                self._hs = None
                from contextlib import suppress as hs_suppress
                with hs_suppress(Exception):
                    logger.exception("HS disabled: batch submission failed")
            finally:
                del states""",
    )
    before(
        "        self.decode_query_len = (",
        """
        if self._hs is not None:
            try:
                from xds.hs_capture.xds_hs import enable_replay_rows
                enable_replay_rows(self.model_state)
            except Exception:
                pass""",
    )
    return s


def _install():
    from vllm.v1.worker.gpu import model_runner

    cls = model_runner.GPUModelRunner
    if cls.__dict__.get("_xds_hs_patch_installed"):
        return
    path = Path(inspect.getfile(model_runner))
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != RUNNER_SHA256:
        raise ValueError("Unsupported GPUModelRunner revision")

    # Only compile the three methods. Do not re-execute module initialization
    # or modify the upstream files. Retain the upstream method decorators.
    tree = ast.parse(_capture_hooks(source.decode()))
    target = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls.__name__
    )
    target.body = [
        node for node in target.body if isinstance(node, ast.FunctionDef) and node.name in METHODS
    ]
    target.bases = []
    tree.body = [target]
    namespace = {}
    exec(compile(tree, "<XDS hidden states runner>", "exec"), vars(model_runner), namespace)
    replacement = namespace[cls.__name__]
    import sys

    verified = sys.modules.get("vllm_xds_patch.vllm.v1.spec_decode.verified_tokens")
    through_verified = (
        verified is not None
        and cls.sample_tokens is verified.XDSVerifiedTokensModelRunner.sample_tokens
        and cls.sample_tokens.__globals__ is vars(verified)
    )
    bindings = {}
    for name in METHODS:
        original = getattr(cls, name)
        if name == "sample_tokens" and through_verified:
            original = verified._original_sample_tokens
        candidate = getattr(replacement, name)
        # Preserve third-party patches including additional decorator layers.
        wrapped = candidate
        while hasattr(wrapped, "__wrapped__"):
            if getattr(original, "__code__", None) is not wrapped.__code__:
                raise ValueError(f"Existing patch on {name}")
            original, wrapped = original.__wrapped__, wrapped.__wrapped__
        if (
            original.__qualname__ != f"{cls.__name__}.{name}"
            or original.__code__.co_filename != str(path)
            or hasattr(original, "__wrapped__")
        ):
            raise ValueError(f"Existing patch on {name}")
        bindings[name] = candidate
    # Registration runs at process startup, before the worker constructs a runner.
    for name, method in bindings.items():
        if name == "sample_tokens" and through_verified:
            verified._original_sample_tokens = method
        else:
            setattr(cls, name, method)
    cls._xds_hs_patch_installed = True


def register():
    """Called by the XDS patch registry in participating engine and worker processes."""
    if not os.getenv("VLLM_HS_DIR"):
        return
    try:
        _install()
    except Exception:
        with suppress(Exception):
            log.exception("HS skipped: runtime patch unavailable")
