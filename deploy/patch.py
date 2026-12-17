import hashlib
import sys
from pathlib import Path


def patch(path: Path):
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "25d555c2d2b7d25bea48bba4696d47f343a228eab29ef2631f231d60128817f2"
    ):
        raise ValueError("Unsupported GPUModelRunner version")
    s = path.read_text()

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
    compile(s, str(path), "exec")
    path.write_text(s)


if __name__ == "__main__":
    patch(Path(sys.argv[1]))
