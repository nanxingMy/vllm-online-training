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
            self._hs = self._hs_pending = None
            if os.getenv("VLLM_HS_DIR"):
                try:
                    from hs_capture.xds_hs import configure
                except ImportError:
                    logger.exception("Hidden state capture unavailable")
                else:
                    self._hs = configure(self)""",
    )
    before(
        "            output_intermediate_tensors = None",
        """
            if self._hs is not None:
                self._hs_pending, aux_hidden_states = self._hs.split(
                    aux_hidden_states, dummy_run
                )""",
    )
    before(
        "        if self.pp_handler is not None:\n            # Broadcast to non-",
        """
        if self._hs_pending is not None:
            states, self._hs_pending = self._hs_pending, None
            self._hs.submit(input_batch, states, num_rejected)""",
    )
    compile(s, str(path), "exec")
    path.write_text(s)


if __name__ == "__main__":
    patch(Path(sys.argv[1]))
