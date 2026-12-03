# Adapted from ivanfioravanti/fasterliveportrait-mlx (MIT).
# Human MLX motion runtime only; animal / Gradio / TTS omitted.
"""No-op nvtx shim for the MLX runtime."""


class _NoopNvtx:
    @staticmethod
    def range_push(msg=""):
        pass

    @staticmethod
    def range_pop():
        pass


nvtx = _NoopNvtx()
