"""Retired native action-decoder selection; every VLM uses the shared GR00T DiT."""


class NativeTransformerAdapter:
    def __init__(self, *args, **kwargs):
        raise ValueError("Native action decoders are retired; use the common GR00T Spatial DiT")
