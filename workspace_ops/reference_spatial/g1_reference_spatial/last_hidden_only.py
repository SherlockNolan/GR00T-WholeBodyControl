"""Preserve Qwen's native LAST decoder recorder without retaining all earlier layers.

The final normalized last_hidden_state is intentionally NOT used. A hook on
exactly the decoder layer used by Transformers' recorder captures the same
unnormalized tensor. First real inference must match native output bitwise.
"""

import json
import time
from pathlib import Path

import torch
from transformers.feature_extraction_utils import BatchFeature


class LastHiddenOnly:
    def __init__(self, backbone, proof_path):
        self.backbone = backbone
        self.original = backbone.forward
        self.active = False
        self.value = None
        self.verified = False
        self.proof_path = Path(proof_path)
        self.hook = backbone._language_model().layers[-1].register_forward_hook(self.capture)
        backbone.forward = self.forward

    def capture(self, module, inputs, output):
        if self.active:
            if not isinstance(output, torch.Tensor):
                raise TypeError("Qwen native decoder output changed")
            self.value = output

    def fast(self, vl_input):
        self.backbone.set_frozen_modules_to_eval_mode()
        inputs = {
            k: vl_input[k]
            for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
        }
        self.active = True
        self.value = None
        try:
            self.backbone.model(
                **inputs,
                use_cache=False,
                output_hidden_states=False,
                logits_to_keep=torch.empty(0, dtype=torch.long, device=inputs["input_ids"].device),
            )
            if self.value is None:
                raise RuntimeError("Native final decoder did not run")
            result = BatchFeature(
                data=dict(
                    backbone_features=self.value,
                    backbone_attention_mask=inputs["attention_mask"] == 1,
                    image_mask=inputs["input_ids"] == self.backbone.model.config.image_token_id,
                )
            )
        finally:
            self.active = False
            self.value = None
        return result

    def forward(self, vl_input):
        if not self.verified:
            reference = self.original(vl_input)
            torch.cuda.synchronize()
            native_peak = torch.cuda.max_memory_allocated() / 2**30
            torch.cuda.reset_peak_memory_stats()
            actual = self.fast(vl_input)
            torch.cuda.synchronize()
            equal = {k: torch.equal(reference[k], actual[k]) for k in reference}
            report = dict(
                at=time.time(),
                passed=all(equal.values()),
                bitwise_equal=equal,
                batch=len(vl_input["input_ids"]),
                native_peak_gib=native_peak,
                sparse_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                native_last_decoder_recorder=True,
                uses_normalized_last_hidden_state=False,
            )
            self.proof_path.write_text(json.dumps(report, indent=2))
            if not report["passed"]:
                raise ValueError("Sparse hidden recorder differs from native Qwen")
            self.verified = True
            return actual
        return self.fast(vl_input)

    def close(self):
        self.hook.remove()
        del self.backbone.forward
