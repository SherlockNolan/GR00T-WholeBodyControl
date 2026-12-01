"""Noninteractive W&B preflight and best-effort rank-zero training metrics."""

import json
import logging
import os
from pathlib import Path


LOGGER = logging.getLogger(__name__)


def has_api_access():
    try:
        import wandb
        from requests.utils import get_netrc_auth

        settings = wandb.setup().settings
        key = settings.api_key
        if not key:
            auth = get_netrc_auth(settings.base_url)
            key = auth[1] if auth else None
        return bool(key) and wandb.Api(
            overrides={"base_url": settings.base_url}, api_key=key, timeout=5
        ).viewer is not None
    except Exception:
        # The caller only needs the outcome. SDK exceptions can include request data.
        return False


def make_callback(callback_type, *, project, name):
    class SpatialWandbCallback(callback_type):
        def __init__(self):
            self.mode = os.environ.get("WANDB_MODE", "offline")
            self.run = None
            self.write_local = True
            self.write_wandb = True

        def _open(self, args):
            import wandb

            run = wandb.init(
                project=project,
                entity=os.environ.get("WANDB_ENTITY") or None,
                name=name or Path(args.output_dir).name,
                mode=self.mode,
                dir=args.output_dir,
                save_code=False,
                settings=wandb.Settings(
                    init_timeout=12 if self.mode == "online" else 8,
                    login_timeout=5,
                    disable_git=True,
                ),
            )
            self.run = run

        def _close(self):
            run, self.run = self.run, None
            if run is not None:
                try:
                    run.finish()
                except Exception:
                    LOGGER.warning("W&B could not finish the run. Local metrics are retained.")

        def _offline(self, args):
            self.mode = "offline"
            try:
                self._open(args)
            except Exception:
                LOGGER.warning("W&B offline initialization failed. Using local JSONL metrics.")

        def on_train_begin(self, args, state, control, **kwargs):
            if not state.is_world_process_zero or self.mode == "disabled":
                return
            if self.mode != "online":
                self._offline(args)
                return
            try:
                self._open(args)
            except Exception:
                LOGGER.warning("W&B online initialization failed. Switching to offline metrics.")
                self._offline(args)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or self.mode == "disabled" or not logs:
                return
            row = {**logs, "global_step": state.global_step}
            if self.write_local:
                try:
                    with (Path(args.output_dir) / "wandb_metrics.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(row, default=str) + "\n")
                except OSError:
                    self.write_local = False
                    LOGGER.warning("Could not append local W&B JSONL metrics. Trainer logging continues.")
            if self.run is not None and self.write_wandb:
                try:
                    self.run.log(row, step=state.global_step)
                except Exception:
                    self.write_wandb = False
                    LOGGER.warning("W&B metric logging failed. Continuing with local JSONL metrics.")

        def on_train_end(self, args, state, control, **kwargs):
            self._close()

    return SpatialWandbCallback()


if __name__ == "__main__":
    raise SystemExit(0 if has_api_access() else 1)
