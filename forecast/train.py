"""Train the GAT+GRU forecaster and compare it with constant velocity.

    python -m forecast.train
    python -m forecast.train --eval-only      # re-evaluate the saved weights

The best epoch is picked on the validation warehouse. The test warehouse is only used once,
at the end, and never influences training.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.config import PROJECT_ROOT, get_settings, load_yaml
from core.logging import setup_logging
from core.power import use_full_speed
from core.tracking import log_run
from forecast.baseline import constant_velocity
from forecast.data import Batch, Scene, WindowConfig, Windows
from forecast.metrics import evaluate
from forecast.model import PERSON, GatGru, ModelConfig, load_model, save_model
from forecast.prepare import scene_path

logger = logging.getLogger("forecast.train")

CV_FIT_CHOICES = (1, 2, 3, 5)


def load_windows(cfg: dict[str, Any], split: str, stride: int | None = None) -> Windows:
    root = get_settings().data_path
    w = dict(cfg["window"])
    if stride:
        w["stride_steps"] = stride
    paths = [scene_path(root, cfg, s) for s in cfg["data"]["splits"][split]]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing {missing}: run python -m forecast.prepare")
    return Windows([Scene.load(p) for p in paths], WindowConfig(**w))


@torch.no_grad()
def predict_batch(model: GatGru, batch: Batch) -> np.ndarray:
    model.eval()
    return model(*_tensors(batch)[:3]).numpy()


def _tensors(b: Batch) -> tuple[torch.Tensor, ...]:
    obs, cls, mask, fut = (torch.from_numpy(a) for a in (b.obs, b.cls, b.mask, b.fut))
    return obs, cls, mask, fut


def cv_predict(batch: Batch, pred_steps: int, fit_steps: int) -> np.ndarray:
    return constant_velocity(batch.obs, pred_steps, fit_steps)


def fit(cfg: dict[str, Any], train: Windows, val: Windows, weights: Path) -> list[dict[str, float]]:
    t, w = cfg["train"], cfg["window"]
    torch.manual_seed(t["seed"])
    rng = np.random.default_rng(t["seed"])
    model = GatGru(
        ModelConfig(
            obs_steps=w["obs_steps"], pred_steps=w["pred_steps"], dt_s=w["dt_s"], **cfg["model"]
        )
    )
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    steps = -(-len(train) // t["batch_size"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, t["lr"], total_steps=steps * t["epochs"])
    history: list[dict[str, float]] = []
    best, bad = float("inf"), 0
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        t0, total, count = time.monotonic(), 0.0, 0
        order = rng.permutation(len(train))
        for i in range(0, len(order), t["batch_size"]):
            obs, cls, mask, fut = _tensors(train.batch(order[i : i + t["batch_size"]]))
            obs = obs + torch.randn_like(obs) * t["noise_std_m"]
            err = (model(obs, cls, mask) - fut).norm(dim=-1).mean(dim=-1)  # ADE per agent
            person = mask & (cls == PERSON)  # forklifts are not learned, see forecast/model.py
            loss = (err * person).sum() / person.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total, count = total + loss.item(), count + 1
        res = evaluate({"m": partial(predict_batch, model)}, val, noise_std_m=t["noise_std_m"])
        ade, fde = res["m"]["all"]["ade"], res["m"]["all"]["fde"]
        history.append({"epoch": epoch, "loss": total / count, "val_ade": ade, "val_fde": fde})
        better = ade < best
        logger.info(
            "epoch %2d  loss %.3f  val ADE %.3f FDE %.3f  (%.0fs)%s",
            epoch, total / count, ade, fde, time.monotonic() - t0, "  *best" if better else "",
        )  # fmt: skip
        if better:
            best, bad = ade, 0
            save_model(model, weights, {"epoch": epoch, "val_ade": ade})
        else:
            bad += 1
            if bad >= t["patience"]:
                logger.info("Early stop: no better epoch in %d", bad)
                break
    return history


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the trajectory forecaster")
    parser.add_argument("--config", default="configs/forecast.yaml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(get_settings().log_level)
    use_full_speed()
    cfg = load_yaml(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    torch.set_num_threads(cfg["train"].get("threads", 4))
    weights = PROJECT_ROOT / cfg["output"]["weights"]
    report_path = PROJECT_ROOT / cfg["output"]["report"]
    weights.parent.mkdir(parents=True, exist_ok=True)

    val = load_windows(cfg, "val", stride=5)
    history: list[dict[str, float]] = []
    if not args.eval_only:
        train = load_windows(cfg, "train")
        logger.info("%d training windows, %d validation windows", len(train), len(val))
        history = fit(cfg, train, val, weights)

    noise, pred = cfg["train"]["noise_std_m"], cfg["window"]["pred_steps"]
    # A fair baseline: constant velocity with the averaging window that is best on validation.
    cvs = {k: partial(cv_predict, pred_steps=pred, fit_steps=k) for k in CV_FIT_CHOICES}
    val_cv = evaluate({str(k): f for k, f in cvs.items()}, val, noise_std_m=noise)
    best_k = min(CV_FIT_CHOICES, key=lambda k: val_cv[str(k)]["all"]["ade"])

    test = load_windows(cfg, "test", stride=1)
    model = load_model(weights)
    predictors = {"constant_velocity": cvs[best_k], "gat_gru": partial(predict_batch, model)}
    report: dict[str, Any] = {
        "test_scenes": cfg["data"]["splits"]["test"],
        "horizon_s": test.cfg.horizon_s,
        "cv_fit_steps": best_k,
        "test_noisy_input": evaluate(predictors, test, noise_std_m=noise),
        "test_clean_input": evaluate(predictors, test),
        "parameters": sum(p.numel() for p in model.parameters()),
        "history": history,
    }
    for key in ("test_noisy_input", "test_clean_input"):
        cv, gg = report[key]["constant_velocity"], report[key]["gat_gru"]
        for group in cv:
            logger.info(
                "%s %-15s CV ADE %.3f FDE %.3f | GAT+GRU ADE %.3f FDE %.3f | %+.1f%% / %+.1f%%",
                key, group, cv[group]["ade"], cv[group]["fde"], gg[group]["ade"], gg[group]["fde"],
                100 * (gg[group]["ade"] / max(cv[group]["ade"], 1e-9) - 1),
                100 * (gg[group]["fde"] / max(cv[group]["fde"], 1e-9) - 1),
            )  # fmt: skip
    if args.eval_only and report_path.exists():
        report["history"] = json.loads(report_path.read_text(encoding="utf-8")).get("history", [])
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log_run(
        "forecast",
        params={**cfg["model"], **cfg["train"], **cfg["window"]},
        metrics={
            f"test_{m}_{name}": report["test_noisy_input"][name]["all"][m]
            for name in predictors
            for m in ("ade", "fde")
        },
        artifacts=[report_path],
    )
    logger.info("Saved %s and %s", weights, report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
