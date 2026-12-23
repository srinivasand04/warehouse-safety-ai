from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from forecast.baseline import constant_velocity
from forecast.data import Scene, WindowConfig, Windows, parse_ground_truth, scene_from_tracks
from forecast.metrics import displacement_errors, evaluate
from forecast.model import GatGru, ModelConfig, load_model, save_model

CFG = ModelConfig(hidden=16, heads=2, dropout=0.0)


def _gt_lines(n: int = 12) -> list[str]:
    out = ["{\n"]
    for f in range(n):
        objs = [
            {"object type": "Person", "object id": 7, "3d location": [0.1 * f, 1.0, 0.9]},
            {"object type": "Crate", "object id": 8, "3d location": [0, 0, 0]},
        ]
        if f >= 6:
            objs.append({"object type": "Forklift", "object id": 3, "3d location": [5, 5, 1]})
        out.append(f'"{f}": {json.dumps(objs)}{"," if f < n - 1 else ""}\n')
    return [*out, "}\n"]


def test_ground_truth_is_streamed_and_subsampled() -> None:
    s = parse_ground_truth(_gt_lines(), {"Person": "person", "Forklift": "forklift"}, 30, 0.1)
    assert s.xy.shape == (4, 2, 2) and s.ids.tolist() == [3, 7] and s.cls.tolist() == [1, 0]
    assert np.isnan(s.xy[0, 0]).all() and s.xy[2, 0].tolist() == [5, 5]
    assert s.xy[:, 1, 0] == pytest.approx([0, 0.3, 0.6, 0.9])
    with pytest.raises(ValueError, match="unexpected"):
        parse_ground_truth(["garbage"], {"Person": "person"}, 30, 0.1)


def test_tracks_are_resampled_without_bridging_long_gaps() -> None:
    ts = [0.0, 0.1, 0.2, 0.3, 2.0, 2.1]
    rows = [SimpleNamespace(t=t, track_id=1, cls="person", x_m=t, y_m=0.0) for t in ts]
    s = scene_from_tracks(rows, dt_s=0.2)
    assert s.xy[1, 0, 0] == pytest.approx(0.2)
    assert np.isnan(s.xy[5, 0]).all() and np.isfinite(s.xy[10, 0]).all()


def _walkers(t: int = 40) -> Scene:
    steps = np.arange(t, dtype=np.float32)[:, None]
    a = np.hstack([steps * 0.2, np.zeros_like(steps)])
    b = np.hstack([10 - steps * 0.2, np.ones_like(steps)])
    xy = np.stack([a, b], axis=1)
    xy[:20, 1] = np.nan  # b appears later
    return Scene(xy, np.array([0, 1]), np.array([1, 2]), 0.2)


def test_windows_keep_fully_visible_agents_and_pad() -> None:
    w = Windows([_walkers()], WindowConfig(obs_steps=5, pred_steps=5, stride_steps=5))
    b = w.batch(range(len(w)))
    assert b.mask.sum(axis=1).tolist() == [1, 1, 1, 1, 2, 2, 2]
    assert (b.obs[0, 1] == 0).all()


def test_constant_velocity_is_exact_on_straight_lines() -> None:
    w = Windows([_walkers()], WindowConfig(obs_steps=5, pred_steps=5, stride_steps=5))
    res = evaluate({"cv": lambda b: constant_velocity(b.obs, 5)}, w)
    assert res["cv"]["all"]["fde"] == pytest.approx(0, abs=1e-4)
    ade, fde = displacement_errors(np.zeros((2, 2)), np.array([[3.0, 4.0], [0, 0]]))
    assert ade == 2.5 and fde == 0


def _inputs(n: int = 5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    start = torch.rand(1, n, 1, 2) * 6
    vel = (torch.rand(1, n, 1, 2) - 0.5) * 0.5
    obs = start + vel * torch.arange(CFG.obs_steps)[None, None, :, None]
    return obs, torch.tensor([[0] * (n - 1) + [1]]), torch.ones(1, n, dtype=torch.bool)


def _random_model() -> GatGru:
    torch.manual_seed(1)
    m = GatGru(CFG)
    torch.nn.init.normal_(m.dec[-1].weight, std=0.05)
    return m.eval()


def test_untrained_model_equals_constant_velocity() -> None:
    obs, cls, mask = _inputs()
    out = GatGru(CFG).eval()(obs, cls, mask).detach().numpy()
    assert np.allclose(out, constant_velocity(obs.numpy(), CFG.pred_steps), atol=1e-4)


def test_model_does_not_care_about_map_rotation_or_origin() -> None:
    m, (obs, cls, mask) = _random_model(), _inputs()
    rot = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
    with torch.no_grad():
        a = m(obs, cls, mask) @ rot + 3.0
        b = m(obs @ rot + 3.0, cls, mask)
    assert torch.allclose(a, b, atol=1e-3)


def test_neighbours_matter_but_padding_and_far_agents_do_not() -> None:
    m, (obs, cls, mask) = _random_model(), _inputs()
    with torch.no_grad():
        base = m(obs, cls, mask)[0, 0]
        far, near = obs.clone(), obs.clone()
        far[0, 1:] += 500
        near[0, 1:] += 0.7
        alone = m(obs[:, :1], cls[:, :1], mask[:, :1])[0, 0]
        hidden = mask.clone()
        hidden[0, 1:] = False
        assert torch.allclose(m(far, cls, mask)[0, 0], alone, atol=1e-4)
        assert torch.allclose(m(obs, cls, hidden)[0, 0], alone, atol=1e-4)
        assert not torch.allclose(m(near, cls, mask)[0, 0], base, atol=1e-4)


def test_model_can_learn_and_be_saved(tmp_path) -> None:
    m, (obs, cls, mask) = GatGru(CFG), _inputs()
    target = m(obs, cls, mask).detach() + torch.tensor([0.5, -0.3])
    opt = torch.optim.Adam(m.parameters(), 0.01)
    losses = []
    for _ in range(60):
        loss = (m(obs, cls, mask) - target).norm(dim=-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.3 * losses[0]
    save_model(m, tmp_path / "m.pt")
    m.eval()
    with torch.no_grad():
        assert torch.allclose(load_model(tmp_path / "m.pt")(obs, cls, mask), m(obs, cls, mask))
