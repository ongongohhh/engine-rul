import hashlib
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"
VAL = np.random.default_rng(42).permutation(np.arange(1, 101))[:20]


def read(name):
    raw = np.loadtxt(DATA / f"{name}_FD001.txt")
    return [raw[raw[:, 0] == u, 5:] for u in range(1, 101)]


def windows(series, width, sensors, last=False):
    blocks, ids, labels = [], [], []
    for unit, data in enumerate(series, 1):
        x = data[:, sensors]
        if last:
            block = np.pad(x[-width:], ((max(0, width - len(x)), 0), (0, 0)), mode="edge")[None]
        else:
            block = np.lib.stride_tricks.sliding_window_view(x, width, axis=0).transpose(0, 2, 1)
        blocks.append(block)
        ids.extend([unit] * len(block))
        labels.extend(range(len(block) - 1, -1, -1))
    return np.concatenate(blocks), np.array(ids), np.array(labels)


def statistics(x):
    t = np.arange(x.shape[1]) - (x.shape[1] - 1) / 2
    slope = np.einsum("ntc,t->nc", x, t) / (t @ t)
    return np.hstack([x.mean(1), x.std(1), x.min(1), x.max(1), slope])


def fit(x, y, train, cap, alpha):
    scale = StandardScaler().fit(x[train])
    target = y if cap is None else np.minimum(y, cap)
    model = Ridge(alpha=alpha).fit(scale.transform(x[train]), target[train])
    return lambda z: model.predict(scale.transform(z)).clip(0)


def mae(y, pred):
    return np.abs(y - pred).mean()


def tune(series, sensors):
    grid = []
    for width in (20, 30, 40, 50, 60):
        raw, units, y = windows(series, width, sensors)
        x = statistics(raw)
        train = ~np.isin(units, VAL)
        rng = np.random.default_rng(123)
        sample = []
        for unit in sorted(VAL):
            indices = np.flatnonzero(units == unit)
            for gap in rng.integers(7, 146, 10):
                if gap < len(indices):
                    sample.append(indices[-1 - gap])
        scale = StandardScaler().fit(x[train])
        a, b = scale.transform(x[train]), scale.transform(x[sample])
        for cap in (None, 100, 110, 125, 130, 150):
            target = y[train] if cap is None else y[train].clip(max=cap)
            for alpha in (0.01, 0.1, 1, 10, 100, 300, 1000, 3000, 10000):
                pred = Ridge(alpha=alpha).fit(a, target).predict(b).clip(0)
                grid.append(dict(window=width, cap=cap, alpha=alpha,
                                 samples=len(sample), val_mae=mae(y[sample], pred)))
    grid.sort(key=lambda row: row["val_mae"])
    pd.DataFrame(grid).to_csv(OUT / "strict_grid.csv", index=False)
    print("Selected:", grid[0], flush=True)
    return grid[0]


def moment(train, test):
    import torch
    from momentfm import MOMENTPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    model = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-small", model_kwargs={"task_name": "embedding"})
    model.init()
    model.to(device).eval()

    @torch.inference_mode()
    def encode(data):
        parts = []
        for i in range(0, len(data), 64):
            batch = torch.as_tensor(data[i:i+64], dtype=torch.float32, device=device).transpose(1, 2)
            length = batch.shape[-1]
            x = torch.nn.functional.pad(batch, (0, 512 - length))
            mask = torch.zeros(len(batch), 512, device=device)
            mask[:, :length] = 1
            if device == "cpu":
                norm = torch.nan_to_num(model.normalizer(x=x, mask=mask, mode="norm"))
                tokens = model.patch_embedding(model.tokenizer(x=norm), mask=mask)
                valid = length // model.patch_len
                inputs = tokens[:, :, :valid].flatten(0, 1)
                hidden = model.encoder(inputs_embeds=inputs, attention_mask=mask.new_ones(inputs.shape[:2])).last_hidden_state
                result = hidden.reshape(len(x), x.shape[1], valid, -1).mean(1).mean(1)
                if i == 0:
                    reference = model.embed(x_enc=x[:2], input_mask=mask[:2], reduction="mean").embeddings
                    torch.testing.assert_close(result[:2], reference, atol=1e-4, rtol=1e-4)
            else:
                result = model.embed(x_enc=x, input_mask=mask, reduction="mean").embeddings
            parts.append(result.cpu().numpy())
            if i % 1024 == 0:
                print(device, i, "/", len(data), flush=True)
        return np.vstack(parts)

    return encode(train), encode(test)



def verify_files():
    for line in (ROOT / "features/SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ")
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"File changed: {name}")


def plots(series, truth, errors):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    zh = any(f.name in plt.rcParams["font.sans-serif"][:3] for f in font_manager.fontManager.ttflist)
    colors = ["#23588B", "#CC5737", "#008470", "#755195"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, sensor in zip(axes, [2, 12]):
        for unit, color in zip([1, 5, 10, 20], colors):
            readings = series[unit - 1][:, sensor - 1]
            ax.plot(np.arange(len(readings)) + 1, readings, lw=1, color=color, label=f"#{unit}")
        ax.set(xlabel="运行周期" if zh else "Cycle", ylabel=f"s{sensor}")
        ax.legend(ncols=4, frameon=False)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(OUT / "sensors.png", dpi=160)
    plt.close(fig)
    if len(errors) < 2:
        return
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    ids = np.array([1, 5, 10, 20, 43, 73, 85, 96])
    x = np.arange(len(ids))
    labels = ["真实寿命", "统计特征", "MOMENT"] if zh else ["Actual", "Statistics", "MOMENT"]
    for j, values in enumerate([truth, truth + errors[0], truth + errors[1]]):
        bars = ax.bar(x + (j - 1)*.27, values[ids - 1], .25, label=labels[j], color=["#354254", "#297CB3", "#DC6C3B"][j])
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set_xticks(x, [f"#{u}" for u in ids])
    ax.set_ylabel("剩余寿命（周期）" if zh else "Remaining cycles")
    ax.set_ylim(0, max(truth)*1.25)
    ax.legend(ncols=3, frameon=False, loc="upper center")
    fig.savefig(OUT / "rul.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--stats-only", action="store_true")
    options.add_argument("--recompute", action="store_true", help="Recompute MOMENT embeddings from model weights")
    args = parser.parse_args()
    global OUT
    if args.recompute:
        OUT = OUT / "recomputed"
    if args.stats_only:
        OUT = OUT / "statistics"
    OUT.mkdir(parents=True, exist_ok=True)
    series = read("train")
    sensors = np.ptp(np.vstack(series), axis=0) > 0
    assert sensors.sum() == 15
    best = tune(series, sensors)
    width, cap, alpha = best["window"], best["cap"], best["alpha"]
    raw, units, y = windows(series, width, sensors)
    train = ~np.isin(units, VAL)
    test, ids, _ = windows(read("test"), width, sensors, last=True)
    truth = np.loadtxt(DATA / "RUL_FD001.txt")
    assert np.array_equal(ids, np.arange(1, 101)) and len(truth) == 100
    ends = np.array([len(z) for z in series])[units - 1] - y
    assert np.all(ends >= width)
    pd.DataFrame(dict(unit=units, end_cycle=ends, split=np.where(train, "train", "validation"))).to_csv(OUT / "train_index.csv", index_label="row")
    pd.DataFrame(dict(unit=ids, end_cycle=[len(z) for z in read("test")])).to_csv(OUT / "test_index.csv", index_label="row")
    pairs = [("statistics", statistics(raw), statistics(test))]
    if not args.stats_only:
        train_path, test_path = OUT / "moment_train.npy", OUT / "moment_test.npy"
        if not args.recompute:
            verify_files()
            if width != 60:
                raise ValueError("Cached embeddings require width 60")
            train_path, test_path = ROOT / "features/moment_train.npy", ROOT / "features/moment_test.npy"
            a, b = np.load(train_path), np.load(test_path)
            if a.shape != (len(raw), 512) or b.shape != (len(test), 512):
                raise ValueError("Feature dimensions do not match this dataset")
        else:
            a, b = moment(raw, test)
            np.save(train_path, a)
            np.save(test_path, b)
        pairs.append(("MOMENT", a, b))
    comparison = []
    errors = []
    for name, x, test_x in pairs:
        assert len(x) == len(units) and len(test_x) == len(truth)
        predict = fit(x, y, train, cap, alpha)
        val_y = y[~train] if cap is None else y[~train].clip(max=cap)
        pred = predict(test_x)
        error = pred - truth
        errors.append(error)
        row = dict(method=name, dimensions=x.shape[1], all_windows_val_mae=mae(val_y, predict(x[~train])),
                   test_mae=mae(truth, pred), test_rmse=np.sqrt(np.mean(error ** 2)),
                   over=int(sum(error > 0)), under=int(sum(error < 0)), bias=error.mean())
        comparison.append(row)
        frame = pd.DataFrame(dict(unit=ids, true=truth, pred=pred, error=error))
        if name == "statistics":
            frame.to_csv(OUT / "baseline_predictions.csv", index=False)
            frame["band"] = pd.cut(truth, [0, 30, 60, 90, 120, 160], include_lowest=True,
                                   labels=["0-30", "30-60", "60-90", "90-120", "120-160"])
            groups = frame.groupby("band", observed=True).error
            groups.agg(count="size", mae=lambda x: x.abs().mean(), bias="mean").to_csv(OUT / "error_by_rul_band.csv")
            mean = y[train].clip(max=cap).mean() if cap is not None else y[train].mean()
            pd.DataFrame([{**best, **row, "constant": mean, "constant_mae": mae(truth, mean),
                           "train_windows": train.sum(), "validation_windows": (~train).sum()}]).to_csv(
                OUT / "strict_selected.csv", index=False)
        else:
            frame.to_csv(OUT / "moment_predictions.csv", index=False)
    plots(series, truth, errors)
    summary = pd.DataFrame(comparison)
    print(summary.round(2).to_string(index=False))
    summary.to_csv(OUT / "compare_features.csv", index=False)
    if len(errors) == 2:
        diff = np.abs(errors[1]) - np.abs(errors[0])
        bootstrap = np.random.default_rng(42).choice(diff, size=(10000, len(diff))).mean(1)
        lower, upper = np.quantile(bootstrap, [0.025, 0.975])
        result = dict(difference=diff.mean(), lower=lower, upper=upper,
                      proportion=(bootstrap > 0).mean(), p=wilcoxon(diff).pvalue)
        pd.DataFrame([result]).to_csv(OUT / "significance.csv", index=False)
        print(result)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()

