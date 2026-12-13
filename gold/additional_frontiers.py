"""Combine three weather years and construct the higher utilisation cases."""

import concurrent.futures
from common import BASE, DATA, IT, MI, T, TH, WORKERS, dry, np, pd
from frontiers import curve

BLOCKS = pd.read_csv(DATA / "weather/index.csv", index_col="grid_id").block.to_dict()


def task(gid):
    ts = T["coolant_supply_temp_c"]
    wdir = DATA / "weather"

    def front(w, it):
        load = dry(it, w["temperature_c"], ts)
        cf = w["cf_pv"]
        cc = curve(load, cf)
        n = 8760 / len(it)
        cc[:, :, 1] *= n
        cc[:, :, 3] *= n
        return dict(
            curves=cc, load_sum=load.sum() * n, load_max=load.max(), it_sum=it.sum() * n, cf_sum=cf.sum() * n
        )

    def dest(tag):
        return BASE / "cache/frontiers" / f"{gid}_{ts:g}_{tag}.npz"

    for tag in ["robust3", "util75", "util85"]:
        dst = dest(tag)
        w = np.load(MI / "weather" / f"{gid}.npz")
        if tag == "robust3":
            zs = []
            for yr in [2023, 2024]:
                with np.load(wdir / f"{BLOCKS[gid]:02d}_{yr}.npz") as archive:
                    w0 = dict(zip(("temperature_c", "cf_pv"), archive[gid]))
                    it = np.load(TH / f"it_{8784 if yr == 2024 else 8760}.npy")
                    zs.append(front(w0, it))
            zs.append(front(w, IT))
            c = np.stack([z["curves"] for z in zs])
            agg = c.mean(axis=0)
            agg[:, :, 0] = c[:, :, :, 0].min(axis=0)
            agg[:, :, 2] = c[:, :, :, 2].max(axis=0)
            agg[:, :, 4] = c[:, :, :, 4].max(axis=0)
            z = {k: np.mean([v[k] for v in zs]) for k in ("load_sum", "it_sum", "cf_sum")}
            z.update(curves=agg, load_max=max(v["load_max"] for v in zs))
        else:
            target = 0.75 if tag == "util75" else 0.85
            u = (
                np.clip(target + (IT - IT.mean()) * 0.45, 0.55, 0.98)
                if tag == "util75"
                else np.full_like(IT, target)
            )
            u *= target / u.mean()
            z = front(w, u)
        w.close()
        tmp = dst.with_suffix(".part.npz")
        np.savez_compressed(tmp, **z)
        tmp.replace(dst)
    return gid


if __name__ == "__main__":
    gids = pd.read_parquet(MI / "mines_1523.parquet").matched_grid_id.unique()
    with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as e:
        for i, _ in enumerate(e.map(task, sorted(gids)), 1):
            if i % 30 == 0:
                print(i, flush=True)
