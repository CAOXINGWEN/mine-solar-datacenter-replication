"""Supplementary refinement of the largest local inversion in each cohort."""

from common import H, IT, MI, OUT, R, S, dry, np, pd
from economy import readfront
from portfolios import population
from frontiers import curve


def run():
    d = pd.read_csv(OUT / "wp3_site_temperature_inversions.csv", dtype={"site_id": str})
    selected = d.loc[d.groupby("cohort").drop_mw.idxmax()]
    sites = {s["site_id"]: s for s in population() if s["kind"] == "mine"}
    rows = []
    for x in selected.itertuples():
        s = sites[x.site_id]
        temps = S["supply_c"]
        prev = temps[temps.index(x.supply_c) - 1]
        area = 0.65 * s[f"yard_all_0km_clean_{x.slope_deg}"]
        with np.load(MI / "weather" / f"{s['matched_grid_id']}.npz") as w:
            cf = w["cf_pv"]
            ta = w["temperature_c"]
        for t in [prev, x.supply_c]:
            load = dry(IT, ta, t)
            z = readfront(s["matched_grid_id"], t)
            cc = z["curves"]
            for factor in [1, 16]:
                # All coarse points plus internal refinements adjacent to the optimum for each duration.
                spans = []
                for i, h in enumerate(H):
                    land = 0.35 + 0.02 * load.max() + 0.01 * h + R / 0.5
                    possible = cc[i, :, 0] >= x.alpha - 1e-10
                    kk = np.where(possible, np.minimum(area / land, 60 / np.maximum(cc[i, :, 2], 1e-12)), 0.0)
                    for j in [int(kk.argmax()), int(np.argmax(possible))]:
                        if kk.max() > 0:
                            spans.extend(range(max(0, j - 2), min(len(R) - 1, j + 2)))
                if factor == 1:
                    rr = R
                    c = cc
                else:
                    spans = np.unique(spans)
                    rr = np.unique(
                        [
                            R[j] + frac * (R[j + 1] - R[j])
                            for j in spans
                            for frac in np.linspace(0, 1, factor + 1)
                        ]
                    )
                    inner = curve(load, cf, rr)
                    rr = np.r_[R, rr]
                    c = np.concatenate([cc, inner], axis=1)
                unit = 0.35 + 0.02 * load.max() + 0.01 * H[:, None] + rr[None, :] / 0.5
                kk = np.where(
                    c[:, :, 0] >= x.alpha - 1e-10,
                    np.minimum(area / unit, 60 / np.maximum(c[:, :, 2], 1e-12)),
                    0,
                )
                ih, ir = np.unravel_index(kk.argmax(), kk.shape)
                rows.append(
                    dict(
                        site_id=s["site_id"],
                        cohort=s["cohort"],
                        alpha=x.alpha,
                        slope_deg=x.slope_deg,
                        supply_c=t,
                        local_refinement=factor,
                        kmax_mw=kk[ih, ir],
                        h=H[ih],
                        ratio=rr[ir],
                        green_share=c[ih, ir, 0],
                        grid_mw=kk[ih, ir] * c[ih, ir, 2],
                    )
                )
    z = pd.DataFrame(rows).sort_values(["cohort", "local_refinement", "supply_c"])
    z["drop_mw"] = -z.groupby(["cohort", "local_refinement"]).kmax_mw.diff()
    z.to_csv(OUT / "wp3_site_inversion_refinement.csv", index=False)


if __name__ == "__main__":
    run()
