#include <math.h>

void dispatch_curve_c(
    const double* load,
    const double* cf,
    const double* ratios,
    int n_steps,
    int m_ratios,
    double hours,
    double* out
) {
    const double eta = sqrt(0.85);
    const double bp = 1.0;
    const double be = hours;
    double load_sum = 0.0;
    for (int k = 0; k < n_steps; ++k) {
        load_sum += load[k];
    }
    if (be <= 1e-9) {
        for (int j = 0; j < m_ratios; ++j) {
            double rj = ratios[j];
            double d_sum = 0.0, g_sum = 0.0, g_max = 0.0, e_sum = 0.0;
            for (int k = 0; k < n_steps; ++k) {
                double gen = cf[k] * rj;
                double lk = load[k];
                double direct = gen < lk ? gen : lk;
                double grid = lk > direct ? (lk - direct) : 0.0;
                double exp_v = gen > direct ? (gen - direct) : 0.0;
                d_sum += direct;
                g_sum += grid;
                if (grid > g_max) g_max = grid;
                e_sum += exp_v;
            }
            out[j * 5 + 0] = d_sum / load_sum;
            out[j * 5 + 1] = g_sum;
            out[j * 5 + 2] = g_max;
            out[j * 5 + 3] = e_sum;
            out[j * 5 + 4] = 0.0;
        }
        return;
    }

    for (int j = 0; j < m_ratios; ++j) {
        double rj = ratios[j];
        double soc = 0.0, green = 0.0, imp = 0.0, peak = 0.0, exp_v = 0.0, cyclic = 0.0;
        for (int cycle = 0; cycle < 10; ++cycle) {
            double old = soc;
            green = 0.0;
            imp = 0.0;
            peak = 0.0;
            exp_v = 0.0;
            for (int k = 0; k < n_steps; ++k) {
                double lk = load[k];
                double gen = rj * cf[k];
                double direct = gen < lk ? gen : lk;
                double surplus = gen - direct;
                double cap_ch = (be - soc) / eta;
                if (cap_ch < 0.0) cap_ch = 0.0;
                double lim_ch = bp < cap_ch ? bp : cap_ch;
                double charge = surplus < lim_ch ? surplus : lim_ch;
                soc += eta * charge;
                double rem = lk - direct;
                double cap_dis = soc * eta;
                double lim_dis = bp < cap_dis ? bp : cap_dis;
                double discharge = rem < lim_dis ? rem : lim_dis;
                soc -= discharge / eta;
                double grid = rem - discharge;
                if (grid < 0.0) grid = 0.0;
                green += direct + discharge;
                imp += grid;
                if (grid > peak) peak = grid;
                exp_v += surplus - charge;
            }
            cyclic = fabs(soc - old);
            if (cycle >= 1 && cyclic < 1e-7) break;
        }
        out[j * 5 + 0] = green / load_sum;
        out[j * 5 + 1] = imp;
        out[j * 5 + 2] = peak;
        out[j * 5 + 3] = exp_v;
        out[j * 5 + 4] = cyclic;
    }
}
