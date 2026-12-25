// The inner loops of srxnkit.numerics, geometry.embedding and paths, compiled.
//
// Each does the additions and multiplications of its Python counterpart in the
// same order, and no two of them are fused, so that the result is the same bit
// for bit, on any number of threads: threads share out rows that do not depend
// on each other, and what is summed over rows is summed by one.
//
// Built by `python -m srxnkit.numerics.build_kernels`.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Index = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using Flags = py::array_t<bool, py::array::c_style | py::array::forcecast>;
using i64 = std::int64_t;

namespace {

// rows below which starting threads costs more than it saves
constexpr i64 FEW_PAIRS = 4000;
constexpr i64 FEW_VECTORS = 4000;

template <class T>
void need(const T& a, std::initializer_list<py::ssize_t> shape, const char* what) {
    bool ok = a.ndim() == static_cast<py::ssize_t>(shape.size());
    py::ssize_t k = 0;
    for (auto n : shape) {
        ok = ok && (n < 0 || a.shape(k) == n);
        ++k;
    }
    if (!ok) throw std::invalid_argument(std::string("wrong shape: ") + what);
}

// to the nearest whole number, halves to the even one, as numpy.round
inline double whole(double v) {
    constexpr double big = 6755399441055744.0;       // 1.5 * 2^52
    return std::fabs(v) < 1e15 ? (v + big) - big : std::nearbyint(v);
}

struct Lattice {
    std::array<double, 9> cell{}, inverse{};
    std::array<bool, 3> pbc{};
    std::vector<double> steps;                       // (steps, 3)
    double sure = std::numeric_limits<double>::infinity();
    bool periodic = false;

    Lattice(const Array& c, const Array& inv, const Flags& p, const Array& s, double half)
        : sure(half) {
        need(c, {3, 3}, "cell");
        need(inv, {3, 3}, "inverse");
        need(p, {3}, "pbc");
        need(s, {-1, 3}, "steps");
        std::copy_n(c.data(), 9, cell.begin());
        std::copy_n(inv.data(), 9, inverse.begin());
        std::copy_n(p.data(), 3, pbc.begin());
        steps.assign(s.data(), s.data() + s.size());
        periodic = pbc[0] || pbc[1] || pbc[2];
    }

    static inline void times(const double* f, const std::array<double, 9>& m, double* out) {
        for (int k = 0; k < 3; ++k) out[k] = f[0] * m[k] + f[1] * m[3 + k] + f[2] * m[6 + k];
    }

    inline void shortest(const double* d, double* out) const {
        double f[3];
        times(d, inverse, f);
        for (int k = 0; k < 3; ++k)
            if (pbc[k]) f[k] -= whole(f[k]);
        times(f, cell, out);
        double best = std::sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2]);
        if (best < sure) return;
        for (std::size_t s = 0; s < steps.size(); s += 3) {
            const double g[3] = {f[0] + steps[s], f[1] + steps[s + 1], f[2] + steps[s + 2]};
            double t[3];
            times(g, cell, t);
            const double r = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
            if (r < best) {
                best = r;
                std::copy_n(t, 3, out);
            }
        }
    }
};

Array minimum_image(const Array& d, const Lattice& lattice, int threads) {
    need(d, {-1, 3}, "displacements");
    Array out(std::vector<py::ssize_t>{d.shape(0), 3});
    const double* from = d.data();
    double* to = out.mutable_data();
    const i64 n = d.shape(0);
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && n > FEW_VECTORS)
        for (i64 k = 0; k < n; ++k) lattice.shortest(from + 3 * k, to + 3 * k);
    }
    return out;
}

// (i, j, which shift) of the pairs within the cutoff, each once; by i, and for
// each by shift and j
py::tuple neighbor_pairs(const Array& positions, const Index& of, const Array& shifts,
                         const Flags& forward, double cutoff, int threads) {
    need(positions, {-1, 3}, "positions");
    need(of, {-1}, "of");
    need(shifts, {-1, 3}, "shifts");
    need(forward, {shifts.shape(0)}, "forward");
    const double *x = positions.data(), *t = shifts.data();
    const i64 *own = of.data(), n = positions.shape(0), m = of.shape(0), s = shifts.shape(0);
    const bool* ahead = forward.data();
    for (i64 k = 0; k < m; ++k)
        if (own[k] < 0 || own[k] >= n) throw std::invalid_argument("of: no such atom");
    std::vector<std::vector<std::array<i64, 2>>> found(m);
    {
        py::gil_scoped_release release;
        double low[3], high[3];
        for (int c = 0; c < 3; ++c) {
            low[c] = std::numeric_limits<double>::infinity();
            high[c] = -low[c];
            for (i64 k = 0; k < m; ++k) {
                low[c] = std::min(low[c], x[3 * own[k] + c]);
                high[c] = std::max(high[c], x[3 * own[k] + c]);
            }
            low[c] -= cutoff;
            high[c] += cutoff;
        }
        // boxes a little wider than the cutoff: neighbors are in the next one
        i64 boxes[3];
        double width[3];
        for (int c = 0; c < 3; ++c) {
            boxes[c] = std::max<i64>(1, std::min<i64>(
                64, static_cast<i64>((high[c] - low[c]) / (cutoff * (1 + 1e-9)))));
            width[c] = (high[c] - low[c]) / static_cast<double>(boxes[c]);
        }
        const auto box = [&](double v, int c) {
            return std::max<i64>(0, std::min<i64>(
                boxes[c] - 1, static_cast<i64>((v - low[c]) / width[c])));
        };
        struct Image { double at[3]; i64 atom, shift, box; };
        std::vector<Image> images;
        images.reserve(static_cast<std::size_t>(4 * n));
        for (i64 q = 0; q < s; ++q)
            for (i64 j = 0; j < n; ++j) {
                Image p{};
                bool inside = true;
                for (int c = 0; c < 3 && inside; ++c) {
                    p.at[c] = x[3 * j + c] + t[3 * q + c];
                    inside = p.at[c] >= low[c] && p.at[c] <= high[c];
                }
                if (!inside) continue;
                p.atom = j;
                p.shift = q;
                p.box = (box(p.at[0], 0) * boxes[1] + box(p.at[1], 1)) * boxes[2]
                        + box(p.at[2], 2);
                images.push_back(p);
            }
        const i64 total = boxes[0] * boxes[1] * boxes[2];
        std::vector<i64> first(total + 1, 0);
        for (const auto& p : images) ++first[p.box + 1];
        for (i64 k = 0; k < total; ++k) first[k + 1] += first[k];
        std::vector<i64> next(first.begin(), first.end() - 1);
        std::vector<Image> sorted(images.size());
        for (const auto& p : images) sorted[next[p.box]++] = p;
        std::vector<char> looked(n, 0);
        for (i64 k = 0; k < m; ++k) looked[own[k]] = 1;
        const double limit = cutoff * cutoff;
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads) if (threads > 1 && m > 64)
        for (i64 k = 0; k < m; ++k) {
            const i64 i = own[k];
            const double* here = x + 3 * i;
            i64 from[3], to[3];
            for (int c = 0; c < 3; ++c) {
                const i64 b = box(here[c], c);
                from[c] = std::max<i64>(0, b - 1);
                to[c] = std::min<i64>(boxes[c] - 1, b + 1);
            }
            auto& mine = found[k];
            for (i64 a = from[0]; a <= to[0]; ++a)
                for (i64 b = from[1]; b <= to[1]; ++b) {
                    const i64 row = (a * boxes[1] + b) * boxes[2];
                    for (i64 e = first[row + from[2]]; e < first[row + to[2] + 1]; ++e) {
                        const Image& p = sorted[e];
                        double r = 0.0;
                        for (int c = 0; c < 3; ++c) {
                            const double v = p.at[c] - here[c];
                            r += v * v;
                        }
                        if (!(r <= limit)) continue;
                        if (looked[p.atom] && !(p.atom == i ? ahead[p.shift] : i < p.atom))
                            continue;
                        mine.push_back({p.shift, p.atom});
                    }
                }
            std::sort(mine.begin(), mine.end());
        }
    }
    i64 pairs = 0;
    for (const auto& mine : found) pairs += static_cast<i64>(mine.size());
    Index i(pairs), j(pairs), which(pairs);
    i64 *pi = i.mutable_data(), *pj = j.mutable_data(), *pw = which.mutable_data(), at = 0;
    for (i64 k = 0; k < m; ++k)
        for (const auto& p : found[k]) {
            pi[at] = own[k];
            pj[at] = p[1];
            pw[at++] = p[0];
        }
    return py::make_tuple(i, j, which);
}

// springs between points, some of them pushing only, and their pull on the
// points that may move
class Springs {
public:
    Springs(const Array& positions, const Index& mobile, const Index& first,
            const Index& second, const Array& moved, const Array& length,
            const Array& stiffness, const Flags& one_sided)
        : x_(positions.data(), positions.data() + positions.size()),
          mobile_(mobile.data(), mobile.data() + mobile.size()),
          a_(first.data(), first.data() + first.size()),
          b_(second.data(), second.data() + second.size()),
          moved_(moved.data(), moved.data() + moved.size()),
          length_(length.data(), length.data() + length.size()),
          stiff_(stiffness.data(), stiffness.data() + stiffness.size()) {
        need(positions, {-1, 3}, "positions");
        const py::ssize_t m = first.size(), n = positions.shape(0);
        need(moved, {m, 3}, "moved");
        if (second.size() != m || length.size() != m || stiffness.size() != m
            || one_sided.size() != m)
            throw std::invalid_argument("wrong shape: springs");
        for (const auto* some : {&mobile_, &a_, &b_})
            for (i64 k : *some)
                if (k < 0 || k >= n) throw std::invalid_argument("no such point");
        for (py::ssize_t k = 0; k < m; ++k)
            most_.push_back(one_sided.data()[k] ? 0.0 : std::numeric_limits<double>::infinity());
        pull_.resize(3 * m);
        off_.resize(m);
        sum_.resize(x_.size());
    }

    py::tuple energy(const Array& v, int threads) {
        const i64 free = static_cast<i64>(mobile_.size()), m = static_cast<i64>(a_.size());
        if (v.size() != 3 * free) throw std::invalid_argument("wrong shape: coordinates");
        const double* at = v.data();
        for (i64 k = 0; k < free; ++k) std::copy_n(at + 3 * k, 3, &x_[3 * mobile_[k]]);
        double total = 0.0;
        const i64 blocks = (m + BLOCK - 1) / BLOCK;
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && m > FEW_PAIRS)
        for (i64 b = 0; b < blocks; ++b) pull(b * BLOCK, std::min(m, (b + 1) * BLOCK));
        std::fill(sum_.begin(), sum_.end(), 0.0);
        for (i64 k = 0; k < m; ++k) {
            total += off_[k];
            double* to = &sum_[3 * b_[k]];
            for (int c = 0; c < 3; ++c) to[c] += pull_[3 * k + c];
        }
        for (i64 k = 0; k < m; ++k) {
            double* to = &sum_[3 * a_[k]];
            for (int c = 0; c < 3; ++c) to[c] -= pull_[3 * k + c];
        }
        Array gradient(3 * free);
        double* g = gradient.mutable_data();
        for (i64 k = 0; k < free; ++k) std::copy_n(&sum_[3 * mobile_[k]], 3, g + 3 * k);
        return py::make_tuple(total, gradient);
    }

private:
    static constexpr i64 BLOCK = 128;

    // of springs from .. to: by component, which the compiler makes vectors of
    void pull(i64 from, i64 to) {
        double d[3][BLOCK], g[BLOCK];
        const i64 n = to - from;
        for (i64 k = 0; k < n; ++k) {
            const double *p = &x_[3 * a_[from + k]], *q = &x_[3 * b_[from + k]],
                         *s = &moved_[3 * (from + k)];
            for (int c = 0; c < 3; ++c) d[c][k] = q[c] - p[c] + s[c];
        }
        const double *length = &length_[from], *stiff = &stiff_[from], *most = &most_[from];
        double* energy = &off_[from];
        for (i64 k = 0; k < n; ++k) {
            const double r0 = std::sqrt(d[0][k] * d[0][k] + d[1][k] * d[1][k]
                                        + d[2][k] * d[2][k]);
            const double r = r0 < 1e-9 ? 1e-9 : r0;
            const double by = r - length[k];
            const double off = by > most[k] ? 0.0 : by;
            g[k] = 2 * stiff[k] * off / r;
            energy[k] = stiff[k] * (off * off);
        }
        for (i64 k = 0; k < n; ++k)
            for (int c = 0; c < 3; ++c) pull_[3 * (from + k) + c] = g[k] * d[c][k];
    }

    std::vector<double> x_;
    std::vector<i64> mobile_, a_, b_;
    std::vector<double> moved_, length_, stiff_;
    std::vector<double> most_;             // how much longer it may be and still pull
    std::vector<double> pull_, off_, sum_;
};

// how near each pair comes in straight lines from d[k] to d[k] + step[k], and
// its distance at every k
py::tuple nearest_along(const Array& d, const Array& step, int threads) {
    need(d, {-1, -1, 3}, "displacements");
    const i64 times = d.shape(0), pairs = d.shape(1);
    need(step, {times - 1, pairs, 3}, "steps");
    Array nearest(pairs), length(std::vector<py::ssize_t>{times, pairs});
    const double *pd = d.data(), *ps = step.data();
    double *pn = nearest.mutable_data(), *pl = length.mutable_data();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && times * pairs > FEW_VECTORS)
        for (i64 p = 0; p < pairs; ++p) {
            double least = std::numeric_limits<double>::infinity();
            for (i64 t = 0; t < times; ++t) {
                const double* a = pd + 3 * (t * pairs + p);
                pl[t * pairs + p] = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
                if (t + 1 == times) break;
                const double* s = ps + 3 * (t * pairs + p);
                const double along = a[0] * s[0] + a[1] * s[1] + a[2] * s[2];
                const double size = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
                const double u = std::min(std::max(-along / std::max(size, 1e-12), 0.0), 1.0);
                const double v0 = a[0] + u * s[0], v1 = a[1] + u * s[1], v2 = a[2] + u * s[2];
                least = std::min(least, std::sqrt(v0 * v0 + v1 * v1 + v2 * v2));
            }
            pn[p] = least;
        }
    }
    return py::make_tuple(nearest, length);
}

// for each way, the worst moment of the summed squared shortfall of the
// distances between seen (ways, times, others, 3) and around (ways, times,
// atoms, 3) below floor (atoms, others)
Array worst_overlap(const Array& seen, const Array& around, const Array& floor,
                    const Lattice* lattice, int threads) {
    need(seen, {-1, -1, -1, 3}, "seen");
    const i64 ways = seen.shape(0), times = seen.shape(1), others = seen.shape(2);
    need(around, {ways, times, -1, 3}, "around");
    const i64 atoms = around.shape(2);
    need(floor, {atoms, others}, "floor");
    Array out(ways);
    const double *ps = seen.data(), *pa = around.data(), *pf = floor.data();
    double* to = out.mutable_data();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) num_threads(threads) \
    if (threads > 1 && ways * times * atoms * others > FEW_VECTORS)
        for (i64 w = 0; w < ways; ++w) {
            double worst = 0.0;
            for (i64 t = 0; t < times; ++t) {
                const double *s = ps + 3 * others * (w * times + t),
                             *a = pa + 3 * atoms * (w * times + t);
                double sum = 0.0;
                for (i64 i = 0; i < atoms; ++i)
                    for (i64 j = 0; j < others; ++j) {
                        double d[3];
                        for (int c = 0; c < 3; ++c) d[c] = s[3 * j + c] - a[3 * i + c];
                        if (lattice && lattice->periodic) {
                            const double v[3] = {d[0], d[1], d[2]};
                            lattice->shortest(v, d);
                        }
                        const double keep = pf[i * others + j];
                        const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        if (r2 >= keep * keep) continue;
                        const double e = 1.0 - std::sqrt(r2) / keep;
                        if (e > 0) sum += e * e;
                    }
                worst = std::max(worst, sum);
            }
            to[w] = worst;
        }
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(kernels, m) {
    m.doc() = "Compiled inner loops of srxnkit; used through srxnkit.numerics.accel.";
    m.attr("INTERFACE") = 1;
#ifdef _OPENMP
    m.attr("OPENMP") = true;
#else
    m.attr("OPENMP") = false;
#endif
    py::class_<Lattice>(m, "Lattice")
        .def(py::init<const Array&, const Array&, const Flags&, const Array&, double>(),
             py::arg("cell"), py::arg("inverse"), py::arg("pbc"), py::arg("steps"),
             py::arg("sure"));
    py::class_<Springs>(m, "Springs")
        .def(py::init<const Array&, const Index&, const Index&, const Index&, const Array&,
                      const Array&, const Array&, const Flags&>(),
             py::arg("positions"), py::arg("mobile"), py::arg("first"), py::arg("second"),
             py::arg("moved"), py::arg("length"), py::arg("stiffness"), py::arg("one_sided"))
        .def("energy", &Springs::energy, py::arg("coordinates"), py::arg("threads") = 1);
    m.def("minimum_image", &minimum_image, py::arg("d"), py::arg("lattice"),
          py::arg("threads") = 1);
    m.def("neighbor_pairs", &neighbor_pairs, py::arg("positions"), py::arg("of"),
          py::arg("shifts"), py::arg("forward"), py::arg("cutoff"), py::arg("threads") = 1);
    m.def("nearest_along", &nearest_along, py::arg("d"), py::arg("step"),
          py::arg("threads") = 1);
    m.def("worst_overlap", &worst_overlap, py::arg("seen"), py::arg("around"),
          py::arg("floor"), py::arg("lattice").none(true), py::arg("threads") = 1);
}
