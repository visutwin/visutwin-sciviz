# Pathline Computation for Time-Varying Flow Visualization

## Research Summary

This document synthesizes the algorithmic foundations, data structures, seeding strategies, GPU acceleration approaches, and implementation considerations for computing **pathlines** (particle trajectories in unsteady flow fields). The research is grounded in the existing VisuTwin Canvas viz pipeline, which already implements steady-state streamline tracing via RK4 in `integralLineTracer3d.h`.

**Key finding**: The transition from streamlines to pathlines is algorithmically straightforward -- the core change is that the velocity sampler gains a time parameter: `v(x)` becomes `v(x, t)`. However, the *data management* challenge is substantial: a single Isabel timestep at full resolution (500x500x100 x 3 floats) consumes ~286 MB, and all 48 timesteps would require ~13.7 GB. This makes temporal interpolation strategy, caching, and memory management the dominant engineering concerns.

**Existing infrastructure leveraged**: The `TimestepCache<T>` (sliding-window LRU with background loading), `TemporalInterpolator<T>` (Nearest/Linear/CatmullRom blending of cached timesteps), `VectorField3D` (trilinear sampling), `AnalyticVectorField3D` (already has time parameter in `SampleFn`), `LineVertex3D` (already has `.time` field), `EvalContext` (timestep/fraction/direction fields), and `IsabelDataLoader` (per-timestep wind field loading) all exist and form a coherent foundation for pathline tracing.

---

## 1. Mathematical Foundations

### 1.1 The Three Integral Curves of Flow Visualization

The three fundamental integral curve types in flow visualization are defined by distinct ODEs:

| Curve Type | ODE | Physical Meaning |
|------------|-----|------------------|
| **Streamline** | `dx/ds = v(x, t*)`, t* fixed | Tangent to instantaneous velocity field |
| **Pathline** | `dx/dt = v(x(t), t)` | Trajectory of a massless particle |
| **Streakline** | Locus of all particles released from a fixed point `x0` at all prior times `t' <= t` | Dye injection trace |
| **Timeline** | Locus of particles released simultaneously from a curve at `t0`, advected to time `t` | Material line evolution |

In steady flow (`dv/dt = 0`), all three coincide. In unsteady flow, they diverge -- often dramatically. The Isabel hurricane dataset is inherently unsteady (48 timesteps of evolving wind patterns), making pathlines the physically meaningful representation of air parcel trajectories.

**Mathematical precision**: A streamline through point `x0` at time `t*` solves the autonomous ODE `dx/ds = v(x, t*)` where `s` is a parameterization variable (arc length or integration parameter). The velocity field is frozen at `t*`. A pathline through `x0` starting at `t0` solves the non-autonomous ODE `dx/dt = v(x(t), t)` where physical time `t` is the independent variable. The distinction is that `t` advances in lockstep with the integration in pathlines, coupling the spatial trajectory to the temporal evolution of the field.

### 1.2 Pathline vs. Streamline: The Critical Algorithmic Difference

The existing `IntegralLineTracer3D` uses a sampler signature:

```cpp
using VelocitySampler3D = std::function<Vec3f(const Vec3f&)>;  // v(x) -- time-independent
```

For pathlines, the sampler must become time-dependent:

```cpp
using TimeVaryingSampler3D = std::function<Vec3f(const Vec3f&, float t)>;  // v(x, t)
```

The existing RK4 integrator advances position but holds time implicitly via fixed step count. For pathlines, time must advance explicitly and synchronously with the integration:

**Existing streamline RK4** (from `integralLineTracer3d.h`, lines 275-295):
```
k1 = v(x)
k2 = v(x + h/2 * k1)
k3 = v(x + h/2 * k2)
k4 = v(x + h * k3)
x_new = x + h/6 * (k1 + 2*k2 + 2*k3 + k4)
// time is irrelevant -- field is frozen
```

**Pathline RK4** (time-coupled):
```
k1 = v(x,           t)
k2 = v(x + h/2*k1,  t + h/2)
k3 = v(x + h/2*k2,  t + h/2)
k4 = v(x + h*k3,    t + h)
x_new = x + h/6 * (k1 + 2*k2 + 2*k3 + k4)
t_new = t + h
```

The key insight: each RK4 sub-step evaluation samples the velocity field at a *different time*. The intermediate evaluations at `t + h/2` require temporal interpolation between discrete timesteps. A single RK4 step thus requires velocity evaluation at three distinct time values: `t`, `t + h/2`, and `t + h`. When these span a timestep boundary, all three may require interpolation between different pairs of cached timestep fields.

### 1.3 Relationship Between Physical Time and Timestep Index

For the Isabel dataset, the relationship between physical time and timestep index is:

```
physical_time = timestep_index * dt
```

where `dt` is the inter-timestep interval. Isabel has 48 timesteps, nominally representing ~48 hours, so `dt ~ 1 hour`. The pathline integrator works in physical time units, while the `TimestepCache` and `TemporalInterpolator` work in timestep-index units. The conversion is:

```cpp
float physicalTimeToTimestepIndex(float t, float timeStart, float dt) {
    return (t - timeStart) / dt;
}
float timestepIndexToPhysicalTime(float idx, float timeStart, float dt) {
    return timeStart + idx * dt;
}
```

---

## 2. Integration Schemes for Pathlines

### 2.1 Fixed-Step RK4 (Simplest Extension)

This is the direct extension of the existing tracer. Pseudocode for a single pathline:

```
function tracePathline(sampler, domain, seed, t0, params):
    x = seed
    t = t0
    h = params.stepSize
    points = [(x, t)]

    for i in 0..params.steps:
        k1 = sampler(x,           t)
        k2 = sampler(x + h/2*k1,  t + h/2)
        k3 = sampler(x + h/2*k2,  t + h/2)
        k4 = sampler(x + h*k3,    t + h)

        x_new = x + h/6 * (k1 + 2*k2 + 2*k3 + k4)
        t_new = t + h

        if not domain.contains(x_new):
            break
        if |sampler(x_new, t_new)| < minVelocity:
            break
        if t_new > t_max:
            break

        x = x_new
        t = t_new
        points.append((x, t))

    return points
```

**Complexity**: Each RK4 step requires 4 field evaluations. Each field evaluation requires trilinear spatial interpolation (8 lookups) plus linear temporal interpolation (2 trilinear samples blended). Total: 4 * 2 * 8 = 64 data lookups per step in the worst case, though with caching the temporal factor drops.

**Step size selection for fixed-step**: The step size `h` is in physical time units. For Isabel, a reasonable starting value:

```
h = dt / N_substeps
```

where `dt` is the inter-timestep interval and `N_substeps` controls accuracy. With `N_substeps = 20`, we get ~20 integration steps per timestep boundary crossing. This is the VTK default approach -- vtkParticleTracerBase uses a configurable fixed step within each pipeline timestep. [CONFIRMED from VTK documentation]

**Concrete C++ implementation** (maps directly to existing `advectRk4` pattern):

```cpp
[[nodiscard]] static Vec3f advectRk4Temporal(
    const TimeVaryingSampler3D& sampler,
    const Vec3f& pos, float t, float h)
{
    const float h2 = h * 0.5f;

    const Vec3f k1 = sampler(pos, t);
    const Vec3f p1{pos[0] + k1[0]*h2, pos[1] + k1[1]*h2, pos[2] + k1[2]*h2};

    const Vec3f k2 = sampler(p1, t + h2);
    const Vec3f p2{pos[0] + k2[0]*h2, pos[1] + k2[1]*h2, pos[2] + k2[2]*h2};

    const Vec3f k3 = sampler(p2, t + h2);
    const Vec3f p3{pos[0] + k3[0]*h, pos[1] + k3[1]*h, pos[2] + k3[2]*h};

    const Vec3f k4 = sampler(p3, t + h);

    return {
        pos[0] + (k1[0] + 2.0f*(k2[0] + k3[0]) + k4[0]) * h / 6.0f,
        pos[1] + (k1[1] + 2.0f*(k2[1] + k3[1]) + k4[1]) * h / 6.0f,
        pos[2] + (k1[2] + 2.0f*(k2[2] + k3[2]) + k4[2]) * h / 6.0f,
    };
}
```

**Pros**: Simple, predictable, matches existing code structure.
**Cons**: No error control. Step size must be chosen conservatively; too large misses fine structures, too small wastes computation.

### 2.2 Dormand-Prince RK4(5) Adaptive Stepping [RECOMMENDED]

The Dormand-Prince method (DOPRI5) is the gold standard for adaptive ODE integration in flow visualization (used by MATLAB's `ode45`, SciPy's `RK45`, VTK's `vtkRungeKutta45`). It is an embedded Runge-Kutta pair: a single set of 7 function evaluations yields both a 4th-order and a 5th-order solution, and their difference estimates the local truncation error.

**Butcher Tableau** (Dormand & Prince, 1980):

```
c_i  |  a_ij
-----|-------------------------------------------
0    |
1/5  |  1/5
3/10 |  3/40       9/40
4/5  |  44/45     -56/15      32/9
8/9  |  19372/6561 -25360/2187 64448/6561 -212/729
1    |  9017/3168  -355/33     46732/5247  49/176   -5103/18656
1    |  35/384      0          500/1113    125/192  -2187/6784   11/84
-----|-------------------------------------------
b_i  |  35/384      0          500/1113    125/192  -2187/6784   11/84     0      (5th order)
b*_i |  5179/57600  0          7571/16695  393/640  -92097/339200 187/2100 1/40   (4th order)
```

**FSAL Property**: The 7th stage evaluation (`k7`) equals the 1st stage evaluation (`k1`) of the *next* step. This means each step after the first costs only 6 new function evaluations, not 7.

**Adaptive step size control**:

```
error = h * sum_i( (b_i - b*_i) * k_i )   // vector-valued error estimate
err_norm = |error| / tolerance

if err_norm <= 1:
    // Step accepted
    h_new = 0.9 * h * (1 / err_norm)^(1/5)   // safety factor 0.9
    h_new = clamp(h_new, 0.2 * h, 5.0 * h)   // limit growth/shrinkage
else:
    // Step rejected, retry with smaller h
    h_new = 0.9 * h * (1 / err_norm)^(1/4)
    h_new = max(h_new, 0.2 * h)
    // Do NOT advance x or t; re-evaluate with h_new
```

**Complete Dormand-Prince pathline C++ implementation**:

```cpp
struct DormandPrinceParams {
    float initialStepSize = 0.05f;  // initial h
    float tolerance = 1.0e-6f;      // local error tolerance
    float minStepSize = 1.0e-10f;
    float maxStepSize = 1.0f;       // typically 0.5 * (tMax - t0) or one timestep dt
    float safetyFactor = 0.9f;
    float minGrowth = 0.2f;         // h_new >= 0.2 * h_old
    float maxGrowth = 5.0f;         // h_new <= 5.0 * h_old
    int maxRejections = 100;        // consecutive rejections before giving up
};

struct DormandPrinceResult {
    Vec3f position;
    float time;
    Vec3f k7;      // FSAL: reuse as k1 of next step
    float hNext;   // recommended step size for next step
    bool accepted;
};

[[nodiscard]] static DormandPrinceResult advectDormandPrince(
    const TimeVaryingSampler3D& sampler,
    const Vec3f& x, float t, float h,
    const Vec3f& k1_fsal,  // from previous step's k7, or fresh evaluation
    const DormandPrinceParams& dp)
{
    // Dormand-Prince coefficients (compile-time constants)
    constexpr float a21 = 1.0f/5.0f;
    constexpr float a31 = 3.0f/40.0f,   a32 = 9.0f/40.0f;
    constexpr float a41 = 44.0f/45.0f,  a42 = -56.0f/15.0f,  a43 = 32.0f/9.0f;
    constexpr float a51 = 19372.0f/6561.0f, a52 = -25360.0f/2187.0f,
                    a53 = 64448.0f/6561.0f, a54 = -212.0f/729.0f;
    constexpr float a61 = 9017.0f/3168.0f,  a62 = -355.0f/33.0f,
                    a63 = 46732.0f/5247.0f,  a64 = 49.0f/176.0f,
                    a65 = -5103.0f/18656.0f;
    constexpr float a71 = 35.0f/384.0f, a73 = 500.0f/1113.0f,
                    a74 = 125.0f/192.0f, a75 = -2187.0f/6784.0f,
                    a76 = 11.0f/84.0f;

    // Error coefficients: e_i = b_i - b*_i
    constexpr float e1 = 35.0f/384.0f - 5179.0f/57600.0f;
    constexpr float e3 = 500.0f/1113.0f - 7571.0f/16695.0f;
    constexpr float e4 = 125.0f/192.0f - 393.0f/640.0f;
    constexpr float e5 = -2187.0f/6784.0f + 92097.0f/339200.0f;
    constexpr float e6 = 11.0f/84.0f - 187.0f/2100.0f;
    constexpr float e7 = -1.0f/40.0f;

    const Vec3f& k1 = k1_fsal;

    // Stage 2
    Vec3f p2 = {x[0] + h*a21*k1[0], x[1] + h*a21*k1[1], x[2] + h*a21*k1[2]};
    Vec3f k2 = sampler(p2, t + h/5.0f);

    // Stage 3
    Vec3f p3 = {x[0] + h*(a31*k1[0] + a32*k2[0]),
                x[1] + h*(a31*k1[1] + a32*k2[1]),
                x[2] + h*(a31*k1[2] + a32*k2[2])};
    Vec3f k3 = sampler(p3, t + 3.0f*h/10.0f);

    // Stage 4
    Vec3f p4 = {x[0] + h*(a41*k1[0] + a42*k2[0] + a43*k3[0]),
                x[1] + h*(a41*k1[1] + a42*k2[1] + a43*k3[1]),
                x[2] + h*(a41*k1[2] + a42*k2[2] + a43*k3[2])};
    Vec3f k4 = sampler(p4, t + 4.0f*h/5.0f);

    // Stage 5
    Vec3f p5 = {x[0] + h*(a51*k1[0] + a52*k2[0] + a53*k3[0] + a54*k4[0]),
                x[1] + h*(a51*k1[1] + a52*k2[1] + a53*k3[1] + a54*k4[1]),
                x[2] + h*(a51*k1[2] + a52*k2[2] + a53*k3[2] + a54*k4[2])};
    Vec3f k5 = sampler(p5, t + 8.0f*h/9.0f);

    // Stage 6
    Vec3f p6 = {x[0] + h*(a61*k1[0] + a62*k2[0] + a63*k3[0] + a64*k4[0] + a65*k5[0]),
                x[1] + h*(a61*k1[1] + a62*k2[1] + a63*k3[1] + a64*k4[1] + a65*k5[1]),
                x[2] + h*(a61*k1[2] + a62*k2[2] + a63*k3[2] + a64*k4[2] + a65*k5[2])};
    Vec3f k6 = sampler(p6, t + h);

    // 5th-order solution (used for stepping)
    Vec3f x5 = {x[0] + h*(a71*k1[0] + a73*k3[0] + a74*k4[0] + a75*k5[0] + a76*k6[0]),
                x[1] + h*(a71*k1[1] + a73*k3[1] + a74*k4[1] + a75*k5[1] + a76*k6[1]),
                x[2] + h*(a71*k1[2] + a73*k3[2] + a74*k4[2] + a75*k5[2] + a76*k6[2])};

    // Stage 7 (FSAL)
    Vec3f k7 = sampler(x5, t + h);

    // Error estimate
    Vec3f err = {h * (e1*k1[0] + e3*k3[0] + e4*k4[0] + e5*k5[0] + e6*k6[0] + e7*k7[0]),
                 h * (e1*k1[1] + e3*k3[1] + e4*k4[1] + e5*k5[1] + e6*k6[1] + e7*k7[1]),
                 h * (e1*k1[2] + e3*k3[2] + e4*k4[2] + e5*k5[2] + e6*k6[2] + e7*k7[2])};

    float errNorm = std::sqrt(err[0]*err[0] + err[1]*err[1] + err[2]*err[2]) / dp.tolerance;

    DormandPrinceResult result;
    if (errNorm <= 1.0f) {
        // Accept step
        result.position = x5;
        result.time = t + h;
        result.k7 = k7;
        result.accepted = true;
        // Grow step size
        if (errNorm > 1.0e-12f) {
            result.hNext = std::clamp(
                dp.safetyFactor * h * std::pow(1.0f / errNorm, 0.2f),
                dp.minGrowth * h, dp.maxGrowth * h);
        } else {
            result.hNext = std::min(dp.maxGrowth * h, dp.maxStepSize);
        }
    } else {
        // Reject step
        result.position = x;
        result.time = t;
        result.k7 = k1;  // reuse original k1
        result.accepted = false;
        result.hNext = std::max(
            dp.safetyFactor * h * std::pow(1.0f / errNorm, 0.25f),
            dp.minGrowth * h);
    }
    result.hNext = std::clamp(result.hNext, dp.minStepSize, dp.maxStepSize);
    return result;
}
```

**Advantage for pathlines specifically**: In a time-varying field, different spatial regions evolve at different rates. Adaptive stepping automatically takes small steps in regions of rapid temporal change (e.g., near the hurricane eye wall) and large steps in slowly-varying regions (e.g., far-field ambient flow). Fixed-step RK4 cannot do this.

### 2.3 Cash-Karp RK4(5)

An alternative embedded pair with slightly different stability properties. Less commonly used than Dormand-Prince but appears in Numerical Recipes. The coefficients are:

```
b_i  = [37/378, 0, 250/621, 125/594, 0, 512/1771]       (5th order)
b*_i = [2825/27648, 0, 18575/48384, 13525/55296, 277/14336, 1/4]  (4th order)
```

No FSAL property, so it requires 6 evaluations per step (vs. effectively 6 for Dormand-Prince due to FSAL). Dormand-Prince is preferred.

### 2.4 Euler (Baseline, Not Recommended for Production)

```
x_new = x + h * v(x, t)
t_new = t + h
```

First-order. Error is O(h^2) per step, O(h) globally. Useful only for quick prototyping or when the field is very smooth and step size is very small. The existing tracer supports Euler as a fallback; pathline extension is trivial.

### 2.5 Step Size Constraints and CFL-Like Conditions

For pathline tracing, two distinct step-size constraints apply:

**Spatial CFL condition**: The step should not skip over more than one grid cell in any direction:
```
h_spatial < min(dx, dy, dz) / |v_max|
```
where `dx`, `dy`, `dz` are the grid spacings and `|v_max|` is the maximum velocity magnitude. For Isabel at full resolution (spacing ~4.0 units) with max wind ~80 m/s:
```
h_spatial < 4.0 / 80.0 = 0.05 time units
```

**Temporal CFL condition**: The step should not skip over a timestep boundary without sufficient temporal interpolation samples:
```
h_temporal < dt / N_min
```
where `dt` is the inter-timestep interval and `N_min` is the minimum number of samples per timestep transition (typically 5-20 for adequate accuracy). For Isabel with hourly timesteps and `N_min = 20`:
```
h_temporal < 1.0 / 20.0 = 0.05 time units
```

**Combined constraint**: `h < min(h_spatial, h_temporal)`. For adaptive methods, this sets `maxStepSize`.

**Velocity-scaled adaptive initial step**: A robust heuristic from Hairer & Wanner (1993):
```cpp
float estimateInitialStep(const TimeVaryingSampler3D& sampler,
                          const Vec3f& x0, float t0,
                          float tolerance, const Domain3D& domain)
{
    Vec3f v0 = sampler(x0, t0);
    float speed = std::sqrt(v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2]);
    float domainScale = std::max({domain.extentX(), domain.extentY(), domain.extentZ()});

    // h0 such that displacement is ~tolerance * domain_scale
    float h0 = (speed > 1e-10f) ? tolerance * domainScale / speed : tolerance;

    // Evaluate derivative change to refine
    Vec3f x1 = {x0[0] + h0*v0[0], x0[1] + h0*v0[1], x0[2] + h0*v0[2]};
    Vec3f v1 = sampler(x1, t0 + h0);
    float dv = std::sqrt((v1[0]-v0[0])*(v1[0]-v0[0]) +
                          (v1[1]-v0[1])*(v1[1]-v0[1]) +
                          (v1[2]-v0[2])*(v1[2]-v0[2]));
    float h1 = (dv > 1e-15f) ? std::sqrt(tolerance / dv) : 100.0f * h0;

    return std::min({h0, h1, 1.0f});  // cap at 1.0 time units
}
```

### 2.6 Streakline and Timeline Computation (Related Extensions)

For completeness, since these share the same time-varying sampler infrastructure:

**Streakline** from injection point `x0`:
```
At each visualization time t_vis:
    for t_release in [t_start, t_start+dt, ..., t_vis]:
        trace pathline from (x0, t_release) to t_vis
        record endpoint
    connect endpoints to form streakline polyline
```

**Timeline** from an initial curve C at `t0`:
```
Sample N points on C
Trace pathlines from each point starting at t0
At each visualization time t_vis, connect the advected positions
```

Both reduce to multiple pathline computations with different seed times.

---

## 3. Temporal Interpolation of Discrete Vector Fields

### 3.1 The Core Challenge: Bridging Discrete Snapshots

The pathline ODE `dx/dt = v(x, t)` requires evaluating `v` at *arbitrary* times, but the dataset provides `v` only at discrete timesteps `{t_0, t_1, ..., t_{N-1}}`. Each RK4 step evaluates `v` at 4 different (x, t) pairs, with the t-values typically falling *between* stored timesteps. Temporal interpolation fills this gap.

The quality of temporal interpolation directly affects pathline accuracy. Poor interpolation introduces artificial temporal diffusion (smoothing rapid changes) or temporal aliasing (missing fast dynamics between snapshots).

### 3.2 Linear Temporal Interpolation [RECOMMENDED FOR FIRST IMPLEMENTATION]

Given two adjacent timestep fields `V_n` at time `t_n` and `V_{n+1}` at time `t_{n+1}`:

```
v(x, t) = (1 - alpha) * V_n.sampleTrilinear(x) + alpha * V_{n+1}.sampleTrilinear(x)

where alpha = (t - t_n) / (t_{n+1} - t_n),  clamped to [0, 1]
```

This is **spatiotemporally separable**: trilinear spatial interpolation (8 lookups per field) is performed independently at each timestep, then the two results are blended linearly in time. The result is **quadrilinear interpolation** (trilinear in space + linear in time).

**Concrete C++ sampler using existing infrastructure**:

```cpp
/// Time-varying sampler that wraps two VectorField3D snapshots.
/// The two fields must share the same domain and grid dimensions.
struct LinearTemporalSampler3D {
    const VectorField3D* fieldA = nullptr;  // earlier timestep
    const VectorField3D* fieldB = nullptr;  // later timestep
    float timeA = 0.0f;                     // physical time of fieldA
    float timeB = 1.0f;                     // physical time of fieldB

    [[nodiscard]] Vec3f operator()(const Vec3f& pos, float t) const {
        if (!fieldA || !fieldB) return {0.0f, 0.0f, 0.0f};

        float alpha = (timeB > timeA) ? (t - timeA) / (timeB - timeA) : 0.0f;
        alpha = std::clamp(alpha, 0.0f, 1.0f);

        const Vec3f vA = fieldA->sampleTrilinear(pos);
        const Vec3f vB = fieldB->sampleTrilinear(pos);

        return {
            (1.0f - alpha) * vA[0] + alpha * vB[0],
            (1.0f - alpha) * vA[1] + alpha * vB[1],
            (1.0f - alpha) * vA[2] + alpha * vB[2]
        };
    }
};
```

**Cost analysis**: 2 trilinear lookups = 16 data fetches per evaluation. With 4 evaluations per RK4 step, that is 64 data fetches per step. At 20 steps per timestep transition (for sufficient CFL compliance), tracing one pathline across all 48 Isabel timesteps requires ~20 * 47 * 64 = ~60,000 data fetches. This is entirely CPU-cache-friendly for subsampled data.

**Limitation**: Linear interpolation assumes velocity varies linearly between timesteps. It cannot represent accelerating flow. If the timestep interval is large relative to the flow dynamics, this introduces temporal aliasing. For Isabel, each timestep represents ~1 hour -- adequate for large-scale hurricane dynamics (the eye moves ~10-50 km/hr) but potentially insufficient for fine-scale convective features (updrafts can change on minute timescales).

### 3.3 Cubic Temporal Interpolation (Catmull-Rom)

Requires 4 consecutive timesteps: `V_{n-1}, V_n, V_{n+1}, V_{n+2}`. Uses Catmull-Rom spline in time:

```
v(x, t) = 0.5 * ((-a + 2a^2 - a^3) * V_{n-1}.sample(x)
               + (2 - 5a^2 + 3a^3) * V_n.sample(x)
               + (a + 4a^2 - 3a^3) * V_{n+1}.sample(x)
               + (-a^2 + a^3) * V_{n+2}.sample(x))

where a = (t - t_n) / (t_{n+1} - t_n)
```

**C++ implementation** (extends the linear sampler pattern):

```cpp
struct CatmullRomTemporalSampler3D {
    const VectorField3D* fields[4] = {};  // V_{n-1}, V_n, V_{n+1}, V_{n+2}
    float times[4] = {};                   // physical times

    [[nodiscard]] Vec3f operator()(const Vec3f& pos, float t) const {
        // Compute parameter a in [0, 1] between fields[1] and fields[2]
        float dt = times[2] - times[1];
        float a = (dt > 1e-10f) ? (t - times[1]) / dt : 0.0f;
        a = std::clamp(a, 0.0f, 1.0f);

        float a2 = a * a;
        float a3 = a2 * a;

        float w0 = 0.5f * (-a  + 2.0f*a2 - a3);
        float w1 = 0.5f * (2.0f - 5.0f*a2 + 3.0f*a3);
        float w2 = 0.5f * (a + 4.0f*a2 - 3.0f*a3);
        float w3 = 0.5f * (-a2 + a3);

        Vec3f v0 = fields[0]->sampleTrilinear(pos);
        Vec3f v1 = fields[1]->sampleTrilinear(pos);
        Vec3f v2 = fields[2]->sampleTrilinear(pos);
        Vec3f v3 = fields[3]->sampleTrilinear(pos);

        return {
            w0*v0[0] + w1*v1[0] + w2*v2[0] + w3*v3[0],
            w0*v0[1] + w1*v1[1] + w2*v2[1] + w3*v3[1],
            w0*v0[2] + w1*v1[2] + w2*v2[2] + w3*v3[2]
        };
    }
};
```

**Pros**: C1-continuous temporal interpolation; better preserves accelerating flow features.
**Cons**: Requires 4 timesteps in memory simultaneously (4x the memory of a single timestep). 4x the spatial sampling cost per evaluation. Marginal benefit unless timestep spacing is large.

**Note**: The existing `TemporalInterpolator<VectorField3D>::blendCatmullRom()` in `temporalInterpolator.h` already implements Catmull-Rom blending at the per-voxel level. However, that function produces a *complete blended field* which is then sampled. For pathline tracing, the more efficient approach is to sample the 4 fields at the query position first, then blend the 4 Vec3f results -- avoiding the cost of blending the entire volume.

**Recommendation**: Start with linear. Only upgrade to cubic if temporal artifacts are visible (e.g., particle paths showing non-physical kinks at timestep boundaries).

### 3.4 Higher-Order: Hermite Interpolation with Temporal Derivatives

If the simulation also provides `dv/dt` at each timestep (rare for archived datasets like Isabel, but possible for coupled simulations), cubic Hermite interpolation uses both values and derivatives at two timesteps:

```
v(x, t) = h00(a)*V_n(x) + h10(a)*dt*dV_n/dt(x)
         + h01(a)*V_{n+1}(x) + h11(a)*dt*dV_{n+1}/dt(x)
```

This achieves C1 continuity with only 2 timesteps but requires derivative data. Not applicable to Isabel. Could be approximated by computing finite-difference temporal derivatives from three timesteps, but this adds complexity for marginal benefit.

### 3.5 Interpolation Consistency Across RK4 Sub-Steps

A subtle correctness issue: within a single RK4 step, the 4 stage evaluations sample at times `{t, t+h/2, t+h/2, t+h}`. When `t+h/2` or `t+h` crosses a timestep boundary, the integrator needs different pairs of cached fields for different stages within the *same* RK4 step.

**Example**: Suppose timestep fields are stored at `t=5.0` and `t=6.0`, the current position is at `t=5.8`, and `h=0.4`:
- Stage k1: sample at `t=5.8` -- interpolate between fields 5 and 6
- Stage k2: sample at `t=6.0` -- exactly at field 6
- Stage k3: sample at `t=6.0` -- exactly at field 6
- Stage k4: sample at `t=6.2` -- interpolate between fields 6 and 7

This means fields 5, 6, AND 7 must be available during a single RK4 step. The sliding window must be aware of this:

```cpp
/// Minimum window size for temporal interpolation during RK4 pathline tracing.
/// Linear interpolation needs 2 fields at any instant, but an RK4 step spanning
/// a timestep boundary may need fields at 3 consecutive indices.
/// Catmull-Rom needs 4 fields at any instant; an RK4 step spanning a boundary
/// may need 5 consecutive indices in the worst case.
constexpr int MIN_WINDOW_LINEAR = 3;    // not 2!
constexpr int MIN_WINDOW_CATMULL_ROM = 5;  // not 4!
```

The `TimestepCache` with its default capacity of 12 slots easily accommodates this.

---

## 4. Data Structures for Time-Varying Fields

### 4.1 Memory Budget Analysis

| Isabel Configuration | Memory Required |
|---------------------|-----------------|
| 1 timestep, full res (500x500x100 x Vec3f) | ~286 MB |
| 2 timesteps (for linear interp) | ~572 MB |
| 3 timesteps (RK4 boundary crossing) | ~858 MB |
| 5 timesteps (sliding window) | ~1.43 GB |
| All 48 timesteps | ~13.7 GB |
| 1 timestep, 4x subsample (125x125x25 x Vec3f) | ~4.5 MB |
| All 48 timesteps, 4x subsample | ~214 MB |
| 1 timestep, 2x subsample (250x250x50 x Vec3f) | ~36 MB |
| All 48 timesteps, 2x subsample | ~1.7 GB |

The existing `loadIsabelWind()` loads a single timestep. For pathlines, we need at minimum two (preferably three) consecutive timesteps loaded simultaneously for temporal interpolation.

### 4.2 Architecture A: Full Preload (Small Datasets / Subsampled)

Load all timesteps into a contiguous array:

```cpp
struct TimeVaryingFieldPreloaded {
    std::vector<VectorField3D> timesteps;  // timesteps[0..N-1]
    std::vector<float> times;              // physical time of each step
    Domain3D domain;

    Vec3f sample(const Vec3f& pos, float t) const {
        // Binary search for bracketing timesteps
        auto it = std::lower_bound(times.begin(), times.end(), t);
        int idx = std::max(0, (int)std::distance(times.begin(), it) - 1);
        idx = std::min(idx, (int)timesteps.size() - 2);

        float alpha = (t - times[idx]) / (times[idx+1] - times[idx]);
        alpha = std::clamp(alpha, 0.0f, 1.0f);

        Vec3f vA = timesteps[idx].sampleTrilinear(pos);
        Vec3f vB = timesteps[idx+1].sampleTrilinear(pos);
        return lerp(vA, vB, alpha);
    }
};
```

**Memory for Isabel**: 48 timesteps x ~286 MB = ~13.7 GB (impractical at full resolution). At 4x subsample: 48 x ~4.5 MB = ~214 MB (very manageable). At 2x subsample: 48 x ~36 MB = ~1.7 GB (feasible on 16+ GB machines).

**Best for**: Subsampled datasets, small timestep counts, interactive exploration where any timestep may be needed immediately.

### 4.3 Architecture B: Sliding Window with TimestepCache [RECOMMENDED]

Leverages the existing `TimestepCache<VectorField3D>` infrastructure directly.

**Key integration point**: The `TimestepCache` already provides:
- Thread-safe LRU eviction
- Background loader thread with prefetch
- `getTimestep(int index) -> shared_ptr<VectorField3D>`
- `requestTimestep(int index)` for non-blocking prefetch
- `updatePrefetch(currentIndex, direction, frame)` for playback-aware caching

**Pathline-specific adapter wrapping TimestepCache**:

```cpp
/// Time-varying vector field adapter that wraps TimestepCache<VectorField3D>
/// and provides the TimeVaryingSampler3D interface needed by PathlineTracer3D.
///
/// Manages timestep-boundary crossings during pathline integration by
/// ensuring the required timestep fields are loaded and interpolating
/// between them at arbitrary query times.
struct CachedTimeVaryingField3D {
    TimestepCache<VectorField3D>* cache = nullptr;
    int totalTimesteps = 0;
    float timeStart = 0.0f;   // physical time of timestep 0
    float dt = 1.0f;           // inter-timestep interval
    Domain3D domain{};

    /// Blocking preload of the initial window.
    void preload(int fromStep, int toStep) {
        for (int i = fromStep; i <= toStep && i < totalTimesteps; ++i) {
            cache->requestTimestep(i);
        }
        for (int i = fromStep; i <= toStep && i < totalTimesteps; ++i) {
            cache->waitForReady(i, std::chrono::milliseconds(30000));
        }
    }

    /// Ensure the timesteps needed for time t are loaded or being loaded.
    void ensureLoaded(float t) const {
        int idx = stepForTime(t);
        cache->requestTimestep(idx);
        cache->requestTimestep(std::min(idx + 1, totalTimesteps - 1));
        // For RK4 boundary-crossing safety:
        if (idx + 2 < totalTimesteps) {
            cache->requestTimestep(idx + 2);
        }
    }

    /// Sample velocity at (pos, t) with quadrilinear interpolation.
    [[nodiscard]] Vec3f sample(const Vec3f& pos, float t) const {
        int idxA = stepForTime(t);
        int idxB = std::min(idxA + 1, totalTimesteps - 1);

        auto fieldA = cache->getTimestep(idxA);
        auto fieldB = cache->getTimestep(idxB);

        if (!fieldA && !fieldB) return {0.0f, 0.0f, 0.0f};
        if (!fieldA) return fieldB->sampleTrilinear(pos);
        if (!fieldB) return fieldA->sampleTrilinear(pos);

        float tA = timeForStep(idxA);
        float tB = timeForStep(idxB);
        float alpha = (tB > tA) ? std::clamp((t - tA) / (tB - tA), 0.0f, 1.0f) : 0.0f;

        Vec3f vA = fieldA->sampleTrilinear(pos);
        Vec3f vB = fieldB->sampleTrilinear(pos);
        return {
            (1.0f - alpha) * vA[0] + alpha * vB[0],
            (1.0f - alpha) * vA[1] + alpha * vB[1],
            (1.0f - alpha) * vA[2] + alpha * vB[2]
        };
    }

    [[nodiscard]] bool contains(const Vec3f& pos, float t) const {
        return domain.contains(pos) &&
               t >= timeStart &&
               t <= timeStart + (totalTimesteps - 1) * dt;
    }

    [[nodiscard]] float timeForStep(int idx) const { return timeStart + idx * dt; }
    [[nodiscard]] int stepForTime(float t) const {
        return std::clamp(static_cast<int>(std::floor((t - timeStart) / dt)),
                          0, totalTimesteps - 2);
    }
    [[nodiscard]] float duration() const { return (totalTimesteps - 1) * dt; }
};
```

**Memory**: Controlled by `TimestepCacheConfig::capacity`. With default 12 slots at full-res Isabel: 12 x ~286 MB = ~3.4 GB. With 12 slots at 4x subsample: 12 x ~4.5 MB = ~54 MB.

**Prefetch optimization**: Since pathlines advance monotonically in time (for forward tracing), the `updatePrefetch()` call with `direction = +1` ensures the next few timesteps are loading in the background while the current integration proceeds. The background loader thread overlaps I/O with computation.

### 4.4 Architecture C: LRU Cache (Non-Sequential Access Patterns)

For streaklines or interactive scrubbing where time may jump backward, the `TimestepCache` already provides LRU semantics. No additional adapter is needed -- `CachedTimeVaryingField3D` above works for both sequential and random access patterns.

### 4.5 Proposed C++ Type: `TimeVaryingVectorField3D`

Unifying the preloaded and cached approaches behind a common interface:

```cpp
/// Cache / data-access policy.
enum class TimeVaryingFieldPolicy : uint8_t {
    Preloaded,      ///< All timesteps in memory (Architecture A).
    CachedSliding,  ///< Sliding-window with TimestepCache (Architecture B).
};

/// Time-varying 3D vector field with pluggable temporal management.
struct TimeVaryingVectorField3D {
    using LoadFn = std::function<std::shared_ptr<VectorField3D>(int timestepIndex)>;

    Domain3D domain{};
    int totalTimesteps = 0;
    float timeStart = 0.0f;
    float timeStep = 1.0f;

    /// Sample the velocity at position (x) and time (t), with
    /// quadrilinear interpolation (trilinear spatial + linear temporal).
    [[nodiscard]] Vec3f sample(const Vec3f& pos, float t) const;

    /// Sample velocity magnitude at (x, t).
    [[nodiscard]] float sampleMagnitude(const Vec3f& pos, float t) const;

    /// Check if (x, t) is within the spatiotemporal domain.
    [[nodiscard]] bool contains(const Vec3f& pos, float t) const;

    // --- Lifecycle ---
    void setLoader(LoadFn fn);
    void preload(int fromStep, int toStep);
    void setWindowSize(int n);
    void setCachePolicy(TimeVaryingFieldPolicy policy);

    // --- Metadata ---
    [[nodiscard]] float timeForStep(int idx) const;
    [[nodiscard]] int stepForTime(float t) const;
    [[nodiscard]] float duration() const;

    uint64_t version = 0;
};
```

This type satisfies a concept for generic algorithms:

```cpp
template <typename T>
concept TimeVaryingFieldSamplable3D = requires(const T& field, const Vec3f& pos, float t) {
    { field.sample(pos, t) } -> std::convertible_to<Vec3f>;
    { field.contains(pos, t) } -> std::convertible_to<bool>;
    { field.domain } -> std::convertible_to<const Domain3D&>;
};
```

---

## 5. Seeding Strategies for Pathlines

### 5.1 Streamline vs. Pathline Seeding Philosophy

**Streamline seeding**: Seeds are placed in space at a fixed time. The goal is spatial coverage of the instantaneous flow. Common strategies (uniform grid, random, importance-based on vorticity) apply.

**Pathline seeding**: Seeds are placed in *spacetime*. Each seed has both a position `x0` and a release time `t0`. The goal shifts to capturing the *temporal evolution* of flow features.

### 5.2 Pathline Seeding Strategies

#### 5.2.1 Simultaneous Release (t0 = const)

All seeds are released at the same time (typically t=0). This is the simplest strategy and directly analogous to streamline seeding. The resulting pathlines show where different fluid parcels end up over time.

```
Seeds: { (x_i, t0=0) }  for i = 1..N
```

**Best for**: Showing transport and mixing, answering "where do particles from this region go?"

**Isabel application**: Seed a plane at the hurricane eye wall altitude at t=0, trace forward through all 48 timesteps to visualize how the eye wall evolves.

#### 5.2.2 Continuous Re-Seeding (Streakline-Like)

Seeds are released from fixed spatial positions at regular time intervals. This builds up a temporal history:

```
for each source point x_j:
    for t_release in [0, dt, 2*dt, ..., T]:
        trace pathline from (x_j, t_release)
```

**Best for**: Mimicking dye injection experiments. Reveals temporal flow structure at fixed observation points.

#### 5.2.3 Staggered Release

Seeds at different locations are released at different times, matched to when a flow feature passes through:

```
Seeds: { (x_i, t_i) }  where t_i is feature-dependent
```

**Best for**: Tracking specific phenomena (e.g., release seeds ahead of the hurricane eye as it moves).

#### 5.2.4 Importance-Based Temporal Seeding

Concentrate seeds at times of rapid flow change. Measure temporal derivative magnitude across the domain:

```
importance(t) = integral_domain( |V(x, t+dt) - V(x, t)| / dt ) dx
```

Place more seeds at times where `importance(t)` is high. McLoughlin et al. (2015) presented methods to visualize seeding sensitivity that quantify similarity between pathlines using input-parameter visualization, enabling informed seed placement in unsteady flow. [CONFIRMED from Computer Graphics International 2015]

#### 5.2.5 Feature-Tracking Seeding

Identify coherent flow features (vortex cores, separation lines) at each timestep and seed pathlines at their locations. This requires a feature-detection pass but produces pathlines that track the evolution of physically meaningful structures.

### 5.3 Proposed Seed Type Extension

The existing `SeedSet3D` stores `std::vector<Vec3f> positions`. For pathlines:

```cpp
struct PathlineSeed3D {
    Vec3f position{0.0f, 0.0f, 0.0f};
    float releaseTime = 0.0f;
};

struct PathlineSeedSet3D {
    std::vector<PathlineSeed3D> seeds{};
    SeedSpace3D space = SeedSpace3D::World;

    [[nodiscard]] bool empty() const { return seeds.empty(); }
    [[nodiscard]] size_t size() const { return seeds.size(); }

    /// Create a simultaneous-release seed set from an existing SeedSet3D.
    static PathlineSeedSet3D fromSeedSet(const SeedSet3D& spatial, float t0 = 0.0f) {
        PathlineSeedSet3D result;
        result.space = spatial.space;
        result.seeds.reserve(spatial.positions.size());
        for (const auto& pos : spatial.positions) {
            result.seeds.push_back({pos, t0});
        }
        return result;
    }

    /// Create a continuous-release seed set: N points x M release times.
    static PathlineSeedSet3D continuousRelease(
        const std::vector<Vec3f>& positions,
        float tStart, float tEnd, int numReleases)
    {
        PathlineSeedSet3D result;
        float dt = (numReleases > 1) ? (tEnd - tStart) / (numReleases - 1) : 0.0f;
        result.seeds.reserve(positions.size() * numReleases);
        for (int r = 0; r < numReleases; ++r) {
            float tRelease = tStart + r * dt;
            for (const auto& pos : positions) {
                result.seeds.push_back({pos, tRelease});
            }
        }
        return result;
    }
};
```

---

## 6. Memory and Compute Considerations

### 6.1 Sliding Window Cache Integration

Pathlines require vector field data at multiple times simultaneously. The existing `TimestepCache<VectorField3D>` is designed exactly for this use case. Key integration points:

**Prefetch strategy during pathline tracing**: Because pathlines advance monotonically in time (forward tracing), we can predict which timesteps will be needed:

```cpp
/// Called before each integration step to hint the cache.
/// Ensures the current and next bracketing timesteps are loaded,
/// and prefetches the one after that for RK4 boundary crossing.
void prefetchForPathline(TimestepCache<VectorField3D>& cache,
                          float currentTime, float stepSize,
                          float dt, float timeStart)
{
    int currentIdx = static_cast<int>(std::floor((currentTime - timeStart) / dt));
    int nextIdx = static_cast<int>(std::floor((currentTime + stepSize - timeStart) / dt));
    int aheadIdx = nextIdx + 1;

    cache.requestTimestep(std::max(0, currentIdx));
    cache.requestTimestep(std::max(0, currentIdx + 1));
    if (nextIdx != currentIdx) {
        cache.requestTimestep(std::max(0, nextIdx));
        cache.requestTimestep(std::min(nextIdx + 1, cache.config().totalTimesteps - 1));
    }
    if (aheadIdx < cache.config().totalTimesteps) {
        cache.requestTimestep(aheadIdx);
    }
}
```

### 6.2 Batch Tracing and Cache Efficiency

When tracing many pathlines simultaneously (e.g., 1000 seeds with simultaneous release), all particles are at approximately the same time. This means they all need the same pair of cached timesteps, maximizing cache hit rate.

**Optimal batch ordering**: Sort seeds by expected trace duration or by release time. Group pathlines that will cross the same timestep boundaries together:

```cpp
/// Trace all pathlines in a batch, ordered by release time.
/// This ensures the cache window advances monotonically.
LineSet3D traceBatch(const CachedTimeVaryingField3D& field,
                     PathlineSeedSet3D& seeds,
                     const PathlineTrace3DParams& params)
{
    // Sort seeds by release time (earliest first)
    std::sort(seeds.seeds.begin(), seeds.seeds.end(),
              [](const PathlineSeed3D& a, const PathlineSeed3D& b) {
                  return a.releaseTime < b.releaseTime;
              });

    LineSet3D result;
    PathlineTracer3D tracer;

    // For simultaneous release: trace all in one pass (cache-optimal)
    // For staggered release: group by release time epoch
    for (size_t i = 0; i < seeds.seeds.size(); ++i) {
        const auto& seed = seeds.seeds[i];
        auto sampler = [&field](const Vec3f& pos, float t) -> Vec3f {
            return field.sample(pos, t);
        };

        Polyline3D line = tracer.trace(sampler, field.domain,
                                        seed.position, seed.releaseTime,
                                        params, i);
        if (line.vertices.size() >= params.minPoints) {
            result.add(std::move(line));
        }
    }
    return result;
}
```

### 6.3 Memory Optimization: Field-on-Demand vs. Pre-Blended

Two approaches for temporal interpolation within the integration loop:

**Approach 1: Sample-then-blend** (recommended). For each velocity query `v(x, t)`, independently sample both bracketing fields and blend. No intermediate storage:
```
Cost per query: 2 trilinear lookups + 1 lerp = ~16 scalar reads + 3 FMAs
Memory: only the 2 (or 3) cached VectorField3D timesteps
```

**Approach 2: Blend-then-sample**. Pre-compute a blended field for the current time, then sample it repeatedly. This is what `TemporalInterpolator<VectorField3D>::blendLinear()` does:
```
Cost upfront: O(N) where N = grid_size (~25M voxels for full-res Isabel)
Cost per query: 1 trilinear lookup
Memory: 2 cached fields + 1 blended field = 3x
```

Approach 2 is only worthwhile if many queries are made at the *same time* -- which is true for streamlines (all queries at fixed `t*`) but not for pathlines (each query is at a different `t`). For pathlines, Approach 1 is always better.

### 6.4 Parallelization on CPU

Pathlines are embarrassingly parallel -- each seed is independent. The existing codebase does not use explicit parallelism in the tracer, but pathlines are a strong candidate:

```cpp
// Parallel pathline tracing with std::execution
#include <execution>
#include <numeric>

LineSet3D traceParallel(const CachedTimeVaryingField3D& field,
                         const PathlineSeedSet3D& seeds,
                         const PathlineTrace3DParams& params)
{
    std::vector<size_t> indices(seeds.size());
    std::iota(indices.begin(), indices.end(), 0);

    std::vector<Polyline3D> lines(seeds.size());
    PathlineTracer3D tracer;

    std::for_each(std::execution::par_unseq,
                  indices.begin(), indices.end(),
                  [&](size_t i) {
        auto sampler = [&field](const Vec3f& pos, float t) -> Vec3f {
            return field.sample(pos, t);
        };
        const auto& seed = seeds.seeds[i];
        lines[i] = tracer.trace(sampler, field.domain,
                                 seed.position, seed.releaseTime,
                                 params, i);
    });

    LineSet3D result;
    for (auto& line : lines) {
        if (line.vertices.size() >= params.minPoints) {
            result.add(std::move(line));
        }
    }
    return result;
}
```

**Caveat**: `TimestepCache::getTimestep()` uses `std::shared_mutex` and is safe for concurrent reads. However, `requestTimestep()` takes exclusive locks for the load queue. With many threads calling prefetch simultaneously, there may be contention. A better approach for parallel tracing is to pre-load all needed timesteps before starting the parallel phase.

---

## 7. VTK, ParaView, and VisIt Implementations

### 7.1 VTK's Particle Tracing Architecture

VTK implements pathline computation through a class hierarchy rooted at `vtkParticleTracerBase`. [CONFIRMED from VTK documentation and source code]

**Class hierarchy**:
```
vtkParticleTracerBase (base: temporal advection engine)
  ├── vtkParticleTracer        (current particle positions only)
  ├── vtkParticlePathFilter    (full trajectory output as polylines)
  └── vtkStreaklineFilter      (streakline construction)
```

**Key design decisions in VTK**:

1. **Temporal interpolation is delegated to `vtkTemporalInterpolatedVelocityField`**: This class maintains *two* copies of `vtkCompositeInterpolatedVelocityField` at times T0 and T1. It evaluates velocity at both timesteps and blends based on a weight parameter. When the geometry is static (mesh does not change between timesteps), it caches cell IDs and interpolation weights from the spatial lookup, reusing them for the second timestep. This is a significant optimization for structured grids. [CONFIRMED from VTK API documentation]

2. **Mesh variance modes**: VTK supports four mesh-over-time configurations: `DIFFERENT` (mesh changes completely), `STATIC` (unchanging), `LINEAR_TRANSFORMATION` (affine transform), `SAME_TOPOLOGY` (connectivity preserved, geometry changes). This is more general than our case (static structured grid). [CONFIRMED]

3. **Integration methods**: `vtkParticleTracerBase` supports `vtkRungeKutta2`, `vtkRungeKutta4`, and `vtkRungeKutta45` (adaptive Runge-Kutta-Fehlberg). The default is RK4(5) adaptive. Custom integrators can be provided via `SetIntegrator()`. [CONFIRMED]

4. **Seed injection**: VTK supports periodic re-injection via `ForceReinjectionEveryNSteps`, enabling continuous seeding for streakline-like visualization. Seeds can come from multiple source connections. [CONFIRMED]

5. **Termination conditions**: Particles are removed when speed falls below `TerminalSpeed`, they leave the computational domain, or max steps are exceeded. [CONFIRMED]

6. **Thread safety**: `vtkTemporalInterpolatedVelocityField` is explicitly documented as NOT thread-safe -- each thread must create its own instance. This is consistent with our approach of having each pathline trace own its sampler state. [CONFIRMED]

7. **VTK-m variant**: VTK-m provides `vtkm::filter::Pathline` for GPU-accelerated pathline computation. It operates on VTK-m's data-parallel execution framework and can target CUDA, TBB, or OpenMP backends. [CONFIRMED from VTK-m documentation]

### 7.2 ParaView's Approach

ParaView exposes VTK's particle tracing through the `ParticleTracer` filter (wraps `vtkParticleTracer`), `ParticlePath` filter (wraps `vtkParticlePathFilter`), and `TemporalInterpolator` filter for pre-blending timesteps. ParaView's animation framework drives the temporal pipeline, calling the filter at each timestep and letting it request the adjacent timestep data from the source.

**Key observation**: ParaView's temporal pipeline is *demand-driven*. The pathline filter requests timestep data from upstream filters, which in turn request from the file reader. This is conceptually similar to our `TimestepCache` but operates at the pipeline level rather than the data level.

### 7.3 VisIt's Approach

VisIt implements particle advection through its `avtStreamlineFilter` and `avtPICSFilter` (Parallel Integral Curve System). Key characteristics [CONFIRMED from VisIt documentation and Pugmire et al. 2009]:

1. **Block-based data management**: The flow field is partitioned into spatial blocks. Each MPI rank owns a subset of blocks. When a particle leaves a block, it is communicated to the rank owning the destination block.

2. **Predictive prefetching**: Childs et al. (2011) showed that for large-scale unsteady flow, I/O dominates computation. VisIt's implementation predicts which data blocks a particle will need next based on its current velocity direction and prefetches them. This is conceptually analogous to our `TimestepCache::updatePrefetch()`.

3. **Out-of-core temporal management**: Yuan et al. (2015) described an "advection-based sparse data management" scheme that partitions the 4D (space + time) field into blocklets and fetches them on demand using a parallel key-value store. High-order access dependencies (which blocklets are likely to be needed next) are pre-computed and stored with each blocklet. [CONFIRMED from IEEE TVCG paper]

### 7.4 Lessons for VisuTwin Canvas Implementation

| VTK/ParaView/VisIt Pattern | VisuTwin Canvas Equivalent |
|---|---|
| `vtkTemporalInterpolatedVelocityField` (dual-field temporal interpolation) | `CachedTimeVaryingField3D::sample()` (dual VectorField3D trilinear + lerp) |
| `vtkRungeKutta45` (adaptive DOPRI) | `advectDormandPrince()` function (Section 2.2) |
| `vtkParticlePathFilter` (outputs polylines) | `PathlineTracer3D::trace()` -> `Polyline3D` -> `LineSet3D` |
| VTK's cell-ID caching across timesteps | Not needed (structured grid with identical layout at every timestep) |
| VTK's mesh variance modes | Not needed (always STATIC for Isabel-like datasets) |
| VisIt's block-based prefetching | `TimestepCache::updatePrefetch()` with direction-aware lookahead |
| VTK-m GPU pathlines | Metal compute shader pathline kernel (Section 8) |

---

## 8. GPU Acceleration

### 8.1 CPU vs. GPU Pathline Tracing: Trade-offs

| Aspect | CPU | GPU (Compute Shader) |
|--------|-----|---------------------|
| Parallelism | Per-seed (std::async, OpenMP) | Massive: thousands of seeds simultaneously |
| Memory access | Random (cache-unfriendly for large grids) | 3D texture hardware interpolation |
| Adaptive stepping | Easy (per-particle branching) | Difficult (warp divergence) |
| Temporal data swaps | Easy (load into RAM) | Requires texture updates or double-buffering |
| Implementation complexity | Low (extend existing tracer) | High (compute pipeline, buffer management) |
| Best for | Moderate seed counts (<10K), complex logic | Massive seed counts (>100K), fixed-step |

### 8.2 Metal Compute Shader Architecture

The key insight for GPU pathline tracing: store each timestep as a **3D texture** (MTLTexture with type `MTLTextureType3D`) and use the hardware texture sampling unit for trilinear interpolation -- this is essentially free.

**Data layout**: Each timestep's vector field becomes a 3D RGBA float16 or float32 texture:
- R = u component (east-west wind)
- G = v component (north-south wind)
- B = w component (vertical wind)
- A = unused (or magnitude for quick lookups)

**Memory**: A 500x500x100 RGBA16F texture = 500 * 500 * 100 * 8 bytes = ~191 MB per timestep. Two timesteps (for linear temporal interp) = ~382 MB of VRAM. RGBA32F doubles this to ~382 MB per timestep (~764 MB for two).

**Proposed Metal compute kernel**:

```metal
#include <metal_stdlib>
using namespace metal;

struct PathlineParams {
    float stepSize;
    float timeA;            // physical time of texture A
    float timeB;            // physical time of texture B
    float currentTime;      // integration time for this dispatch
    float3 domainMin;
    float3 domainMax;
    float3 domainInvExtent; // 1.0 / (domainMax - domainMin)
    float minVelocity;
    uint  maxSteps;
};

// Convert world position to normalized texture coordinates [0, 1]^3
float3 worldToUVW(float3 pos, float3 domainMin, float3 domainInvExtent) {
    return (pos - domainMin) * domainInvExtent;
}

// Sample velocity with spatiotemporal interpolation
float3 sampleVelocity(
    float3 pos, float t,
    texture3d<float, access::sample> fieldA,
    texture3d<float, access::sample> fieldB,
    constant PathlineParams& params,
    sampler trilinearSampler)
{
    float3 uvw = worldToUVW(pos, params.domainMin, params.domainInvExtent);

    // Spatial trilinear interpolation via hardware sampler
    float3 vA = fieldA.sample(trilinearSampler, uvw).rgb;
    float3 vB = fieldB.sample(trilinearSampler, uvw).rgb;

    // Linear temporal interpolation
    float alpha = saturate((t - params.timeA) / (params.timeB - params.timeA));
    return mix(vA, vB, alpha);
}

// RK4 step for pathline (time-coupled)
float3 rk4Step(
    float3 pos, float t, float h,
    texture3d<float, access::sample> fieldA,
    texture3d<float, access::sample> fieldB,
    constant PathlineParams& params,
    sampler s)
{
    float3 k1 = sampleVelocity(pos,              t,       fieldA, fieldB, params, s);
    float3 k2 = sampleVelocity(pos + 0.5*h*k1,   t + 0.5*h, fieldA, fieldB, params, s);
    float3 k3 = sampleVelocity(pos + 0.5*h*k2,   t + 0.5*h, fieldA, fieldB, params, s);
    float3 k4 = sampleVelocity(pos + h*k3,        t + h,     fieldA, fieldB, params, s);

    return pos + (h / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4);
}

kernel void tracePathlines(
    device float4*          particles      [[buffer(0)]],   // xyz = position, w = time
    device float4*          outputPoints   [[buffer(1)]],   // output positions per step
    device uint*            outputCounts   [[buffer(2)]],   // steps taken per particle
    texture3d<float, access::sample> fieldA [[texture(0)]],
    texture3d<float, access::sample> fieldB [[texture(1)]],
    constant PathlineParams& params        [[buffer(3)]],
    sampler trilinearSampler               [[sampler(0)]],
    uint tid [[thread_position_in_grid]])
{
    float3 pos = particles[tid].xyz;
    float  t   = particles[tid].w;
    float  h   = params.stepSize;
    uint   outputBase = tid * params.maxSteps;
    uint   count = 0;

    for (uint step = 0; step < params.maxSteps; ++step) {
        // Bounds check
        float3 uvw = worldToUVW(pos, params.domainMin, params.domainInvExtent);
        if (any(uvw < 0.0) || any(uvw > 1.0))
            break;

        // Store current position
        outputPoints[outputBase + count] = float4(pos, t);
        count++;

        // RK4 advance
        float3 newPos = rk4Step(pos, t, h, fieldA, fieldB, params, trilinearSampler);
        float  newT   = t + h;

        // Velocity check
        float3 vel = sampleVelocity(newPos, newT, fieldA, fieldB, params, trilinearSampler);
        if (length(vel) < params.minVelocity)
            break;

        pos = newPos;
        t   = newT;
    }

    outputCounts[tid] = count;
}
```

### 8.3 GPU Temporal Data Management

The main challenge is that the GPU must have both bracketing timesteps resident in VRAM simultaneously, and when the integration crosses a timestep boundary, the textures must be swapped.

**Double-buffering strategy**:

```
Integration time range: [t_n, t_{n+1}]
  GPU has: fieldA = V_n (texture 0), fieldB = V_{n+1} (texture 1)

When integration advances to [t_{n+1}, t_{n+2}]:
  1. Dispatch current batch (compute all particles that are still in [t_n, t_{n+1}])
  2. Upload V_{n+2} into the texture slot that held V_n (ping-pong)
  3. Swap the roles: fieldA = V_{n+1} (was texture 1), fieldB = V_{n+2} (now texture 0)
  4. Continue integration
```

This requires only 2 GPU textures at any time. The upload of a new timestep can overlap with compute via separate command queues (if the Metal device supports concurrent dispatch). On Apple Silicon with unified memory, the "upload" is essentially a pointer swap -- the data is already accessible to the GPU.

### 8.4 Practical GPU Considerations for Metal

1. **Thread group size**: 256 threads per group is typical for compute on Apple Silicon. Each thread traces one pathline independently.

2. **Memory**: Apple M1 Pro has ~16 GB unified memory (shared CPU/GPU). Two full-resolution Isabel 3D textures in RGBA32F = ~764 MB. RGBA16F halves this to ~382 MB with acceptable precision loss for visualization.

3. **Output buffer sizing**: If each particle traces up to `maxSteps` positions, the output buffer must be `numParticles * maxSteps * sizeof(float4)`. For 10K particles x 1000 steps = 40 MB.

4. **Warp divergence**: All particles in a SIMD group (32 threads on Apple GPU) should ideally run for similar step counts. Particles that exit early waste lanes. Sorting seeds by expected trace length can mitigate this.

5. **Adaptive stepping on GPU**: Difficult due to divergent control flow. The common approach is to use fixed-step RK4 on GPU for the bulk computation, then optionally refine with adaptive CPU tracing for a smaller set of "interesting" pathlines. Alternatively, use a fixed small step everywhere (the "conservative fixed step" approach).

6. **Metal 3D texture limits**: Maximum dimensions are 2048x2048x2048. Isabel at 500x500x100 fits easily. Format `r32Float` works for per-channel storage; `rgba32Float` packs all 3 components (+ magnitude) into one texture.

---

## 9. Edge Cases and Robustness

### 9.1 Particles Leaving the Spatial Domain

The existing tracer already handles this via `domain.contains(next)`. For pathlines, the same check applies at each RK4 sub-step position. An enhancement: rather than terminating immediately, interpolate to find the exact exit point:

```cpp
// Binary search for domain exit point
Vec3f exitPos = pos;
float exitT = t;
float lo = 0.0f, hi = h;
for (int i = 0; i < 10; ++i) {  // 10 bisection steps
    float mid = (lo + hi) * 0.5f;
    Vec3f midPos = advectRk4Temporal(sampler, pos, t, mid);
    if (domain.contains(midPos)) {
        exitPos = midPos;
        exitT = t + mid;
        lo = mid;
    } else {
        hi = mid;
    }
}
```

### 9.2 Particles Leaving the Temporal Domain

When `t >= timeMax` (e.g., `t > 47` timestep units for Isabel), the particle has reached the end of the available data. Options:
1. **Terminate**: Stop the pathline (simplest, most honest).
2. **Freeze**: Continue tracing using the last available timestep as if it were steady flow. This produces a hybrid pathline-streamline.
3. **Extrapolate**: Linearly extrapolate the temporal trend. Dangerous -- quickly diverges from reality.

**Recommendation**: Option 1 (terminate) for scientific visualization. Option 2 only if explicitly requested for exploratory purposes.

### 9.3 Stagnation Points

When `|v(x, t)| < minVelocity`, the particle is at or near a stagnation point. The existing `minVelocity` threshold handles this. For time-varying fields, a particle may temporarily stagnate and then resume (unlike steady-state stagnation points which are permanent). Options:
1. **Terminate**: Current behavior. Misses particles that pass through transient stagnation.
2. **Continue with time advancement**: Skip the spatial update but still advance time. If the velocity exceeds the threshold at a later time, resume tracing.

**Recommendation**: Option 2 for pathlines, with a secondary limit on the number of consecutive stagnation steps before terminating:

```cpp
int consecutiveStagnation = 0;
constexpr int maxConsecutiveStagnation = 50;

for (int i = 0; i < params.maxSteps && t < tMax; ++i) {
    Vec3f next = advectRk4Temporal(sampler, pos, t, h);
    float tNext = t + h;

    Vec3f vNext = sampler(next, tNext);
    float sNext = length(vNext);

    if (sNext < params.minVelocity) {
        // Transient stagnation: advance time only
        t = tNext;
        consecutiveStagnation++;
        if (consecutiveStagnation > maxConsecutiveStagnation) break;
        continue;
    }

    consecutiveStagnation = 0;
    pos = next;
    t = tNext;
    line.vertices.push_back({pos, vNext, sNext, t});
}
```

### 9.4 Numerical Precision Near Timestep Boundaries

When `t` is very close to a timestep boundary (e.g., `alpha` in temporal interpolation is < 1e-6 or > 1-1e-6), floating-point precision can cause issues:
- Unnecessary timestep loads (the window thinks it needs the next step)
- Interpolation alpha clamping artifacts

**Mitigation**: Use a small epsilon for timestep boundary detection:

```cpp
constexpr float TEMPORAL_EPS = 1e-6f;
if (t >= timeB - TEMPORAL_EPS) {
    // Treat as being at timeB; trigger window advance
}
```

### 9.5 Missing Data Sentinel Values

The Isabel dataset uses `1.0e35f` as a missing-data sentinel. The existing `loadIsabelWind()` replaces these with `0.0f` during load. However, if missing-data regions evolve over time, a particle may encounter valid data at one timestep and missing data at the next. Temporal interpolation between valid and zero-replaced values produces artificially damped velocities near data boundaries.

**Mitigation**: Track missing-data masks per timestep. If either bracketing field has missing data at the query location, terminate the pathline (or flag the vertex as uncertain).

---

## 10. Key References

### 10.1 Foundational Works

1. **Hultquist, J.P.M. (1992)**. "Constructing stream surfaces in steady 3D vector fields." *Proc. IEEE Visualization*. -- Early work on integration-based flow visualization that established RK4 as the standard integrator.

2. **Darmofal, D.L. and Haimes, R. (1996)**. "An analysis of 3D particle path integration algorithms." *Journal of Computational Physics*, 123(1):182-195. -- Rigorous comparison of Euler, RK2, RK4, and adaptive methods for particle tracing in CFD fields. Showed RK4 provides best accuracy-cost trade-off for smooth fields.

3. **Dormand, J.R. and Prince, P.J. (1980)**. "A family of embedded Runge-Kutta formulae." *Journal of Computational and Applied Mathematics*, 6(1):19-26. -- The original paper defining the DOPRI5 coefficients. Standard reference for the adaptive method.

4. **Hairer, E. and Wanner, G. (1993)**. *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*. Springer. -- The standard reference for adaptive ODE solvers, including initial step size estimation heuristics used in Section 2.5.

5. **McLoughlin, T., Laramee, R.S., Peikert, R., Post, F.H., and Chen, M. (2010)**. "Over Two Decades of Integration-Based, Geometric Flow Visualization." *Computer Graphics Forum*, 29(6):1807-1829. -- The definitive survey of integration-based flow visualization. Covers streamlines, pathlines, streaklines, timelines, surfaces, and seeding strategies. [CONFIRMED: Eurographics State of the Art Report]

6. **Post, F.H., Vrolijk, B., Hauser, H., Laramee, R.S., and Doleisch, H. (2003)**. "The state of the art in flow visualization: Dense and texture-based techniques." *Computer Graphics Forum*, 22(2):203-221. -- Comprehensive survey including LIC, texture advection, and dense flow visualization methods.

### 10.2 Time-Varying Flow Visualization

7. **Bauer, D., Peikert, R., Sato, M., and Sick, M. (2002)**. "A case study in selective visualization of unsteady 3D flow." *Proc. IEEE Visualization*. -- Demonstrated practical pathline computation in industrial CFD datasets with emphasis on feature-guided seeding.

8. **Garth, C., Gerhardt, F., Tricoche, X., and Hagen, H. (2007)**. "Efficient Computation and Visualization of Coherent Structures in Fluid Flow Applications." *IEEE TVCG*, 13(6):1464-1471. -- FTLE computation from dense pathline fields; requires massive pathline computation.

9. **Pugmire, D., et al. (2009)**. "On the Scalability of Parallel Particle Advection." *Proc. Eurographics Symp. Parallel Graphics and Visualization*. -- Scalability analysis of distributed pathline computation. Established that I/O is the bottleneck, not computation.

10. **Camp, D., Garth, C., Childs, H., Pugmire, D., and Joy, K.I. (2011)**. "Streamline Integration Using MPI-Hybrid Parallelism on a Large Multicore Architecture." *IEEE TVCG*, 17(11):1702-1713. -- MPI+threads parallelization of pathline tracing in large datasets.

11. **Hlawatsch, M., Leube, P., Nowak, W., and Weiskopf, D. (2014)**. "Pathline Glyphs." *Computer Graphics Forum*, 33(2):21-30. -- Visualization of pathline dynamics with glyph-based encoding; addresses visual clutter from intersecting pathlines in unsteady flow.

### 10.3 Seeding and Feature Tracking

12. **McLoughlin, T., Edmunds, M., Laramee, R.S., Chen, M., and Zhang, Y. (2015)**. "Visualization of Input Parameters for Stream and Pathline Seeding." *Proc. Computer Graphics International*. -- Methods to visualize seeding sensitivity, quantifying similarity between pathlines for informed seed placement in unsteady flow.

13. **Nouanesengsy, B., Lee, T.Y., and Lu, K. (2011)**. "Load-Balanced Parallel Streamline Generation on Large-Scale Vector Fields." *IEEE TVCG*, 17(12):1785-1794. -- Load balancing for parallel particle tracing with out-of-core data.

14. **Chandler, J., Obermaier, H., and Joy, K.I. (2015)**. "Interpolation-Based Pathline Tracing in Particle-Based Flow Visualization." *IEEE TVCG*, 21(1):68-80. -- Pathline tracing in Lagrangian datasets where flow is stored as discrete particle positions rather than Eulerian grids.

### 10.4 Data Management and Out-of-Core

15. **Yuan, X., et al. (2015)**. "Advection-Based Sparse Data Management for Visualizing Unsteady Flow." *IEEE TVCG*, 22(6). -- Partitions 4D flow field into blocklets, fetches on demand via key-value store. Pre-computes high-order access dependencies for predictive prefetching.

16. **Biddiscombe, J., et al. (2007)**. "Time Dependent Processing in a Parallel Pipeline Architecture." *Proc. IEEE Visualization*. -- VTK's `vtkTemporalDataSetCache` design: reactive caching of pipeline output at each timestep.

### 10.5 GPU-Accelerated Flow Visualization

17. **Kruger, J., Kipfer, P., Kondratieva, P., and Westermann, R. (2005)**. "A Particle System for Interactive Visualization of 3D Flows." *IEEE TVCG*, 11(6):744-756. -- Seminal work on GPU particle advection using 3D textures for velocity storage.

18. **Bussler, M., Sadlo, F., and Ertl, T. (2011)**. "GPU-Based 3D Texture Advection for the Visualization of Unsteady Flow Fields." *Proc. Pacific Visualization*. -- Extended GPU advection to 3D with temporal interpolation between timestep textures.

19. **Conti, C., Rossinelli, D., and Koumoutsakos, P. (2012)**. "GPU and APU computations of Finite Time Lyapunov Exponents." *Proc. ACM/IEEE SC*. -- GPU-accelerated massive pathline integration for FTLE computation.

### 10.6 Recent Advances (2024-2025)

20. **Wang, Y., et al. (2025)**. "Interactive visualization of ocean unsteady flow data based on dynamic adaptive pathline." *International Journal of Digital Earth*, 18(1). -- Tessellation shaders for pathline rendering with GPU-side RK4 advection. Head particles sample the flow field, tessellation adds intermediate geometry. Achieves interactive rates for ocean current visualization.

21. **Gadirov, H., et al. (2025)**. "HyperFLINT: Hypernetwork-based Flow Estimation and Temporal Interpolation for Scientific Ensemble Visualization." *Computer Graphics Forum*, 44(1). -- Neural network for flow field estimation and temporal interpolation. Achieves 40-60% more accurate pathlines with 50% less data storage compared to linear interpolation.

22. **Han, J., et al. (2024)**. "Interactive Visualization of Time-Varying Flow Fields Using Particle Tracing Neural Networks." *IEEE TVCG*. -- Neural network replaces explicit field evaluation: given (x, t), predicts velocity directly. Can generate 1,000 pathlines with 30 flow maps in one second on CUDA hardware.

---

## 11. Implementation Plan for VisuTwin Canvas

### 11.1 Phase 1: Core Pathline Tracer (CPU, Fixed-Step RK4)

**Goal**: Minimal extension of the existing `IntegralLineTracer3D`.

**New files**:
- `viz/types/timeVaryingVectorField3d.h` -- `TimeVaryingVectorField3D` type + `CachedTimeVaryingField3D` adapter
- `viz/types/pathlineSeedSet3d.h` -- `PathlineSeedSet3D` type
- `viz/algorithms/pathlineTracer3d.h` -- `PathlineTracer3D` class
- `viz/nodes/pathLines3dNode.h` -- `PathLines3DNode` dataflow node

**Key design**: The `PathlineTracer3D` accepts a `TimeVaryingSampler3D`:

```cpp
using TimeVaryingSampler3D = std::function<Vec3f(const Vec3f& pos, float time)>;
```

This parallels `VelocitySampler3D` but with a time parameter. The existing `LineVertex3D` already has a `time` field (currently storing arc-length parameter for streamlines) which stores physical time for pathlines.

**Complete PathlineTracer3D interface**:

```cpp
enum class PathlineScheme : uint8_t {
    Euler,
    RK4,
    DormandPrince  // Phase 3
};

struct PathlineTrace3DParams {
    int maxSteps = 2000;
    float stepSize = 0.05f;           // in physical time units
    float minVelocity = 1.0e-8f;
    size_t minPoints = 2;
    PathlineScheme scheme = PathlineScheme::RK4;
    bool normalizeSamples = false;

    // Adaptive stepping (Phase 3)
    float tolerance = 1.0e-6f;
    float minStepSize = 1.0e-10f;
    float maxStepSize = 1.0f;

    // Stagnation handling
    int maxConsecutiveStagnation = 50;
};

class PathlineTracer3D {
public:
    /// Trace a single pathline from seed at releaseTime.
    [[nodiscard]] Polyline3D trace(
        const TimeVaryingSampler3D& sampler,
        const Domain3D& domain,
        const Vec3f& seed,
        float releaseTime,
        float tMax,
        const PathlineTrace3DParams& params,
        size_t seedIndex = 0) const;

    /// Trace a batch of pathlines from a seed set.
    [[nodiscard]] LineSet3D trace(
        const TimeVaryingSampler3D& sampler,
        const Domain3D& domain,
        const PathlineSeedSet3D& seeds,
        float tMax,
        const PathlineTrace3DParams& params) const;

    /// Convenience: trace on a CachedTimeVaryingField3D.
    [[nodiscard]] LineSet3D trace(
        const CachedTimeVaryingField3D& field,
        const PathlineSeedSet3D& seeds,
        const PathlineTrace3DParams& params) const;
};
```

### 11.2 Phase 2: Sliding-Window Temporal Data Management

**Goal**: Support full-resolution Isabel timestep sequences without loading all into memory.

**Implementation**:
- Implement `CachedTimeVaryingField3D` wrapping `TimestepCache<VectorField3D>`
- Wire the loader callback to `loadIsabelWind(timestep, config, subsample)`
- The field manages timestep transitions transparently -- the pathline tracer just calls `sample(pos, t)`
- Add `loadIsabelWindSequence()` to `isabelDataLoader.h` as a convenience

```cpp
/// Create a CachedTimeVaryingField3D for the Isabel wind dataset.
inline CachedTimeVaryingField3D createIsabelWindField(
    const IsabelConfig& config, int subsample = 1,
    int cacheCapacity = 12)
{
    auto loader = [config, subsample](int timestepIndex) -> std::shared_ptr<VectorField3D> {
        // Isabel uses 1-based timestep indices
        auto result = loadIsabelWind(timestepIndex + 1, config, subsample);
        return result.success ? result.field : nullptr;
    };

    TimestepCacheConfig cacheConfig;
    cacheConfig.capacity = cacheCapacity;
    cacheConfig.totalTimesteps = IsabelConfig::totalTimesteps;
    cacheConfig.prefetchAhead = 3;

    auto cache = std::make_shared<TimestepCache<VectorField3D>>(
        std::move(loader), cacheConfig);

    CachedTimeVaryingField3D field;
    field.cache = cache.get();
    field.totalTimesteps = IsabelConfig::totalTimesteps;
    field.timeStart = 0.0f;
    field.dt = 1.0f;  // 1 time unit per timestep
    // Domain will be set from the first loaded field

    return field;
}
```

### 11.3 Phase 3: Dormand-Prince Adaptive Stepping

**Goal**: Replace fixed-step RK4 with adaptive DOPRI5 for better accuracy-efficiency balance.

**Implementation**:
- Add `PathlineScheme::DormandPrince` to the enum
- Implement the 7-stage method with error estimation and step size control (Section 2.2)
- Add `tolerance`, `minStepSize`, `maxStepSize` to `PathlineTrace3DParams`
- The adaptive tracer naturally handles varying temporal resolution across the domain

### 11.4 Phase 4: GPU Compute Pathlines (Metal)

**Goal**: Massive parallelism for >10K pathlines.

**Implementation**:
- Upload timestep data as `MTLTexture` (3D, RGBA32F or RGBA16F)
- Write Metal compute kernel (`pathlineTrace.metal`) with fixed-step RK4
- Double-buffer textures for temporal transitions
- Read back results into `LineSet3D` for tube mesh generation

### 11.5 Phase 5: Streaklines and Timelines

**Goal**: Complete the family of time-dependent integral curves.

**Implementation**: Both reduce to batches of pathlines with different (seed, release_time) pairs. The `PathlineSeedSet3D` with `continuousRelease()` factory handles streakline seeding. Timeline seeding uses `fromCurve()` with a shared `t0`.

---

## 12. Integration with Existing Architecture

### 12.1 Compatibility with Existing Types

| Existing Type | Pathline Reuse | Notes |
|--------------|----------------|-------|
| `VelocitySampler3D` (`Vec3f(const Vec3f&)`) | Extended to `TimeVaryingSampler3D` (`Vec3f(const Vec3f&, float)`) | Both coexist; steady sampler is a special case |
| `VectorField3D` | Wrapped by `TimeVaryingVectorField3D` / `CachedTimeVaryingField3D` | Each timestep is a `VectorField3D` |
| `LineVertex3D` | Reused directly | `.time` field stores physical time (was arc-length) |
| `Polyline3D` / `LineSet3D` | Reused directly | Output of pathline tracer |
| `SeedSet3D` | Extended to `PathlineSeedSet3D` | Adds release time per seed |
| `Domain3D` | Reused directly | Spatial domain (shared across timesteps) |
| `IntegralLineTracer3D` | Parallel class `PathlineTracer3D` | Similar API, time-coupled integration |
| `StreamLines3DNode` | Parallel node `PathLines3DNode` | Same pattern, different input type |
| `EvalContext` | `.timestep` / `.timestepFraction` / `.playbackDirection` | Drive animation of pathline release time |
| `TimestepCache<VectorField3D>` | Directly reused | Provides sliding-window temporal data management |
| `TemporalInterpolator<VectorField3D>` | Not directly used (see 3.3 note) | Per-voxel blend is less efficient than sample-then-blend |
| `tubeMeshBridge` | Reused directly | Pathline geometry -> tube mesh for rendering |
| `AnalyticVectorField3D` | Already has `.time` field and `SampleFn(pos, time, userData)` signature | **Already supports time-varying analytic fields** |

### 12.2 Key Observation: AnalyticVectorField3D Already Supports Time

The existing `AnalyticVectorField3D` (in `vectorField3d.h`, line 251) already has:

```cpp
using SampleFn = Vec3f(*)(const Vec3f& pos, float time, const void* userData);
float time = 0.0f;
```

However, the current `IntegralLineTracer3D` wraps this in a `VelocitySampler3D` that captures the field's *fixed* time:

```cpp
auto sampler = [&field, normalize](const Vec3f& pos) -> Vec3f {
    Vec3f v = field.sample(pos);   // uses field.time, which is constant during trace
    ...
};
```

The pathline tracer would instead pass time dynamically:

```cpp
auto sampler = [&field](const Vec3f& pos, float t) -> Vec3f {
    return field.sampleFn(pos, t, field.userData);
};
```

This means **analytic pathlines can be implemented without any new data structures** -- only the tracer needs the time-coupled RK4. The `TimeVaryingVectorField3D` is needed only for *discrete* time-varying data (like Isabel).

### 12.3 DataflowNode Integration

```cpp
/// PathLines3DNode: produces LineSet3D from a time-varying vector field and pathline seeds.
class PathLines3DNode final : public DataflowNode {
public:
    PathLines3DNode(
        std::shared_ptr<DataflowNode> fieldInput = nullptr,
        std::shared_ptr<DataflowNode> seedInput = nullptr)
        : fieldInput_(std::move(fieldInput))
        , seedInput_(std::move(seedInput)) {}

    void setFieldInput(std::shared_ptr<DataflowNode> input) { fieldInput_ = std::move(input); }
    void setSeedInput(std::shared_ptr<DataflowNode> input) { seedInput_ = std::move(input); }
    void setTraceParams(const PathlineTrace3DParams& params) { params_ = params; }
    void setTimeMax(float tMax) { tMax_ = tMax; }

    std::span<const PortDesc> inputPorts() const override { return {in_, 2}; }
    std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

    AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override {
        if (outIdx != 0 || !fieldInput_ || !seedInput_) return {};

        const AnyData fieldAny = fieldInput_->evaluate(0, ctx);
        const AnyData seedAny = seedInput_->evaluate(0, ctx);

        // Support PathlineSeedSet3D or SeedSet3D (converted with t0=0)
        PathlineSeedSet3D seeds;
        if (seedAny.is<PathlineSeedSet3D>()) {
            seeds = *seedAny.get<PathlineSeedSet3D>();
        } else if (seedAny.is<SeedSet3D>()) {
            seeds = PathlineSeedSet3D::fromSeedSet(*seedAny.get<SeedSet3D>(), 0.0f);
        } else {
            return {};
        }

        // Support TimeVaryingVectorField3D or AnalyticVectorField3D
        if (fieldAny.is<TimeVaryingVectorField3D>()) {
            auto field = fieldAny.get<TimeVaryingVectorField3D>();
            auto result = std::make_shared<LineSet3D>(
                tracer_.trace(*field, seeds, params_));
            return AnyData::make(result);
        }

        if (fieldAny.is<AnalyticVectorField3D>()) {
            auto field = fieldAny.get<AnalyticVectorField3D>();
            auto sampler = [&field](const Vec3f& pos, float t) -> Vec3f {
                return field->sampleFn(pos, t, field->userData);
            };
            auto result = std::make_shared<LineSet3D>(
                tracer_.trace(sampler, field->domain, seeds, tMax_, params_));
            return AnyData::make(result);
        }

        return {};
    }

private:
    std::shared_ptr<DataflowNode> fieldInput_{};
    std::shared_ptr<DataflowNode> seedInput_{};
    PathlineTrace3DParams params_{};
    PathlineTracer3D tracer_{};
    float tMax_ = 47.0f;  // default: full Isabel duration

    PortDesc in_[2]{{"timeVaryingField", type_id<TimeVaryingVectorField3D>()},
                    {"seedSet", type_id<PathlineSeedSet3D>()}};
    PortDesc out_[1]{{"pathLines", type_id<LineSet3D>()}};
};
```

---

## Summary of Recommendations

| Decision Point | Recommendation | Rationale |
|----------------|---------------|-----------|
| Integration scheme | Dormand-Prince RK4(5) adaptive | Best accuracy/cost; handles variable temporal resolution |
| First implementation | Fixed-step RK4 | Simpler; prove correctness before adding adaptivity |
| Temporal interpolation | Linear (2+1 timesteps for RK4 boundary safety) | Sufficient for Isabel's hourly resolution |
| Memory architecture | `TimestepCache<VectorField3D>` with 12 slots | Leverages existing infrastructure; handles prefetch and LRU |
| Seed strategy | Simultaneous release first | Direct extension of existing streamline seeds |
| GPU acceleration | Phase 4 (after CPU is proven) | Metal compute with 3D textures |
| Output format | Existing `LineSet3D` + `Polyline3D` | Full reuse of tube mesh bridge |
| Stagnation handling | Continue with time advance (max 50 consecutive) | Captures transient stagnation recovery |
| Parallel CPU tracing | `std::execution::par_unseq` over seeds | Embarrassingly parallel; pre-load timesteps first |
| Field evaluation | Sample-then-blend (not blend-then-sample) | More efficient for pathlines where each query has different t |

---

## Sources

- [Over Two Decades of Integration-Based, Geometric Flow Visualization (McLoughlin et al. 2010)](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1467-8659.2010.01650.x)
- [VTK vtkParticleTracerBase API Documentation](https://vtk.org/doc/nightly/html/classvtkParticleTracerBase.html)
- [VTK vtkParticlePathFilter Header (GitHub)](https://github.com/Kitware/VTK/blob/master/Filters/FlowPaths/vtkParticlePathFilter.h)
- [VTK vtkTemporalInterpolatedVelocityField API](https://vtk.org/doc/nightly/html/classvtkTemporalInterpolatedVelocityField.html)
- [VTK and ParaView Add Highly Configurable Particle Tracker](https://www.kitware.com/vtk-and-paraview-add-highly-configurable-particle-tracker/)
- [VTK-m Pathline Filter](http://m.vtk.org/documentation/classvtkm_1_1filter_1_1Pathline.html)
- [Interactive Visualization of Time-Varying Flow Fields Using Particle Tracing Neural Networks](https://arxiv.org/html/2312.14973v1)
- [Interactive visualization of ocean unsteady flow data based on dynamic adaptive pathline](https://www.tandfonline.com/doi/full/10.1080/17538947.2024.2440445)
- [HyperFLINT: Hypernetwork-based Flow Estimation and Temporal Interpolation](https://onlinelibrary.wiley.com/doi/10.1111/cgf.70134?af=R)
- [Interpolation-Based Pathline Tracing in Particle-Based Flow Visualization](https://www.researchgate.net/publication/275385327_Interpolation-Based_Pathline_Tracing_in_Particle-Based_Flow_Visualization)
- [GPU-Based 3D Texture Advection for Unsteady Flow Fields](https://www.researchgate.net/publication/221546362_GPU-Based_3D_Texture_Advection_for_the_Visualization_of_Unsteady_Flow_Fields)
- [A Particle System for Interactive Visualization of 3D Flows](https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2005/A_Particle_System/tvcg05.pdf)
- [Dormand-Prince Method (Grokipedia)](https://grokipedia.com/page/Dormand%E2%80%93Prince_method)
- [Dormand-Prince: A better adaptive Runge-Kutta method](https://www.johndcook.com/blog/2020/02/19/dormand-prince/)
- [Adaptive Runge-Kutta (Fundamentals of Numerical Computation)](https://fncbook.github.io/v1.0/ivp/adaptive.html)
- [Advection-Based Sparse Data Management for Visualizing Unsteady Flow](https://www.researchgate.net/profile/Xiaoru-Yuan/publication/273396378_Advection-Based_Sparse_Data_Management_for_Visualizing_Unsteady_Flow/links/55902b6f08ae47a3490ec395/Advection-Based-Sparse-Data-Management-for-Visualizing-Unsteady-Flow.pdf)
- [Efficient Unsteady Flow Visualization with High-Order Access Dependencies](https://www.osti.gov/servlets/purl/1366300)
- [Visualization of Input Parameters for Stream and Pathline Seeding (McLoughlin et al. 2015)](https://www2.cs.uh.edu/~chengu/Publications/3DFlowVis/mcloughlin15visualization.pdf)
- [Pathline Glyphs (Hlawatsch et al. 2014)](https://onlinelibrary.wiley.com/doi/abs/10.1111/cgf.12335)
- [Streamlines, Streaklines, and Pathlines (Wikipedia)](https://en.wikipedia.org/wiki/Streamlines,_streaklines,_and_pathlines)
- [ParaView Temporal Interpolator](https://www.paraview.org/paraview-docs/latest/python/paraview.simple.TemporalInterpolator.html)
- [GPU-FlowField: 3D Compute shader-based particle flowfield](https://github.com/Kodrin/GPU-FlowField)
