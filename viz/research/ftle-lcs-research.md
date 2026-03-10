# FTLE and Lagrangian Coherent Structure Detection: Research Synthesis

**Date**: 2026-02-21 (updated from 2026-02-20)
**Author**: Research synthesis for VisuTwin Canvas viz subproject
**Context**: C++ scientific visualization engine with existing RK4 particle tracing, marching cubes, Metal GPU backend, and dataflow node-graph architecture.
**Update**: Added Section 6.6 (time-varying FTLE with temporal interpolation), Section 5.4 (Stelter 2025 particle-based ridge extraction), refined flow map composition details (Section 4.4), expanded eigenvalue robustness (Section 2.3), added Shadden lab practical guidelines (Section 6), added integration with temporal navigation infrastructure (Section 9.6).

---

## 1. Mathematical Foundation

### 1.1 The Flow Map

Given a time-dependent velocity field **v**(**x**, t), the flow map phi_{t0}^{t0+T} maps the initial position **x**_0 at time t_0 to the position **x**(t_0 + T) obtained by integrating:

```
d**x**/dt = **v**(**x**, t),   **x**(t_0) = **x**_0
```

so that phi_{t0}^{t0+T}(**x**_0) = **x**(t_0 + T; **x**_0, t_0).

Two initially nearby particles separated by delta_x0 will, after time T, be separated by approximately:

```
delta_x(t0 + T) ~ grad(phi) * delta_x0
```

where grad(phi) = d(phi)/d(x0) is the deformation gradient tensor (d x d matrix, d = 2 or 3).

### 1.2 The Cauchy-Green Deformation Tensor

The right Cauchy-Green deformation tensor:

```
C = (grad phi)^T * (grad phi)
```

C is symmetric positive-definite. Its eigenvalues lambda_1 <= lambda_2 (2D) or lambda_1 <= lambda_2 <= lambda_3 (3D) measure the squared stretching ratios along orthogonal principal directions. The maximum eigenvalue lambda_max quantifies the maximum stretching experienced by a material element centered at x_0 over [t_0, t_0 + T].

**Key property**: C is frame-invariant (objective). Unlike the velocity gradient tensor, the Cauchy-Green tensor does not depend on the observer's frame of reference -- a critical requirement for physically meaningful coherent structure detection (Haller, 2001).

### 1.3 FTLE Definition

The Finite-Time Lyapunov Exponent:

```
FTLE(x0, t0, T) = (1 / |T|) * ln(sqrt(lambda_max(C)))
                 = (1 / (2*|T|)) * ln(lambda_max(C))
```

The division by |T| normalizes the stretching rate to be time-independent. The absolute value allows both forward (T > 0) and backward (T < 0) computation with non-negative FTLE values.

**Physical interpretation**: FTLE(x0) measures the maximum exponential rate of separation of nearby trajectories starting near x0. High FTLE values indicate regions where nearby particles diverge rapidly -- ridges in the FTLE field approximate Lagrangian Coherent Structures.

### 1.4 Rigorous LCS Definition

Haller and Yuan (2000) and Haller (2001, 2002) defined Lagrangian Coherent Structures as material surfaces (3D) or material curves (2D) that locally maximize finite-time stretching or compression. The precise variational definition (Haller, 2011; Farazmand & Haller, 2012) characterizes LCS as:

- **Repelling LCS** (forward-time): material surfaces across which maximum stretching is locally maximized. Approximated by ridges of forward-time FTLE.
- **Attracting LCS** (backward-time): material surfaces across which maximum compression is locally maximized. Approximated by ridges of backward-time FTLE.

**Caveat**: Not all FTLE ridges are LCS, and not all LCS produce prominent FTLE ridges. Shear-dominated flows can produce FTLE ridges not associated with transport barriers. The variational theory (Haller, 2011) provides more rigorous criteria, but FTLE remains the dominant practical method due to computational simplicity.

---

## 2. Computation Algorithm

### 2.1 Overview

The FTLE computation has four stages:

1. **Seed** a regular grid of particles covering the domain.
2. **Advect** each particle for time T using RK4.
3. **Compute the deformation gradient** grad(phi) via finite differences on the advected grid.
4. **Compute eigenvalues** of C = (grad phi)^T * (grad phi) and derive FTLE.

### 2.2 Detailed Algorithm (2D)

**Step 1: Seed particles**

```
dx = (x_max - x_min) / (Nx - 1)
dy = (y_max - y_min) / (Ny - 1)
for j in 0..Ny-1:
    for i in 0..Nx-1:
        x0[i][j] = (x_min + i*dx, y_min + j*dy)
```

**Step 2: Advect particles**

```
x_final[i][j] = RK4_integrate(x0[i][j], t0, t0+T, v)
```

**Step 3: Deformation gradient via central finite differences**

For interior points (1 <= i <= Nx-2, 1 <= j <= Ny-2):

```
dphi_x/dx0 = (x_final[i+1][j].x - x_final[i-1][j].x) / (2*dx)
dphi_x/dy0 = (x_final[i][j+1].x - x_final[i][j-1].x) / (2*dy)
dphi_y/dx0 = (x_final[i+1][j].y - x_final[i-1][j].y) / (2*dx)
dphi_y/dy0 = (x_final[i][j+1].y - x_final[i][j-1].y) / (2*dy)

grad(phi) = | dphi_x/dx0   dphi_x/dy0 |
            | dphi_y/dx0   dphi_y/dy0 |
```

For boundary points, use one-sided differences (forward at left/bottom, backward at right/top).

**Step 4: Cauchy-Green tensor and maximum eigenvalue**

```
C = grad(phi)^T * grad(phi)    (2x2 symmetric)

C = | a  b |
    | b  c |

a = (dphi_x/dx0)^2 + (dphi_y/dx0)^2
b = (dphi_x/dx0)(dphi_x/dy0) + (dphi_y/dx0)(dphi_y/dy0)
c = (dphi_x/dy0)^2 + (dphi_y/dy0)^2

# 2x2 eigenvalue closed form:
trace = a + c
det = a*c - b*b
discriminant = sqrt(max(0, trace^2 - 4*det))
lambda_max = (trace + discriminant) / 2

FTLE[i][j] = ln(max(sqrt(lambda_max), 1.0)) / |T|
```

### 2.3 Detailed Algorithm (3D)

The deformation gradient is 3x3:

```
grad(phi) = | dphi_x/dx0   dphi_x/dy0   dphi_x/dz0 |
            | dphi_y/dx0   dphi_y/dy0   dphi_y/dz0 |
            | dphi_z/dx0   dphi_z/dy0   dphi_z/dz0 |
```

Computed via central differences in all three directions (6 neighbor lookups per component, 18 total).

The Cauchy-Green tensor C = grad(phi)^T * grad(phi) is 3x3 symmetric with 6 independent components:

```
C11 = (dphi_x/dx0)^2 + (dphi_y/dx0)^2 + (dphi_z/dx0)^2
C12 = (dphi_x/dx0)(dphi_x/dy0) + (dphi_y/dx0)(dphi_y/dy0) + (dphi_z/dx0)(dphi_z/dy0)
C13 = (dphi_x/dx0)(dphi_x/dz0) + (dphi_y/dx0)(dphi_y/dz0) + (dphi_z/dx0)(dphi_z/dz0)
C22 = (dphi_x/dy0)^2 + (dphi_y/dy0)^2 + (dphi_z/dy0)^2
C23 = (dphi_x/dy0)(dphi_x/dz0) + (dphi_y/dy0)(dphi_y/dz0) + (dphi_z/dy0)(dphi_z/dz0)
C33 = (dphi_x/dz0)^2 + (dphi_y/dz0)^2 + (dphi_z/dz0)^2
```

**3x3 symmetric eigenvalue computation** uses the trigonometric method for the characteristic polynomial:

```
lambda^3 - I1*lambda^2 + I2*lambda - I3 = 0

I1 = C11 + C22 + C33           (trace)
I2 = C11*C22 + C22*C33 + C11*C33 - C12^2 - C23^2 - C13^2
I3 = C11*(C22*C33 - C23^2) - C12*(C12*C33 - C23*C13) + C13*(C12*C23 - C22*C13)  (det)

# Deviatoric invariants (better conditioned):
p = (I1^2 - 3*I2) / 9
q = (2*I1^3 - 9*I1*I2 + 27*I3) / 54

if p <= 0:
    lambda_max = I1 / 3   (isotropic)
else:
    sqrt_p = sqrt(p)
    cos_arg = clamp(q / (p * sqrt_p), -1, 1)
    theta = acos(cos_arg) / 3
    lambda_max = I1/3 + 2*sqrt_p*cos(theta)
```

**Alternative (Eberly 2023)**: The Geometric Tools library provides a robust noniterative 3x3 symmetric eigensolver using Householder reduction followed by trigonometric solution. This handles degenerate cases (repeated eigenvalues) more robustly than raw Cardano. Reference: Eberly, "A Robust Eigensolver for 3x3 Symmetric Matrices" (https://www.geometrictools.com/Documentation/RobustEigenSymmetric3x3.pdf).

**Eberly method details**: The algorithm has three phases: (1) Householder reduction to tridiagonal form using a single reflection, (2) eigenvalue computation via the trigonometric solution of the reduced cubic polynomial, (3) eigenvector recovery from eigenvalues. For the 3x3 case, the Householder step is a single 2x2 reflection that zeros one off-diagonal. The resulting tridiagonal matrix has eigenvalues solved via the same trigonometric method above (I1, I2, I3 invariants), but with improved conditioning because the reduction separates the problem. Degenerate cases (two nearly equal eigenvalues) are handled by checking |b_01| vs |b_12| and choosing the better-conditioned formulation. Reference implementation: `SymmetricEigensolver3x3.h` at geometrictools.com.

**Harari (2023) tangent-based formulation**: Harari proposes expressing the angular coordinate using atan2 instead of acos for the trigonometric eigenvalue solution. This avoids the catastrophic cancellation that occurs when two eigenvalues are nearly equal (the "pernicious case"), where cos(theta) and cos(theta + 2*pi/3) differ by less than machine epsilon but the eigenvalues are distinct. The tangent formulation maintains full precision because atan2 distributes error more uniformly. For GPU kernels, the atan2-based path adds one transcendental call but eliminates the need for epsilon-based fallback branches.

**Recommended robust eigenvalue function (updated)**:

```cpp
float maxEigenvalue3x3Sym(float C11, float C12, float C13,
                           float C22, float C23, float C33)
{
    // Invariants of the 3x3 symmetric matrix
    float I1 = C11 + C22 + C33;
    float I2 = C11*C22 + C22*C33 + C11*C33 - C12*C12 - C23*C23 - C13*C13;
    float I3 = C11*(C22*C33 - C23*C23)
             - C12*(C12*C33 - C23*C13)
             + C13*(C12*C23 - C22*C13);

    float p = (I1*I1 - 3.0f*I2) / 9.0f;

    // Isotropic case: all eigenvalues equal
    if (p <= 1e-10f) return I1 / 3.0f;

    float q = (2.0f*I1*I1*I1 - 9.0f*I1*I2 + 27.0f*I3) / 54.0f;
    float sqrtP = std::sqrt(p);

    // Harari tangent-based formulation for robustness near
    // degenerate eigenvalues. Using atan2 instead of acos:
    //   acos-based:  theta = acos(clamp(q / (p * sqrtP), -1, 1)) / 3
    //   atan2-based: theta = atan2(sqrt(max(0, p*p*p - q*q)), q) / 3
    // The atan2 form avoids catastrophic cancellation when q ~ p*sqrtP.
    float disc = std::max(0.0f, p * p * p - q * q);
    float theta = std::atan2(std::sqrt(disc), q) / 3.0f;

    // Maximum eigenvalue (cos(theta) is largest for theta in [0, pi/3])
    return I1 / 3.0f + 2.0f * sqrtP * std::cos(theta);
}
```

This formulation is numerically equivalent to the acos-based version for well-separated eigenvalues, but avoids precision loss when two eigenvalues are close. The max(0, ...) guard handles floating-point roundoff that can make the discriminant slightly negative.

### 2.4 Complete C++ Pseudocode

```cpp
struct FTLEParams {
    Vec3i resolution;           // Nx, Ny, Nz
    Domain3D domain;            // Bounding box for particle seeding
    float t0;                   // Start time
    float T;                    // Integration time (+ forward, - backward)
    float dt;                   // RK4 step size
    int maxSteps;               // Safety limit
};

// Returns a Volume3D with FTLE values
Volume3D computeFTLE3D(
    const VectorField3D& velocityField,   // or time-dependent field sampler
    const FTLEParams& params)
{
    const int Nx = params.resolution[0];
    const int Ny = params.resolution[1];
    const int Nz = params.resolution[2];
    const auto& dom = params.domain;

    const float dx = dom.extentX() / float(Nx - 1);
    const float dy = dom.extentY() / float(Ny - 1);
    const float dz = dom.extentZ() / float(Nz - 1);

    // Step 1: Allocate final position buffer
    std::vector<Vec3f> finalPos(Nx * Ny * Nz);

    // Step 2: Advect all particles (embarrassingly parallel)
    #pragma omp parallel for collapse(3)
    for (int k = 0; k < Nz; ++k) {
        for (int j = 0; j < Ny; ++j) {
            for (int i = 0; i < Nx; ++i) {
                Vec3f x0 = {dom.min[0] + i*dx,
                            dom.min[1] + j*dy,
                            dom.min[2] + k*dz};
                size_t idx = i + j*Nx + k*Nx*Ny;
                finalPos[idx] = advectRK4(x0, params, velocityField);
            }
        }
    }

    // Step 3+4: Compute FTLE at each grid point
    Volume3D ftle;
    ftle.dims = params.resolution;
    ftle.domain = params.domain;
    ftle.data.resize(Nx * Ny * Nz);

    #pragma omp parallel for collapse(3)
    for (int k = 0; k < Nz; ++k) {
        for (int j = 0; j < Ny; ++j) {
            for (int i = 0; i < Nx; ++i) {
                // Deformation gradient via central/one-sided FD
                Vec3f dPhidx = finiteDiffX(finalPos, i, j, k, Nx, Ny, Nz, dx);
                Vec3f dPhidy = finiteDiffY(finalPos, i, j, k, Nx, Ny, Nz, dy);
                Vec3f dPhidz = finiteDiffZ(finalPos, i, j, k, Nx, Ny, Nz, dz);

                // Cauchy-Green tensor
                float C11 = dot(dPhidx, dPhidx);
                float C12 = dot(dPhidx, dPhidy);
                float C13 = dot(dPhidx, dPhidz);
                float C22 = dot(dPhidy, dPhidy);
                float C23 = dot(dPhidy, dPhidz);
                float C33 = dot(dPhidz, dPhidz);

                float lambdaMax = maxEigenvalue3x3Sym(C11, C12, C13, C22, C23, C33);
                float sigma = (lambdaMax > 1.0f)
                    ? std::log(std::sqrt(lambdaMax)) / std::abs(params.T)
                    : 0.0f;

                ftle.data[i + j*Nx + k*Nx*Ny] = sigma;
            }
        }
    }

    return ftle;
}

Vec3f finiteDiffX(const std::vector<Vec3f>& pos,
                  int i, int j, int k,
                  int Nx, int Ny, int Nz, float dx)
{
    auto idx = [Nx, Ny](int x, int y, int z) -> size_t {
        return x + y*Nx + z*Nx*Ny;
    };
    if (i == 0)
        return (pos[idx(1,j,k)] - pos[idx(0,j,k)]) / dx;           // forward
    if (i == Nx-1)
        return (pos[idx(Nx-1,j,k)] - pos[idx(Nx-2,j,k)]) / dx;    // backward
    return (pos[idx(i+1,j,k)] - pos[idx(i-1,j,k)]) / (2.0f * dx); // central
}
// finiteDiffY, finiteDiffZ analogous

float maxEigenvalue3x3Sym(float C11, float C12, float C13,
                           float C22, float C23, float C33)
{
    float I1 = C11 + C22 + C33;
    float I2 = C11*C22 + C22*C33 + C11*C33 - C12*C12 - C23*C23 - C13*C13;
    float I3 = C11*(C22*C33 - C23*C23)
             - C12*(C12*C33 - C23*C13)
             + C13*(C12*C23 - C22*C13);

    float p = (I1*I1 - 3.0f*I2) / 9.0f;
    float q = (2.0f*I1*I1*I1 - 9.0f*I1*I2 + 27.0f*I3) / 54.0f;

    if (p <= 1e-10f) return I1 / 3.0f;

    float sqrtP = std::sqrt(p);
    float cosArg = std::clamp(q / (p * sqrtP), -1.0f, 1.0f);
    float theta = std::acos(cosArg) / 3.0f;
    return I1 / 3.0f + 2.0f * sqrtP * std::cos(theta);
}
```

---

## 3. Forward vs Backward FTLE

### 3.1 Forward-Time FTLE (T > 0)

Reveals **repelling LCS** (unstable manifolds). A ridge marks a curve/surface where particles on opposite sides will separate rapidly as time progresses forward. Think of the ridge as a "watershed line" for future transport.

### 3.2 Backward-Time FTLE (T < 0)

Reveals **attracting LCS** (stable manifolds). A ridge marks a curve/surface that acts as an attractor -- particles on opposite sides arrived from very different origins but were brought together by the flow.

### 3.3 Combined Visualization

Overlaying forward and backward FTLE fields provides the complete transport skeleton. Intersections of ridges mark hyperbolic stagnation points (saddle-type fixed points).

**Isabel hurricane application**:
- Forward FTLE: outflow structure (spiral arms where air is ejected)
- Backward FTLE: inflow structure (convergence zones drawing air into the vortex)
- Superposition: full transport skeleton of the hurricane circulation

### 3.4 Time-Varying FTLE

- **Fixed T, varying t0**: Animation of LCS evolution (standard for time-varying flows)
- **Fixed t0, varying T**: Shows how LCS sharpen with increasing integration time (useful for parameter selection)

---

## 4. GPU Acceleration

### 4.1 Parallelism Structure

FTLE is embarrassingly parallel at the particle level. The computation decomposes into two GPU-friendly passes:

**Pass 1 -- Advection**: Each thread advects one particle. Velocity field stored as 3D texture with hardware trilinear interpolation.

**Pass 2 -- Gradient + Eigenvalue**: Each thread reads final positions of its 6 neighbors, computes deformation gradient, Cauchy-Green tensor, maximum eigenvalue, and FTLE value. Pure stencil computation with fixed memory access pattern.

### 4.2 Metal Compute Shader Design

**Data layout**:
- Velocity field: `MTLTexture` (type3D, pixelFormat RGBA32Float, RGB = velocity)
- For time-varying: array of 3D textures or atlas
- Pass 1 output: `MTLBuffer` of `float4` (final positions)
- Pass 2 output: `MTLBuffer` or `MTLTexture` of `float` (FTLE field)

**Pass 1: Advection kernel**

```metal
kernel void advectParticles(
    texture3d<float, access::sample> velocityField [[texture(0)]],
    device float4* finalPositions [[buffer(0)]],
    constant FTLEParams& params [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.Nx || gid.y >= params.Ny || gid.z >= params.Nz)
        return;

    float3 pos = float3(
        params.domainMin.x + float(gid.x) * params.dx,
        params.domainMin.y + float(gid.y) * params.dy,
        params.domainMin.z + float(gid.z) * params.dz
    );

    constexpr sampler linearSampler(coord::normalized,
                                     address::clamp_to_edge,
                                     filter::linear);

    float t = params.t0;
    float tEnd = params.t0 + params.T;
    float h = params.dt * sign(params.T);

    for (int step = 0; step < params.maxSteps; step++) {
        if (abs(t - tEnd) < 1e-7f) break;

        float hActual = h;
        if (abs(t + hActual - params.t0) > abs(params.T))
            hActual = tEnd - t;

        float3 uvw = (pos - params.domainMin) / params.domainSize;
        if (any(uvw < 0.0f) || any(uvw > 1.0f)) break;

        // RK4
        float3 k1 = velocityField.sample(linearSampler, uvw).xyz;
        float3 p2 = pos + 0.5f * hActual * k1;
        float3 uvw2 = (p2 - params.domainMin) / params.domainSize;
        float3 k2 = velocityField.sample(linearSampler, uvw2).xyz;

        float3 p3 = pos + 0.5f * hActual * k2;
        float3 uvw3 = (p3 - params.domainMin) / params.domainSize;
        float3 k3 = velocityField.sample(linearSampler, uvw3).xyz;

        float3 p4 = pos + hActual * k3;
        float3 uvw4 = (p4 - params.domainMin) / params.domainSize;
        float3 k4 = velocityField.sample(linearSampler, uvw4).xyz;

        pos += (hActual / 6.0f) * (k1 + 2.0f*k2 + 2.0f*k3 + k4);
        t += hActual;
    }

    uint idx = gid.x + gid.y * params.Nx + gid.z * params.Nx * params.Ny;
    finalPositions[idx] = float4(pos, 0.0f);
}
```

**Pass 2: FTLE computation kernel**

```metal
kernel void computeFTLE(
    device const float4* finalPositions [[buffer(0)]],
    device float* ftleField [[buffer(1)]],
    constant FTLEParams& params [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.Nx || gid.y >= params.Ny || gid.z >= params.Nz)
        return;

    uint i = gid.x, j = gid.y, k = gid.z;
    uint Nx = params.Nx, Ny = params.Ny, Nz = params.Nz;

    // Linear index helper
    #define IDX(x, y, z) ((x) + (y) * Nx + (z) * Nx * Ny)

    // X derivative (central / one-sided)
    float3 dPhidx;
    if (i == 0)
        dPhidx = (finalPositions[IDX(1,j,k)].xyz -
                  finalPositions[IDX(0,j,k)].xyz) / params.dx;
    else if (i == Nx - 1)
        dPhidx = (finalPositions[IDX(Nx-1,j,k)].xyz -
                  finalPositions[IDX(Nx-2,j,k)].xyz) / params.dx;
    else
        dPhidx = (finalPositions[IDX(i+1,j,k)].xyz -
                  finalPositions[IDX(i-1,j,k)].xyz) / (2.0f * params.dx);

    // Y derivative
    float3 dPhidy;
    if (j == 0)
        dPhidy = (finalPositions[IDX(i,1,k)].xyz -
                  finalPositions[IDX(i,0,k)].xyz) / params.dy;
    else if (j == Ny - 1)
        dPhidy = (finalPositions[IDX(i,Ny-1,k)].xyz -
                  finalPositions[IDX(i,Ny-2,k)].xyz) / params.dy;
    else
        dPhidy = (finalPositions[IDX(i,j+1,k)].xyz -
                  finalPositions[IDX(i,j-1,k)].xyz) / (2.0f * params.dy);

    // Z derivative
    float3 dPhidz;
    if (k == 0)
        dPhidz = (finalPositions[IDX(i,j,1)].xyz -
                  finalPositions[IDX(i,j,0)].xyz) / params.dz;
    else if (k == Nz - 1)
        dPhidz = (finalPositions[IDX(i,j,Nz-1)].xyz -
                  finalPositions[IDX(i,j,Nz-2)].xyz) / params.dz;
    else
        dPhidz = (finalPositions[IDX(i,j,k+1)].xyz -
                  finalPositions[IDX(i,j,k-1)].xyz) / (2.0f * params.dz);

    #undef IDX

    // Cauchy-Green tensor
    float C11 = dot(dPhidx, dPhidx);
    float C12 = dot(dPhidx, dPhidy);
    float C13 = dot(dPhidx, dPhidz);
    float C22 = dot(dPhidy, dPhidy);
    float C23 = dot(dPhidy, dPhidz);
    float C33 = dot(dPhidz, dPhidz);

    // Trigonometric eigenvalue solution
    float I1 = C11 + C22 + C33;
    float I2 = C11*C22 + C22*C33 + C11*C33 - C12*C12 - C23*C23 - C13*C13;
    float I3 = C11*(C22*C33 - C23*C23)
             - C12*(C12*C33 - C23*C13)
             + C13*(C12*C23 - C22*C13);

    float p = (I1*I1 - 3.0f*I2) / 9.0f;
    float q = (2.0f*I1*I1*I1 - 9.0f*I1*I2 + 27.0f*I3) / 54.0f;

    float lambdaMax;
    if (p <= 1e-10f) {
        lambdaMax = I1 / 3.0f;
    } else {
        float sqrtP = sqrt(p);
        float cosArg = clamp(q / (p * sqrtP), -1.0f, 1.0f);
        float theta = acos(cosArg) / 3.0f;
        lambdaMax = I1 / 3.0f + 2.0f * sqrtP * cos(theta);
    }

    float absT = abs(params.T);
    float sigma = (lambdaMax > 1.0f) ? log(sqrt(lambdaMax)) / absT : 0.0f;

    ftleField[gid.x + gid.y * Nx + gid.z * Nx * Ny] = sigma;
}
```

### 4.3 Performance Characteristics

Memory requirements for 3D FTLE on grid Nx x Ny x Nz:

| Buffer | Size | Example (256^3) | Example (500x500x100) |
|--------|------|-----------------|----------------------|
| Final positions (float4) | N * 16 B | 256 MB | 400 MB |
| FTLE output (float) | N * 4 B | 64 MB | 100 MB |
| Velocity 3D texture (float4) | varies | 256 MB | 400 MB |
| **Total** | | **~576 MB** | **~900 MB** |

On Apple Silicon unified memory (M1 Pro: 16-32 GB, M2 Ultra: 64-192 GB), these sizes are well within limits.

**Compute cost**: Advection dominates. Each particle requires maxSteps * 4 texture samples (RK4). With 100 steps and 25M particles, that is 10B texture samples. Apple M1 Pro (~4.6 TFLOPS) handles this in approximately 2-10 seconds depending on step count and texture cache behavior.

### 4.4 Optimization Strategies

1. **Adaptive step size (RK45)**: Reduces unnecessary steps in smooth regions. Introduces warp divergence on GPU but typically wins over fixed tiny steps.

2. **Coarse-to-fine**: Compute on coarse grid first, identify high-FTLE regions, refine locally. Analogous to adaptive mesh refinement.

3. **Flow map composition** (Brunton & Rowley, 2010): For computing FTLE at multiple start times, pre-compute short-time flow maps and compose them. Two variants exist:

   **Unidirectional composition**: Construct a time-T flow map by composing N shorter time-h maps (T = N*h):
   ```
   phi(t0, t0+T) = phi(t0+(N-1)*h, t0+N*h) . ... . phi(t0+h, t0+2*h) . phi(t0, t0+h)
   ```
   For the deformation gradient:
   ```
   grad(phi(t0, t0+T)) = grad(phi_N) * grad(phi_{N-1}) * ... * grad(phi_1)
   ```
   Each intermediate flow map stores the final positions of every grid point. To compute FTLE at a new start time t0+h, one drops the first map and appends a new one: phi(t0+h, t0+T+h) = phi_new . phi_N . ... . phi_2.

   **Memory cost**: N intermediate flow maps, each storing Nx*Ny*Nz float3 positions. For Isabel at 250x250x50 with N=8 sub-maps: 8 * 25M * 12B = 2.4 GB. Feasible on Apple Silicon with >=16 GB unified memory.

   **Speedup**: Reduces cost from O(N_times * N_steps) to O(N_times * N_sub + N_sub * N_steps/N_sub). For an animation of FTLE over 40 start times, this provides ~10x speedup.

   **Error analysis**: Composition error accumulates multiplicatively in the gradient. For well-resolved intermediate maps, the error is dominated by spatial interpolation error in each composition step. Brunton & Rowley show this error is small for smooth flows but can grow near strong LCS (where the gradient varies rapidly across grid cells).

   **Bidirectional composition**: Combines forward and backward maps to halve memory, but introduces error proportional to the backward-time FTLE field magnitude. Not recommended for hurricane-type flows with strong coherent structures.

   **C++ implementation sketch**:
   ```cpp
   // Pre-compute N intermediate flow maps phi_k: phi(t0 + k*h, t0 + (k+1)*h)
   struct FlowMapSlice {
       std::vector<Vec3f> finalPositions;  // Nx*Ny*Nz grid of advected positions
       float t_start, t_end;
   };

   // Compose by advecting through each slice using spatial interpolation
   Vec3f composeFlowMap(const Vec3f& x0, const Domain3D& domain,
                         const std::vector<FlowMapSlice>& slices,
                         int Nx, int Ny, int Nz)
   {
       Vec3f pos = x0;
       for (const auto& slice : slices) {
           // Interpolate pos in slice.finalPositions using trilinear
           pos = interpolateFlowMap(pos, slice.finalPositions, domain, Nx, Ny, Nz);
       }
       return pos;
   }
   ```

4. **2D slice approach**: For 3D flows, compute FTLE on a 2D slice (fixed z-level). Memory: O(Nx * Ny) instead of O(Nx * Ny * Nz). Often sufficient for visualization.

5. **Texture cache optimization**: Advection has divergent access patterns (particles spread out), but gradient computation has regular stencil access. Two-pass design exploits this.

6. **Half-precision**: Gradient computation and eigenvalue solver can use float16 on Apple GPUs with minimal accuracy loss, doubling throughput.

---

## 5. Ridge Extraction for LCS Visualization

### 5.1 Thresholding (Phase 1 -- Simplest)

Select FTLE threshold sigma_threshold and extract isosurface using marching cubes.

**Advantages**: Integrates directly with existing `MarchingCubes` and `isosurfaceMeshBridge` infrastructure. Fast.

**Disadvantages**: Threshold is manual. Result is a level set, not a ridge. Thick high-FTLE regions produce fat surfaces. Sensitive to threshold value.

**Heuristic**: Choose sigma_threshold as mean + 2*stdev, or the 95th percentile.

### 5.2 Height Ridge Extraction (Phase 2 -- Sharper)

A height ridge of scalar field f is a manifold along which f is locally maximal in directions of greatest curvature. Conditions at point x:

```
1. e_min^T * grad(f) = 0    (gradient vanishes along min curvature direction)
2. lambda_min(H) < 0         (concave in that direction)
```

where H is the Hessian of f and e_min is the eigenvector of its smallest eigenvalue.

Requires computing second derivatives of the FTLE field (Hessian), which amplifies noise. Applied to FTLE by Sadlo & Peikert (2007) and Schultz et al. (2010).

### 5.3 Marching Ridges (3D)

Compute ridge condition g(x) = e_min^T * grad(f) on the FTLE grid, then extract the zero-surface of g using marching cubes, constrained to cells where lambda_min(H) < 0.

### 5.4 Particle-Based Ridge Extraction (Stelter et al., 2025)

A recent method by Stelter, Roessl, and Theisel (Computer Graphics Forum, 2025) introduces a particle-based approach to extract dynamic 3D FTLE ridge geometry that is 13 to over 300 times faster than Marching Ridges.

**Key ideas**:

1. **Pre-computed FTLE grid as input**: FTLE values on a regular grid are computed once as a pre-process. The ridge extraction operates only on the scalar FTLE field, not the flow map itself, avoiding expensive re-integration during extraction.

2. **Particle system on ridges**: Particles are initialized on ridge candidates and then evolved using attraction/repulsion forces to sample ridges uniformly. Three steps per iteration:
   - **Ridge constraint**: Each particle is projected onto the local ridge (the locus where the gradient of FTLE is orthogonal to the eigenvector of minimum Hessian eigenvalue, with negative curvature in that direction).
   - **Neighbor spawning**: Constrained particles create new particles in unsampled slices of their support range.
   - **Position update**: Particles adjust positions via inter-particle forces for uniform spacing.

3. **Temporal reuse**: For series of integration times T_1, T_2, ..., results from T_k are used to warm-start T_{k+1}, reducing redundant computation.

4. **Adapted distance measure**: An adapted metric in the energy function reduces the number of particles needed for accurate ridge representation.

**Reference implementation**: https://github.com/Daniel-Stelter/FTLE-Ridge-Extraction

**Relevance to VisuTwin Canvas**: This method is most valuable for high-quality offline LCS extraction when Phase 2 (height ridge extraction) is needed. For interactive exploration, the isosurface approach (Phase 1) remains more practical because it reuses existing MarchingCubes infrastructure directly.

### 5.5 Recommended Approach for VisuTwin Canvas

**Phase 1**: Isosurface extraction (marching cubes) on the FTLE scalar field with adjustable threshold. Integrates directly with existing `MarchingCubes` algorithm and `isosurfaceMeshBridge`. Threshold exposed as dataflow node parameter.

**Phase 2**: Height ridge extraction for sharper LCS. Requires adding Hessian computation (second-order finite differences) and modified marching cubes for ridge condition zero-surface.

---

## 6. Practical Considerations

### 6.1 Grid Resolution

Particle seeding grid must resolve the thinnest LCS features:

- **2D**: 4-8x the desired LCS resolution. For 500x500 velocity field, use 1000x1000 particles.
- **3D**: Grid matching velocity field resolution is often sufficient as a starting point, since LCS are surfaces (codimension 1).

**Under-resolution artifacts**: FTLE ridges appear smeared or broken when grid is too coarse.

### 6.2 Integration Time T

Most critical parameter:

- **Too short**: LCS unresolved. FTLE field appears noisy and uniform.
- **Too long**: Particles leave domain. Flow map becomes highly folded, making FD gradient unreliable.
- **Optimal**: Typically 3-10 characteristic time scales.

**For Isabel hurricane**: With dominant rotation period ~12-24 hours (48 timesteps at 1-hour intervals), T of 6-12 hours (6-12 timesteps) is a reasonable starting point.

### 6.3 Handling Particles Leaving Domain

Recommended approach (combining two strategies):

1. **Clamp to boundary**: Stop advection at domain boundary. Underestimates FTLE near boundaries.
2. **Mark as invalid**: Flag boundary particles. If any of the 6 FD neighbors are flagged, set FTLE to 0 or NaN.

### 6.4 Memory Optimization

1. **Block-wise computation**: Divide domain into blocks (e.g., 64^3) with 1-cell overlap. Reduces peak memory from O(N_total) to O(N_block).
2. **2D slice**: O(Nx * Ny) memory. Multiple slices combinable for 3D.
3. **On-the-fly gradient**: Advect center + 6 neighbors simultaneously, compute gradient, discard. Reduces memory but recomputes advection 7x.

### 6.5 Numerical Stability

- **Large T deformation**: Gradient entries grow exponentially. Compute log(eigenvalue) directly where possible.
- **Zero-velocity regions**: Produce identity C (lambda_max = 1, FTLE = 0). Numerically stable.
- **Symmetric eigenvalue solver**: Trigonometric method is stable and branch-free. Use atan2-based formulation for better numerical conditioning per Harari (2023).
- **Linearization breakdown** (Shadden lab tutorial): The FTLE computation assumes that the deformation gradient accurately represents the local mapping via linearization. This assumption breaks down as |T| increases with finite grid spacing. The remedy is to use finer grids or shorter T. If FTLE ridges appear blurred or broken, the grid is too coarse for the chosen T.
- **RK4 vs RK45**: For steady or slowly-varying fields, fixed-step RK4 is sufficient. For highly unsteady fields with sharp velocity gradients, adaptive RK45 (Runge-Kutta-Fehlberg) with error control is recommended. The Shadden lab tutorial uses RK45 with third-order spatial interpolation. In the VisuTwin Canvas context, `IntegralLineTracer3D::advectRk4()` provides RK4; an RK45 variant would add ~50% more function evaluations per step but allows larger average step sizes.
- **Spatial interpolation order**: Third-order (cubic) spatial interpolation is recommended for discrete velocity data (Shadden et al., 2005). The existing `VectorField3D::sampleTrilinear()` provides second-order (trilinear). For improved accuracy, tricubic (Catmull-Rom) interpolation could be added. For GPU, hardware trilinear filtering is effectively free; tricubic would require 64 texture lookups (8 trilinear evaluations) per sample.

### 6.6 Time-Varying FTLE and Temporal Interpolation

For time-dependent velocity fields (like the Isabel hurricane with 48 hourly timesteps), the advection step requires sampling the velocity at intermediate times between available snapshots.

**Temporal interpolation requirements**:

1. **Linear interpolation** between bracketing timesteps is the simplest approach:
   ```
   v(x, t) = (1 - alpha) * v_k(x) + alpha * v_{k+1}(x)
   where alpha = (t - t_k) / (t_{k+1} - t_k)
   ```
   Accuracy: O(dt_data) where dt_data is the time between snapshots. Adequate when the velocity field changes slowly relative to dt_data.

2. **Quadratic Bezier interpolation** uses three timesteps (k-1, k, k+1) for smoother transitions. Research shows <1% normality failure with 12 timestep intervals.

3. **Catmull-Rom (cubic) interpolation** uses four timesteps for C1-continuous velocity evolution. Higher accuracy but requires caching 4 timesteps simultaneously.

**Integration with existing infrastructure**:

The `TimestepCache<VectorField3D>` in `viz/temporal/timestepCache.h` provides exactly the caching infrastructure needed. For FTLE computation on the Isabel dataset:

- Forward FTLE at t0=25 with T=8 requires velocity fields from timestep 25 to 33
- Each wind field timestep requires 3 component files (U, V, W)
- At subsample=2 (250x250x50), each timestep is ~37.5 MB (3 * 12.5 MB per component)
- Total for T=8: ~300 MB, well within Apple Silicon unified memory limits

**Time-varying advection kernel** (CPU):

```cpp
/// Advect a single particle through a time-varying field.
/// Uses linear interpolation between discrete timestep snapshots.
Vec3f advectTimeVarying(
    const Vec3f& x0,
    float t0, float T, float dt,
    int maxSteps,
    const std::function<const VectorField3D*(int)>& getField,
    int totalTimesteps,
    float timestepDuration)
{
    Vec3f pos = x0;
    float t = t0;
    float tEnd = t0 + T;
    float h = dt * (T > 0 ? 1.0f : -1.0f);

    for (int step = 0; step < maxSteps; ++step) {
        if (std::abs(t - tEnd) < 1e-7f) break;

        float hActual = h;
        if (std::abs(t + hActual - t0) > std::abs(T))
            hActual = tEnd - t;

        // Determine timestep indices and interpolation weight
        float continuousStep = t / timestepDuration;
        int stepIdx0 = std::clamp(static_cast<int>(std::floor(continuousStep)),
                                   0, totalTimesteps - 1);
        int stepIdx1 = std::clamp(stepIdx0 + 1, 0, totalTimesteps - 1);
        float alpha = continuousStep - static_cast<float>(stepIdx0);
        alpha = std::clamp(alpha, 0.0f, 1.0f);

        const VectorField3D* field0 = getField(stepIdx0);
        const VectorField3D* field1 = getField(stepIdx1);
        if (!field0 || !field1) break;

        // Time-interpolated sampler
        auto sampleV = [&](const Vec3f& p) -> Vec3f {
            Vec3f v0 = field0->sampleTrilinear(p);
            Vec3f v1 = field1->sampleTrilinear(p);
            return {v0[0] + alpha * (v1[0] - v0[0]),
                    v0[1] + alpha * (v1[1] - v0[1]),
                    v0[2] + alpha * (v1[2] - v0[2])};
        };

        // RK4 with time-interpolated velocity
        Vec3f k1 = sampleV(pos);
        Vec3f p2 = {pos[0] + 0.5f*hActual*k1[0],
                    pos[1] + 0.5f*hActual*k1[1],
                    pos[2] + 0.5f*hActual*k1[2]};
        Vec3f k2 = sampleV(p2);
        Vec3f p3 = {pos[0] + 0.5f*hActual*k2[0],
                    pos[1] + 0.5f*hActual*k2[1],
                    pos[2] + 0.5f*hActual*k2[2]};
        Vec3f k3 = sampleV(p3);
        Vec3f p4 = {pos[0] + hActual*k3[0],
                    pos[1] + hActual*k3[1],
                    pos[2] + hActual*k3[2]};
        Vec3f k4 = sampleV(p4);

        pos = {pos[0] + (hActual/6.0f)*(k1[0]+2*k2[0]+2*k3[0]+k4[0]),
               pos[1] + (hActual/6.0f)*(k1[1]+2*k2[1]+2*k3[1]+k4[1]),
               pos[2] + (hActual/6.0f)*(k1[2]+2*k2[2]+2*k3[2]+k4[2])};

        t += hActual;
    }

    return pos;
}
```

**Note on temporal interpolation accuracy**: The RK4 substeps within a single timestep interval should ideally re-evaluate alpha at the substep time (t + h/2 for k2, k3). For short dt relative to timestepDuration, the error from using constant alpha is negligible. For dt close to timestepDuration, update alpha at each RK4 stage:

```cpp
// More accurate: update alpha at each RK4 substep time
auto sampleVAtTime = [&](const Vec3f& p, float tSample) -> Vec3f {
    float cs = tSample / timestepDuration;
    int idx0 = std::clamp(int(std::floor(cs)), 0, totalTimesteps - 1);
    int idx1 = std::clamp(idx0 + 1, 0, totalTimesteps - 1);
    float a = std::clamp(cs - float(idx0), 0.0f, 1.0f);
    const VectorField3D* f0 = getField(idx0);
    const VectorField3D* f1 = getField(idx1);
    Vec3f v0 = f0->sampleTrilinear(p);
    Vec3f v1 = f1->sampleTrilinear(p);
    return {v0[0]+a*(v1[0]-v0[0]), v0[1]+a*(v1[1]-v0[1]), v0[2]+a*(v1[2]-v0[2])};
};
```

---

## 7. Key Literature

### Foundational Theory

1. **Haller, G. & Yuan, G. (2000)**. "Lagrangian coherent structures and mixing in two-dimensional turbulence." *Physica D*, 147(3-4), 352-370.

2. **Haller, G. (2001)**. "Distinguished material surfaces and coherent structures in three-dimensional fluid flows." *Physica D*, 149(4), 248-277.

3. **Haller, G. (2002)**. "Lagrangian coherent structures from approximate velocity data." *Physics of Fluids*, 14(6), 1851-1861.

### FTLE Computation

4. **Shadden, S.C., Lekien, F., & Marsden, J.E. (2005)**. "Definition and properties of Lagrangian coherent structures from finite-time Lyapunov exponents in two-dimensional aperiodic flows." *Physica D*, 212(3-4), 271-304. [CANONICAL REFERENCE for FTLE-based LCS computation]

5. **Lekien, F., Shadden, S.C., & Marsden, J.E. (2007)**. "Lagrangian coherent structures in n-dimensional systems." *J. Mathematical Physics*, 48(6), 065404.

### Efficient Computation

6. **Garth, C., Gerber, S., Tricoche, X., & Hagen, H. (2007)**. "Efficient computation and visualization of coherent structures in fluid flow applications." *IEEE TVCG*, 13(6), 1464-1471.

7. **Brunton, S.L. & Rowley, C.W. (2010)**. "Fast computation of finite-time Lyapunov exponent fields for unsteady flows." *Chaos*, 20(1), 017503. [Flow map composition for efficiency]

### GPU Implementation

8. **Conti, C., Rossinelli, D., & Koumoutsakos, P. (2012)**. "GPU and APU computations of Finite Time Lyapunov Exponent fields." *J. Computational Physics*, 231(5), 2229-2244. [50-100x GPU speedup over CPU]

9. **Rapp, T. et al. (2019)**. "Highly efficient computation of FTLE on GPUs based on three-dimensional SPH datasets." *Computers & Fluids*, 175, 129-141.

10. **Rocamora, B. et al. (2024)**. "Aquila-LCS: GPU/CPU-accelerated particle advection schemes for large-scale simulations." *SoftwareX*, 27. [Recent GPU LCS tool]

### Variational LCS Theory

11. **Haller, G. (2011)**. "A variational theory of hyperbolic Lagrangian Coherent Structures." *Physica D*, 240(7), 574-598.

12. **Farazmand, M. & Haller, G. (2012)**. "Computing Lagrangian coherent structures from their variational theory." *Chaos*, 22(1), 013128.

### Ridge Extraction

13. **Sadlo, F. & Peikert, R. (2007)**. "Efficient visualization of Lagrangian coherent structures by filtered AMR ridge extraction." *IEEE TVCG*, 13(6), 1456-1463.

14. **Schultz, T., Theisel, H., & Seidel, H.-P. (2010)**. "Crease surfaces: From theory to extraction and application to diffusion tensor MRI." *IEEE TVCG*, 16(1), 109-119.

### Atmospheric Flow Applications

15. **Rutherford, B. & Dunkerton, T.J. (2012)**. "Finite-time Lyapunov exponents and Lagrangian coherent structures in tropical cyclone genesis." *Geophysical Research Letters*, 39.

16. **Bettencourt, J.H., Lopez, C., & Hernandez-Garcia, E. (2012)**. "Oceanic three-dimensional Lagrangian coherent structures: A study of a mesoscale eddy in the Benguela upwelling region." *Ocean Modelling*, 51, 73-83.

### Eigenvalue Computation

17. **Eberly, D. (2023)**. "A Robust Eigensolver for 3x3 Symmetric Matrices." Geometric Tools documentation.

18. **Harari, I. (2023)**. "Computation of eigenvalues of a real, symmetric 3x3 matrix with particular reference to the pernicious case of two nearly equal eigenvalues." *IJNME*, 124(7).

### Particle-Based Ridge Extraction

19. **Stelter, D., Roessl, C., & Theisel, H. (2025)**. "A Particle-Based Approach to Extract Dynamic 3D FTLE Ridge Geometry." *Computer Graphics Forum*, 35(3), cgf.15203. [13-300x faster than Marching Ridges; GitHub: https://github.com/Daniel-Stelter/FTLE-Ridge-Extraction]

### UVaFTLE and Recent GPU Tools

20. **Rocamora, B. et al. (2023)**. "UVaFTLE: Lagrangian finite time Lyapunov exponent extraction for fluid dynamic applications." *Journal of Supercomputing*, 79, 9635-9665. [Multi-GPU CUDA FTLE with emphasis on flowmap separation from FTLE computation]

21. **Lipinski, D., Cardwell, B., & Mohseni, K. (2012)**. "A 3D fast algorithm for computing Lagrangian coherent structures via ridge tracking." *arXiv:1202.5236*. [Ridge tracking in 3D for fast LCS computation]

### Neural and Monte Carlo Methods

22. **Rapp, T. & Peters, C. (2023)**. "Neural Monte Carlo rendering of finite-time Lyapunov exponent fields." *Visual Intelligence*, 1, 14. [Neural acceleration for FTLE rendering]

### Koopman / OTD Reduction

23. **Babaee, H. & Sapsis, T.P. (2016)**. "A minimization principle for the description of modes associated with finite-time instabilities." *Proceedings of the Royal Society A*, 472. [OTD reduction for reduced-cost FTLE computation; evolves single OTD mode alongside nonlinear dynamics]

---

## 8. 2D vs 3D Comparison

| Aspect | 2D FTLE | 3D FTLE |
|--------|---------|---------|
| Deformation gradient | 2x2 (4 components) | 3x3 (9 components) |
| Cauchy-Green tensor | 2x2 symmetric (3 independent) | 3x3 symmetric (6 independent) |
| Eigenvalue method | Quadratic formula | Cubic/trigonometric |
| FD stencil | 4 neighbors | 6 neighbors |
| LCS geometry | Curves | Surfaces |
| LCS extraction | Contour lines / ridge curves | Isosurfaces / ridge surfaces |
| Memory per particle | 8 B (float2) | 16 B (float4) |
| Typical grid | 512^2 to 2048^2 | 128^3 to 512^3 |
| Computation time | Seconds | Minutes to hours |

---

## 9. Integration with VisuTwin Canvas Architecture

### 9.1 Dataflow Node Design

Natural fit with the existing `DataflowNode` architecture in `viz/`:

```
[VectorField3D source] --> [FTLENode] --> [Volume3D (FTLE)] --> [MarchingCubes / VolumeRenderer]
                                |
                           parameters: t0, T, resolution,
                                       direction, maxSteps, dt
```

**FTLENode** as a `DataflowNode` subclass:
- Input port: `VectorField3D` (or time-series)
- Output port: `Volume3D` (FTLE scalar field)
- Parameters: t0, T, direction (forward/backward), resolution, dt, maxSteps

Output connects to existing infrastructure:
- `MarchingCubes` for isosurface extraction of LCS
- Transfer function + volume rendering for direct FTLE visualization
- `isosurfaceMeshBridge` for rendering LCS surfaces

### 9.2 CPU Implementation Path (Phase 1)

Reuse existing infrastructure:
1. `VectorField3D::sampleTrilinear()` for velocity interpolation
2. Adapt `IntegralLineTracer3D::advectRk4()` for single-particle advection (existing code at `/Users/arnis/dev/visutwin/visutwin-canvas/viz/algorithms/integralLineTracer3d.h`)
3. Gradient and eigenvalue as pure functions
4. Parallelize with `std::execution::par_unseq` or OpenMP `collapse(3)`

### 9.3 GPU Implementation Path (Phase 2)

1. Upload velocity field as `MTLTexture` (type3D, RGBA32Float)
2. Dispatch advection compute kernel [8, 8, 4] threadgroup (256 threads)
3. Dispatch FTLE kernel with same grid
4. Read back FTLE buffer or feed to marching cubes compute pipeline

Requires fleshing out `MetalComputePipeline` (currently skeleton at `/Users/arnis/dev/visutwin/visutwin-canvas/canvas/engine/platform/graphics/metal/`).

### 9.4 Isabel Hurricane Application

The project already has `loadIsabelWind()` in `/Users/arnis/dev/visutwin/visutwin-canvas/viz/loaders/isabelDataLoader.h` that loads U, V, W components into `VectorField3D` at configurable subsample rates.

**Data availability**: Isabel dataset includes U (east-west), V (north-south), W (vertical) velocity at 500x500x100 for 48 hourly timesteps. [CONFIRMED in isabelDataLoader.h]

**Recommended initial experiment**:
- Load wind at timestep 25 (near peak intensity)
- Subsample 2x -> 250x250x50 grid
- Compute forward FTLE with T = 8 hours (8 timesteps), dt = 0.1
- Extract LCS isosurface at 95th percentile FTLE
- Render via existing isosurfaceMeshBridge

### 9.5 Integration with Temporal Navigation Infrastructure

The FTLE computation for time-varying fields connects to the existing temporal navigation infrastructure developed for the Isabel dataset:

**TimestepCache for velocity fields**: The `TimestepCache<VectorField3D>` from `viz/temporal/timestepCache.h` can be shared between the temporal volume source node and the FTLE computation. This avoids duplicate loading of wind field timesteps. Key design point: FTLE computation needs random access to multiple timesteps simultaneously (all timesteps in [t0, t0+T]), whereas playback only needs 1-2 timesteps at a time. The cache should be sized to hold at least |T|/timestepDuration + 2 slots.

**Prefetching strategy**: For FTLE animation (varying t0), the FTLE node should signal to the cache which timesteps it will need next. The `TimestepCache::updatePrefetch()` method already supports direction-based prefetching, but FTLE needs batch prefetching of an entire range [t0_next, t0_next + T]. A new method `prefetchRange(int startIdx, int endIdx)` would be ideal.

**TemporalVectorFieldSourceNode**: Analogous to `TemporalVolumeSourceNode`, a `TemporalVectorFieldSourceNode` that wraps `TimestepCache<VectorField3D>` and exposes a time-interpolated velocity field would provide the clean interface for FTLE computation:

```cpp
class TemporalVectorFieldSourceNode final : public DataflowNode {
public:
    TemporalVectorFieldSourceNode(
        std::shared_ptr<TimestepCache<VectorField3D>> cache,
        int totalTimesteps)
        : cache_(std::move(cache))
        , totalTimesteps_(totalTimesteps)
    {}

    // ... standard DataflowNode interface ...

    /// Get the velocity field at a specific timestep index.
    /// Used by FTLENode for accessing arbitrary timesteps during advection.
    const VectorField3D* getFieldAtTimestep(int idx) const {
        auto slot = cache_->get(idx);
        return slot ? slot.get() : nullptr;
    }

private:
    std::shared_ptr<TimestepCache<VectorField3D>> cache_;
    int totalTimesteps_;
};
```

**EvalContext extension**: The FTLE computation parameters (T, direction, dt) could be exposed via EvalContext for dynamic control during playback, or more naturally as FTLENode parameters.

### 9.7 Key Parameters

| Parameter | Typical Range | Notes |
|-----------|--------------|-------|
| T (integration time) | 1-20 time units | Most critical; controls LCS sharpness |
| Resolution | 64^3 to 512^3 | Quality vs speed tradeoff |
| Direction | Forward / Backward | Forward = repelling, Backward = attracting |
| dt (step size) | 0.01 - 0.1 | Smaller = more accurate but slower |
| maxSteps | 100 - 10000 | Safety limit for advection loop |
| LCS threshold | Percentile-based | 90th-99th percentile of FTLE values |

**Parameter selection guidance from Shadden lab**:

- Grid spacing should be sufficiently small relative to T. If FTLE ridges appear blurred, reduce grid spacing or reduce T.
- For the Isabel hurricane (timestep duration = 1 hour, 48 timesteps): start with T = 6-8 hours. The domain constraint is that many particles exit the 500x500x100 grid within ~12 hours, so T > 12 may give diminishing returns.
- dt should be chosen so that particles do not skip more than ~0.5 grid cells per step. For Isabel at subsample=2 (spacing ~8 units): dt <= 8 / max_velocity. With max wind ~80 m/s: dt ~ 0.1 is reasonable.
- maxSteps = |T| / dt + safety margin. For T=8, dt=0.1: maxSteps = 100 is sufficient.

---

## 10. Implementation Roadmap

### Phase 1: CPU FTLE + Marching Cubes LCS (1-2 days)
- Implement `FTLEComputer` class in `viz/algorithms/`
- 2D and 3D variants
- Central/one-sided finite differences
- Closed-form eigenvalue solvers (quadratic for 2D, trigonometric for 3D)
- Output as `Volume3D` for direct marching cubes integration
- Test with Isabel wind field

### Phase 2: Dataflow Integration (0.5 day)
- `FTLENode` DataflowNode subclass in `viz/nodes/`
- Wire to existing MarchingCubes and isosurfaceMeshBridge
- Forward/backward FTLE with parameter control

### Phase 3: GPU Compute (2-3 days)
- Metal compute kernels for advection + FTLE
- `VectorFieldTexture3D` (existing in `viz/bridge/`) for velocity upload
- Two-pass pipeline with intermediate float4 buffer
- Benchmark against CPU path

### Phase 4: Advanced Features (ongoing)
- Height ridge extraction for sharper LCS
- Flow map composition for time-varying animation
- Adaptive refinement near high-FTLE regions
- 2D slice mode for interactive exploration

---

## 11. Complete FTLENode Dataflow Design

### 11.1 FTLENode Class (CPU, Steady-State Field)

```cpp
// File: viz/nodes/ftleNode.h

#pragma once

#include <memory>
#include <span>
#include <cmath>
#include <algorithm>
#include <vector>
#include <numeric>

#include "../dataFlow.h"
#include "../volume.h"
#include "../types/vectorField3d.h"

namespace vis
{
    enum class FTLEDirection : uint8_t
    {
        Forward,   ///< T > 0: repelling LCS
        Backward   ///< T < 0: attracting LCS
    };

    struct FTLEParams
    {
        Vec3i resolution{128, 128, 128};     ///< FTLE grid resolution
        float integrationTime = 5.0f;         ///< |T| in time units
        FTLEDirection direction = FTLEDirection::Forward;
        float dt = 0.05f;                    ///< RK4 step size
        int maxSteps = 2000;                  ///< Safety limit
        bool normalizeOutput = true;          ///< Normalize FTLE to [0,1]
    };

    class FTLENode final : public DataflowNode
    {
    public:
        explicit FTLENode(std::shared_ptr<DataflowNode> vectorFieldInput = nullptr)
            : vectorFieldInput_(std::move(vectorFieldInput))
        {}

        void setVectorFieldInput(std::shared_ptr<DataflowNode> input)
        {
            vectorFieldInput_ = std::move(input);
        }

        void setParams(const FTLEParams& params) { params_ = params; }
        [[nodiscard]] const FTLEParams& params() const { return params_; }

        std::span<const PortDesc> inputPorts() const override { return {in_, 1}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0 || !vectorFieldInput_) return {};

            AnyData fieldAny = vectorFieldInput_->evaluate(0, ctx);
            if (!fieldAny.is<VectorField3D>()) return {};

            auto field = fieldAny.get<VectorField3D>();
            if (!field || !field->valid()) return {};

            auto result = computeFTLE(*field, params_);
            return AnyData::make(std::move(result));
        }

    private:
        /// Core FTLE computation (steady-state field).
        static std::shared_ptr<Volume3D> computeFTLE(
            const VectorField3D& field,
            const FTLEParams& params)
        {
            const int Nx = params.resolution[0];
            const int Ny = params.resolution[1];
            const int Nz = params.resolution[2];
            const auto& dom = field.domain;

            const float dx = dom.extentX() / float(Nx - 1);
            const float dy = dom.extentY() / float(Ny - 1);
            const float dz = dom.extentZ() / float(Nz - 1);

            const float T = (params.direction == FTLEDirection::Forward)
                ? params.integrationTime : -params.integrationTime;
            const float absT = std::abs(T);

            const size_t N = size_t(Nx) * size_t(Ny) * size_t(Nz);

            // Step 1: Advect all particles
            std::vector<Vec3f> finalPos(N);

            // Embarrassingly parallel (OpenMP or std::execution)
            #pragma omp parallel for collapse(3) schedule(static)
            for (int k = 0; k < Nz; ++k) {
                for (int j = 0; j < Ny; ++j) {
                    for (int i = 0; i < Nx; ++i) {
                        Vec3f x0 = {dom.min[0] + float(i) * dx,
                                    dom.min[1] + float(j) * dy,
                                    dom.min[2] + float(k) * dz};
                        size_t idx = size_t(i) + size_t(j)*Nx + size_t(k)*Nx*Ny;
                        finalPos[idx] = advectRK4Steady(x0, T, params.dt,
                                                         params.maxSteps, field);
                    }
                }
            }

            // Step 2: Compute FTLE
            auto vol = std::make_shared<Volume3D>();
            vol->dims = params.resolution;
            vol->domain = dom;
            vol->data.resize(N);

            #pragma omp parallel for collapse(3) schedule(static)
            for (int k = 0; k < Nz; ++k) {
                for (int j = 0; j < Ny; ++j) {
                    for (int i = 0; i < Nx; ++i) {
                        Vec3f dPhidx = finiteDiffX(finalPos, i, j, k, Nx, Ny, Nz, dx);
                        Vec3f dPhidy = finiteDiffY(finalPos, i, j, k, Nx, Ny, Nz, dy);
                        Vec3f dPhidz = finiteDiffZ(finalPos, i, j, k, Nx, Ny, Nz, dz);

                        float C11 = dot3(dPhidx, dPhidx);
                        float C12 = dot3(dPhidx, dPhidy);
                        float C13 = dot3(dPhidx, dPhidz);
                        float C22 = dot3(dPhidy, dPhidy);
                        float C23 = dot3(dPhidy, dPhidz);
                        float C33 = dot3(dPhidz, dPhidz);

                        float lambdaMax = maxEigenvalue3x3Sym(
                            C11, C12, C13, C22, C23, C33);

                        float sigma = (lambdaMax > 1.0f)
                            ? std::log(std::sqrt(lambdaMax)) / absT
                            : 0.0f;

                        vol->data[size_t(i) + size_t(j)*Nx + size_t(k)*Nx*Ny] = sigma;
                    }
                }
            }

            // Optional normalization
            if (params.normalizeOutput && !vol->data.empty()) {
                float maxFTLE = *std::max_element(vol->data.begin(), vol->data.end());
                if (maxFTLE > 1e-10f) {
                    float inv = 1.0f / maxFTLE;
                    for (auto& v : vol->data) v *= inv;
                }
            }

            ++vol->version;
            return vol;
        }

        // ── Advection ──────────────────────────────────────────────────────

        static Vec3f advectRK4Steady(
            const Vec3f& x0, float T, float dt, int maxSteps,
            const VectorField3D& field)
        {
            Vec3f pos = x0;
            float t = 0.0f;
            float h = dt * (T > 0 ? 1.0f : -1.0f);

            for (int step = 0; step < maxSteps; ++step) {
                if (std::abs(t - T) < 1e-7f) break;

                float hActual = h;
                if (std::abs(t + hActual) > std::abs(T))
                    hActual = T - t;

                if (!field.domain.contains(pos)) break;

                Vec3f k1 = field.sampleTrilinear(pos);
                Vec3f p2 = add3(pos, scale3(k1, 0.5f * hActual));
                Vec3f k2 = field.sampleTrilinear(p2);
                Vec3f p3 = add3(pos, scale3(k2, 0.5f * hActual));
                Vec3f k3 = field.sampleTrilinear(p3);
                Vec3f p4 = add3(pos, scale3(k3, hActual));
                Vec3f k4 = field.sampleTrilinear(p4);

                pos = {pos[0] + (hActual/6.0f)*(k1[0]+2*k2[0]+2*k3[0]+k4[0]),
                       pos[1] + (hActual/6.0f)*(k1[1]+2*k2[1]+2*k3[1]+k4[1]),
                       pos[2] + (hActual/6.0f)*(k1[2]+2*k2[2]+2*k3[2]+k4[2])};

                t += hActual;
            }
            return pos;
        }

        // ── Finite differences ─────────────────────────────────────────────

        static Vec3f finiteDiffX(const std::vector<Vec3f>& pos,
                                  int i, int j, int k,
                                  int Nx, int Ny, int Nz, float dx)
        {
            auto idx = [Nx, Ny](int x, int y, int z) -> size_t {
                return size_t(x) + size_t(y)*Nx + size_t(z)*Nx*Ny;
            };
            if (i == 0)
                return scale3(sub3(pos[idx(1,j,k)], pos[idx(0,j,k)]), 1.0f/dx);
            if (i == Nx-1)
                return scale3(sub3(pos[idx(Nx-1,j,k)], pos[idx(Nx-2,j,k)]), 1.0f/dx);
            return scale3(sub3(pos[idx(i+1,j,k)], pos[idx(i-1,j,k)]), 1.0f/(2.0f*dx));
        }

        static Vec3f finiteDiffY(const std::vector<Vec3f>& pos,
                                  int i, int j, int k,
                                  int Nx, int Ny, int Nz, float dy)
        {
            auto idx = [Nx, Ny](int x, int y, int z) -> size_t {
                return size_t(x) + size_t(y)*Nx + size_t(z)*Nx*Ny;
            };
            if (j == 0)
                return scale3(sub3(pos[idx(i,1,k)], pos[idx(i,0,k)]), 1.0f/dy);
            if (j == Ny-1)
                return scale3(sub3(pos[idx(i,Ny-1,k)], pos[idx(i,Ny-2,k)]), 1.0f/dy);
            return scale3(sub3(pos[idx(i,j+1,k)], pos[idx(i,j-1,k)]), 1.0f/(2.0f*dy));
        }

        static Vec3f finiteDiffZ(const std::vector<Vec3f>& pos,
                                  int i, int j, int k,
                                  int Nx, int Ny, int Nz, float dz)
        {
            auto idx = [Nx, Ny](int x, int y, int z) -> size_t {
                return size_t(x) + size_t(y)*Nx + size_t(z)*Nx*Ny;
            };
            if (k == 0)
                return scale3(sub3(pos[idx(i,j,1)], pos[idx(i,j,0)]), 1.0f/dz);
            if (k == Nz-1)
                return scale3(sub3(pos[idx(i,j,Nz-1)], pos[idx(i,j,Nz-2)]), 1.0f/dz);
            return scale3(sub3(pos[idx(i,j,k+1)], pos[idx(i,j,k-1)]), 1.0f/(2.0f*dz));
        }

        // ── Eigenvalue (Harari-improved trigonometric) ─────────────────────

        static float maxEigenvalue3x3Sym(
            float C11, float C12, float C13,
            float C22, float C23, float C33)
        {
            float I1 = C11 + C22 + C33;
            float I2 = C11*C22 + C22*C33 + C11*C33
                     - C12*C12 - C23*C23 - C13*C13;
            float I3 = C11*(C22*C33 - C23*C23)
                     - C12*(C12*C33 - C23*C13)
                     + C13*(C12*C23 - C22*C13);

            float p = (I1*I1 - 3.0f*I2) / 9.0f;
            if (p <= 1e-10f) return I1 / 3.0f;

            float q = (2.0f*I1*I1*I1 - 9.0f*I1*I2 + 27.0f*I3) / 54.0f;
            float sqrtP = std::sqrt(p);
            float disc = std::max(0.0f, p*p*p - q*q);
            float theta = std::atan2(std::sqrt(disc), q) / 3.0f;
            return I1/3.0f + 2.0f * sqrtP * std::cos(theta);
        }

        // ── Vec3f helpers ──────────────────────────────────────────────────

        static float dot3(const Vec3f& a, const Vec3f& b) {
            return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
        }
        static Vec3f sub3(const Vec3f& a, const Vec3f& b) {
            return {a[0]-b[0], a[1]-b[1], a[2]-b[2]};
        }
        static Vec3f add3(const Vec3f& a, const Vec3f& b) {
            return {a[0]+b[0], a[1]+b[1], a[2]+b[2]};
        }
        static Vec3f scale3(const Vec3f& a, float s) {
            return {a[0]*s, a[1]*s, a[2]*s};
        }

        // ── Data members ───────────────────────────────────────────────────

        std::shared_ptr<DataflowNode> vectorFieldInput_;
        FTLEParams params_;

        PortDesc in_[1]{{"vectorField", type_id<VectorField3D>()}};
        PortDesc out_[1]{{"ftleField", type_id<Volume3D>()}};
    };
}
```

### 11.2 FTLE Pipeline Usage Example

```cpp
// Load Isabel wind at a single timestep
IsabelConfig config;
config.dataDir = "/Users/arnis/data/isabel/";
auto windResult = loadIsabelWind(25, config, 2);  // subsample=2 -> 250x250x50

if (windResult.success) {
    // Create vector field source node
    auto fieldSource = std::make_shared<VectorFieldGenerator3DNode>();
    fieldSource->setField(windResult.field);

    // Create FTLE node
    auto ftleNode = std::make_shared<FTLENode>(fieldSource);
    FTLEParams params;
    params.resolution = {125, 25, 125};  // coarser than field for speed
    params.integrationTime = 8.0f;        // 8 hours
    params.direction = FTLEDirection::Forward;
    params.dt = 0.1f;
    params.maxSteps = 200;
    ftleNode->setParams(params);

    // Evaluate to get FTLE volume
    EvalContext ctx;
    AnyData ftleData = ftleNode->evaluate(0, ctx);
    auto ftleVolume = ftleData.get<Volume3D>();

    // Extract LCS as isosurface at 95th percentile
    std::vector<float> sorted = ftleVolume->data;
    std::sort(sorted.begin(), sorted.end());
    float threshold = sorted[size_t(sorted.size() * 0.95)];

    MarchingCubesParams mcParams;
    mcParams.isovalue = threshold;
    auto lcsMesh = MarchingCubes::extract(*ftleVolume, mcParams);

    // Render via existing isosurfaceMeshBridge
    // isosurfaceMeshBridge(device, lcsMesh, ...);
}
```

### 11.3 Performance Estimates for Isabel Dataset

| Configuration | Grid | Particles | Est. CPU Time (M1 Pro) | Memory |
|---------------|------|-----------|----------------------|--------|
| Coarse preview | 64x16x64 | 65K | ~0.5 s | 1 MB |
| Standard | 125x25x125 | 390K | ~3 s | 6 MB |
| Full resolution | 250x50x250 | 3.1M | ~25 s | 50 MB |
| High quality | 500x100x500 | 25M | ~200 s | 400 MB |

Estimates assume: T=8 timesteps, dt=0.1, maxSteps=100, steady-state field. Time-varying adds ~2x overhead from temporal interpolation.

GPU compute (Metal) would reduce these by ~20-50x on Apple M1 Pro (2688 ALUs).
