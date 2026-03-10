# Surface LIC (Line Integral Convolution) for Flow Visualization on Surfaces

## Research Synthesis for VisuTwin Canvas

**Date:** 2026-02-20 (updated 2026-02-21)
**Context:** C++ scientific visualization project with Metal GPU backend, existing RK4 streamline tracing, mesh rendering with PBR shading, volume/surface CFD data (Hurricane Isabel).

---

## 1. Foundational Algorithm: LIC (Cabral & Leedom, 1993)

### 1.1 Core Formulation

Line Integral Convolution (LIC) produces a dense texture visualization of a 2D vector field by convolving a white noise texture along local streamlines. The mathematical formulation:

Given:
- **V(x)**: a 2D vector field
- **T(x)**: a white noise input texture (uncorrelated random intensities)
- **sigma(x, s)**: the streamline passing through point **x**, parameterized by arc length **s** (sigma(x, 0) = x)
- **k(s)**: a symmetric convolution kernel of half-length **L**

The LIC output intensity at pixel **x** is:

```
                 integral from -L to +L of  k(s) * T(sigma(x, s)) ds
    I(x)  =  -------------------------------------------------------
                 integral from -L to +L of  k(s) ds
```

The streamline sigma(x, s) is the integral curve of the vector field satisfying:

```
    d sigma / ds  =  V(sigma) / |V(sigma)|
    sigma(x, 0) = x
```

Note: the vector field is normalized to unit length for parameterization by arc length, so the streamline advances at constant speed regardless of the actual vector magnitude. Magnitude information can be encoded separately via color mapping or by modulating the kernel length.

### 1.2 Discrete Algorithm

In practice, for each output pixel p:

```
Algorithm: BasicLIC(V, T, L)
  Input:  V[W x H]   -- vector field (2-component, per pixel)
          T[W x H]   -- white noise texture (scalar, per pixel)
          L           -- half-kernel length in pixels (i.e., number of steps in each direction)
  Output: I[W x H]   -- LIC output texture

  for each pixel p = (px, py):
      // 1. Trace streamline forward from p
      pos_fwd[0] = p
      for i = 1 to L:
          v = bilinear_sample(V, pos_fwd[i-1])
          v_hat = normalize(v)
          pos_fwd[i] = pos_fwd[i-1] + v_hat * stepSize   // stepSize typically 1.0 pixel

      // 2. Trace streamline backward from p
      pos_bwd[0] = p
      for i = 1 to L:
          v = bilinear_sample(V, pos_bwd[i-1])
          v_hat = normalize(v)
          pos_bwd[i] = pos_bwd[i-1] - v_hat * stepSize

      // 3. Gather noise samples along streamline and convolve
      sum = 0
      weight_sum = 0
      for i = -L to +L:
          if i >= 0: sample_pos = pos_fwd[i]
          else:      sample_pos = pos_bwd[-i]
          noise_val = bilinear_sample(T, sample_pos)
          w = kernel(|i| / L)     // kernel weight
          sum += w * noise_val
          weight_sum += w

      I[p] = sum / weight_sum
```

The total number of fragments convolved per output pixel is `(2*L + 1)`, including the seed pixel at the center.

### 1.3 Kernel Functions

Common kernel choices:

| Kernel | Formula k(s) | Character |
|--------|--------------|-----------|
| **Box** (uniform) | k(s) = 1 for |s| <= L | Simplest, equal weight |
| **Hanning** | k(s) = 0.5 * (1 + cos(pi * s / L)) | Smooth falloff, good default |
| **Triangular** | k(s) = 1 - |s|/L | Linear taper |
| **Gaussian** | k(s) = exp(-s^2 / (2 * sigma^2)) | Smooth, truncated at 3*sigma |
| **Ramp** (asymmetric) | k(s) = s/L for s in [0, L] | Encodes flow direction (OLIC) |

### 1.4 Key Parameters

| Parameter | Typical Range | Effect |
|-----------|---------------|--------|
| **Kernel half-length L** | 10-50 pixels | Controls streak length. Too short: noisy. Too long: uniform gray. |
| **Noise resolution** | Same as output | Must match or exceed output resolution |
| **Noise type** | White noise | Uncorrelated uniform random in [0, 1] |
| **Integration method** | Euler or RK4 | RK4 more accurate for curved streamlines |
| **Step size** | 0.5-1.0 pixel | Sub-pixel for accuracy |
| **Normalize vectors** | Yes (default) | If yes, all streamlines advance at constant speed per step |

### 1.5 Contrast Enhancement (Post-Processing)

Raw LIC output tends toward mid-gray because the convolution averages noise. Enhancement is essential:

```
Algorithm: ContrastEnhanceLIC(I)
  // Method 1: Min-max histogram stretching (simplest, used by VTK)
  //   L = (L - m) / (M - m)
  //   where m, M are percentile-based min/max (e.g., 5th and 95th percentile)
  //   with optional saturation parameters:
  //     LowContrastEnhancementFactor:  fraction of pixels allowed to saturate at 0
  //     HighContrastEnhancementFactor: fraction of pixels allowed to saturate at 1
  m = percentile(I, LowFactor)
  M = percentile(I, 1.0 - HighFactor)
  I_enhanced = clamp((I - m) / (M - m), 0, 1)

  // Method 2: High-pass filter + rescale
  I_lowpass = gaussian_blur(I, sigma=L)
  I_highpass = I - alpha * I_lowpass        // alpha ~ 0.5
  I_enhanced = rescale_to_01(I_highpass)

  // Method 3: CLAHE (Contrast-Limited Adaptive Histogram Equalization)
  I_enhanced = CLAHE(I, clip_limit=2.0, tile_size=8)
```

**VTK/ParaView approach** [CONFIRMED from vtkSurfaceLICInterface source]: Two-stage contrast enhancement: first on the raw LIC output, then again after combining LIC with scalar colors. Each stage uses histogram stretching with separate low/high saturation factors. This two-stage approach prevents the color blending from washing out the LIC texture contrast.

---

## 2. Fast LIC (Stalling & Hege, 1995)

### 2.1 Key Insight

The original LIC computes a full streamline per pixel, leading to massive redundancy: adjacent pixels along the same streamline share nearly identical convolution neighborhoods. Stalling and Hege identified two sources of redundancy:

1. **Streamline reuse**: A single streamline covers many pixels, yet the basic LIC recomputes it independently for each pixel.
2. **Kernel reuse**: For a box filter, adjacent pixels along a streamline have output values that differ by only two terms (one added at the front, one removed at the back).

### 2.2 Algorithm

```
Algorithm: FastLIC(V, T, L)
  Input:  V, T, L (same as BasicLIC)
  Output: I[W x H]

  visited[W x H] = false

  for each pixel p not yet visited:
      // 1. Trace a long streamline through p (both directions)
      streamline = trace_streamline(V, p, max_length=2*L + extra)

      // 2. Walk along the streamline, maintaining a running sum
      //    Initialize kernel sum for first pixel
      sum = 0
      for i = 0 to 2*L:
          sum += T[streamline[i]]

      I[streamline[L]] = sum / (2*L + 1)
      visited[streamline[L]] = true

      // 3. Slide the kernel window along the streamline
      for j = L+1 to len(streamline) - L:
          sum += T[streamline[j + L]]      // add new front sample
          sum -= T[streamline[j - L - 1]]  // remove old back sample
          if not visited[streamline[j]]:
              I[streamline[j]] = sum / (2*L + 1)
              visited[streamline[j]] = true
```

**Speedup**: ~10x over basic LIC for typical parameters. The key optimization is the sliding window (running sum) along pre-computed streamlines, reducing per-pixel work from O(L) to O(1) amortized.

### 2.3 Limitations for GPU

Fast LIC is inherently sequential along each streamline (the running sum has a data dependency). This makes it poorly suited to GPU parallelism, where the per-pixel-independent basic LIC is actually preferred because each pixel can be computed independently in a fragment/compute shader.

---

## 3. Surface LIC: Extension to 3D Surfaces

### 3.1 The Challenge

The vector field lives on a curved 2D manifold embedded in 3D. The noise texture, the streamline tracing, and the convolution must all respect the surface geometry. Three main approaches exist:

### 3.2 Approach A: Image-Space Surface LIC (ISLiC)

**Principle**: Render the surface normally, then project the vector field to screen space and perform 2D LIC in image space.

**Advantages**:
- Simple to implement
- Leverages standard 2D LIC (runs in screen-space fragment shader)
- Naturally adapts resolution to screen (no parameterization needed)
- Fast: uses existing GPU rasterization pipeline

**Disadvantages**:
- View-dependent: LIC pattern changes as the camera moves (temporal incoherence)
- Resolution-dependent: zooming in reveals no additional detail
- Cannot visualize occluded parts of the surface
- Foreshortened regions get distorted textures

**Algorithm**:

```
Pass 1: Render surface to G-buffer
  - Color buffer: surface position (world space)   [RGBA32F]
  - Color buffer: surface normal (world space)      [RGBA16F]
  - Color buffer: projected vector field            [RG16F]
  - Depth buffer: standard depth

Pass 2: Generate noise texture (screen resolution)
  - White noise at screen resolution

Pass 3: Screen-space LIC (fragment shader)
  For each fragment:
    vec = texture(vectorBuffer, uv).xy     // screen-space vector
    if length(vec) < epsilon: output noise
    // Trace streamline in screen space (Euler steps)
    sum = 0; weight = 0
    pos = fragCoord
    for i = 0 to L:
        pos += normalize(vec) * stepSize
        vec = texture(vectorBuffer, pos / resolution).xy
        sum += texture(noise, pos / resolution).r * kernel(i)
        weight += kernel(i)
    // Repeat backward...
    output = sum / weight

Pass 4: Composite LIC with surface shading
  final_color = mix(pbr_shading, lic_texture, lic_alpha)
```

**VTK/ParaView production implementation** [CONFIRMED from vtkSurfaceLICInterface]: Uses exactly this approach in its GPU surface LIC mapper. The implementation:
1. Projects vectors from 3D surface onto the surface tangent plane, then into screen space
2. Renders pseudocolored surface geometry into a texture for later compositing
3. Caches the result of each stage in a texture so stages can be skipped during interaction when parameters have not changed
4. Default noise texture: 200x200 (tiled across screen)
5. Supports "Enhanced LIC" mode: computes LIC twice, using edge-enhanced (Laplacian) result of first pass as noise for second pass, producing much sharper streaks

**Output-Coherent ISLiC** (Huang & Pei, 2012): Addresses temporal coherence by precomputing a sequence of mipmap noise textures in a coarse-to-fine manner and mapping them onto triangles with randomly assigned but constant texture coordinates. This way the noise pattern is anchored to the surface, not the screen.

### 3.3 Approach B: Texture-Space Surface LIC

**Principle**: Parameterize the surface with UV coordinates, project the vector field into texture space, and perform LIC in the 2D UV domain.

**Advantages**:
- View-independent: LIC pattern is fixed to the surface
- Can be precomputed and cached
- Supports occluded surface regions

**Disadvantages**:
- Requires good UV parameterization (distortion-free is hard)
- Seams and singularities in the parameterization cause artifacts
- Non-uniform texel density causes varying visual quality

**The "Flow Charts" Approach** (Telea & van Wijk, 2003; Laramee et al., 2006): Segments the surface into overlapping patches, each with its own local parameterization. Key elements:

- **Center zones**: Disjoint patch regions where the LIC is authoritative
- **Buffer zones**: Extended boundaries for smooth advection across patch edges
- **Redirection maps**: When a particle exits one chart's center zone, it is transferred to the corresponding position on the adjacent chart using barycentric coordinate interpolation

```
Algorithm: FlowCharts_SurfaceLIC(mesh, V_surface, L)
  // 1. Segment mesh into overlapping charts
  charts = segment_mesh_into_charts(mesh, max_distortion=0.1)

  // 2. For each chart, project V onto local 2D coordinates
  for each chart C:
      V_local[C] = project_vectors_to_chart(V_surface, C)
      noise[C] = generate_noise(chart_resolution)

  // 3. Perform 2D LIC within each chart (including buffer zone)
  for each chart C:
      lic[C] = LIC_2D(V_local[C], noise[C], L)

  // 4. Composite: blend overlapping regions
  for each surface point:
      if in center zone of chart C:
          texel = lic[C]
      if in overlap zone:
          texel = weighted_blend(lic[C1], lic[C2], ...)
```

### 3.4 Approach C: Geometry-Based Surface LIC (Forssell & Cohen, 1995)

**Principle**: Trace streamlines directly on the triangle mesh surface (geodesic tracing) and convolve noise along these surface paths.

**Advantages**:
- Most geometrically accurate
- No parameterization distortion
- View-independent

**Disadvantages**:
- Expensive: geodesic tracing on meshes requires per-triangle intersection
- Hard to parallelize on GPU (variable-length streamlines crossing triangle boundaries)
- Complex implementation

**Per-Triangle Local LIC** (Forssell & Cohen, 1995; Mao et al., 1998):

```
Algorithm: GeometryBased_SurfaceLIC(mesh, V_surface, L)
  // For each triangle, define local 2D coordinates
  for each triangle T in mesh:
      // Project vertex positions to local 2D frame
      (e1, e2) = orthonormal_basis_on_triangle(T)
      local_coords[T] = project_vertices(T, e1, e2)

      // Project vector field to local 2D
      for each vertex v of T:
          V_local[v] = (dot(V_surface[v], e1), dot(V_surface[v], e2))

  // For each texel on the surface:
  for each output texel:
      // Trace streamline on the mesh surface
      pos = texel_position_on_mesh
      current_tri = containing_triangle(pos)
      samples_fwd = []
      for step = 0 to L:
          v = interpolate_vector(V_local, current_tri, pos)
          next_pos = pos + normalize(v) * step_size
          // Check if next_pos exits current triangle
          if exits_triangle(next_pos, current_tri):
              // Cross to adjacent triangle, transform coordinates
              (next_pos, current_tri) = cross_edge(next_pos, current_tri, mesh)
          samples_fwd.append(sample_noise(next_pos))
          pos = next_pos
      // Repeat backward...
      // Convolve
      output = convolve(samples_bwd + samples_fwd, kernel)
```

### 3.5 Approach Comparison Summary

| Criterion | Image-Space (ISLiC) | Texture-Space | Geometry-Based |
|-----------|-------------------|---------------|----------------|
| **Implementation complexity** | Low | Medium | High |
| **GPU friendliness** | Excellent | Good | Poor |
| **Temporal coherence** | Poor (unless output-coherent) | Good | Good |
| **Geometric accuracy** | Low (projection artifacts) | Medium (param distortion) | High |
| **Precomputable** | No | Yes | Yes |
| **Interactive rates** | Yes | Yes (if precomputed) | Usually offline |
| **Handles occlusion** | No | Yes | Yes |

**Recommended for VisuTwin Canvas**: Start with **Image-Space LIC** for its simplicity and GPU friendliness, then optionally add texture-space LIC for higher-quality offline rendering. The existing PBR pipeline with G-buffer-like data (position, normal) provides the foundation for ISLiC. This is exactly the approach VTK/ParaView uses in production.

---

## 4. GPU Implementation Strategies

### 4.1 Fragment Shader vs. Compute Shader for LIC

The choice between fragment shader and compute shader for the LIC computation pass matters for performance and flexibility. Key considerations:

| Factor | Fragment Shader | Compute Shader |
|--------|----------------|----------------|
| **Parallelism model** | One thread per output fragment | One thread per grid cell |
| **Texture access** | Bilinear sampling via sampler | Read/write access, no automatic filtering |
| **Output** | Writes to framebuffer/RT at fragment location | Writes to arbitrary texture coordinates |
| **Early-z** | Can skip occluded fragments | Must check depth manually |
| **Threadgroup memory** | Not available | Available (shared memory for local caching) |
| **Setup overhead** | Requires full-screen quad/triangle | Direct dispatch, no geometry |
| **Multi-pass reuse** | Natural (render pipeline) | Must encode/blit between passes |

**Recommendation for VisuTwin Canvas**: Use a **compute shader** for the LIC pass. Reasons:
1. The LIC computation writes one output per pixel independently -- a perfect compute workload.
2. No geometry setup needed (no full-screen triangle).
3. Threadgroup memory can be used to cache vector field tiles, reducing texture reads.
4. The existing `MetalComputePipeline` class (`canvas/engine/platform/graphics/metal/metalComputePipeline.h`) already provides compute pipeline caching with the `get(shader)` pattern.
5. For the vector field projection pass (Pass 1), use the forward render pipeline since it already rasterizes mesh geometry.

### 4.2 Fragment Shader LIC (Image-Space)

The most straightforward approach: each fragment independently traces a short streamline and computes its own convolution.

```metal
// Metal fragment shader pseudocode for screen-space LIC
// Used when LIC is implemented as a full-screen post-process render pass.

fragment float4 licFragment(
    LICVertexOut in [[stage_in]],
    texture2d<float> vectorFieldTex [[texture(0)]],   // screen-space projected vectors (RG)
    texture2d<float> noiseTex       [[texture(1)]],   // white noise
    texture2d<float> depthTex       [[texture(2)]],   // scene depth (for masking)
    constant LICParams& params      [[buffer(0)]],
    sampler linearSampler           [[sampler(0)]])
{
    float2 uv = in.texCoord;
    float2 resolution = float2(params.width, params.height);

    // Skip background pixels (no surface)
    float depth = depthTex.sample(linearSampler, uv).r;
    if (depth >= 0.9999) {
        return float4(0, 0, 0, 0);
    }

    float2 vec = vectorFieldTex.sample(linearSampler, uv).rg;
    float speed = length(vec);

    // Early out for zero-velocity regions
    if (speed < params.minVelocity) {
        float noise = noiseTex.sample(linearSampler, uv).r;
        return float4(float3(noise), 1.0);
    }

    float2 stepDir = normalize(vec) / resolution;  // normalize to UV space
    float stepSize = params.stepSize;   // typically 1.0 / max(width, height)

    float sum = 0.0;
    float weightSum = 0.0;
    int L = params.kernelHalfLength;    // typically 20-40

    // Forward trace
    float2 pos = uv;
    for (int i = 0; i <= L; i++) {
        float noise = noiseTex.sample(linearSampler, pos).r;
        float w = params.kernelType == 0
            ? 1.0                                    // box
            : 0.5 * (1.0 + cos(3.14159 * float(i) / float(L)));  // Hanning
        sum += w * noise;
        weightSum += w;

        // Advance along streamline
        float2 v = vectorFieldTex.sample(linearSampler, pos).rg;
        if (length(v) < params.minVelocity) break;
        pos += normalize(v) / resolution * stepSize;

        // Stay within bounds
        pos = clamp(pos, float2(0.001), float2(0.999));
    }

    // Backward trace
    pos = uv;
    for (int i = 1; i <= L; i++) {
        // Step backward
        float2 v = vectorFieldTex.sample(linearSampler, pos).rg;
        if (length(v) < params.minVelocity) break;
        pos -= normalize(v) / resolution * stepSize;
        pos = clamp(pos, float2(0.001), float2(0.999));

        float noise = noiseTex.sample(linearSampler, pos).r;
        float w = params.kernelType == 0
            ? 1.0
            : 0.5 * (1.0 + cos(3.14159 * float(i) / float(L)));
        sum += w * noise;
        weightSum += w;
    }

    float lic = (weightSum > 0.0) ? (sum / weightSum) : 0.5;

    // Optional: encode velocity magnitude as color
    // float t = clamp(speed / params.maxSpeed, 0.0, 1.0);
    // float3 color = transferFunction(t) * lic;

    return float4(float3(lic), 1.0);
}
```

### 4.3 Compute Shader LIC (Metal) -- Recommended

A compute shader approach is more flexible than fragment shaders for LIC, as it can write to arbitrary texture locations, use threadgroup memory for caching, and avoids rasterization overhead.

```metal
// Metal compute kernel for LIC
// This is the recommended implementation path for VisuTwin Canvas.

struct LICParams {
    uint width;
    uint height;
    int kernelHalfLength;   // L: number of steps in each direction
    float stepSize;         // step size in pixels (default: 1.0)
    float minVelocity;      // threshold below which pixels are considered stagnant
    uint kernelType;        // 0=box, 1=Hanning, 2=triangular, 3=Gaussian
    float animationPhase;   // [0, 1] for animated LIC (shifts noise sampling)
    uint enhancedLIC;       // 0=off, 1=on (two-pass with edge enhancement)
};

// Constexpr sampler for bilinear interpolation of the vector field.
// Using a sampler with compute kernels provides hardware bilinear filtering
// for sub-pixel streamline positions, which is critical for smooth LIC output.
constexpr sampler licSampler(coord::normalized, filter::linear, address::clamp_to_edge);

kernel void computeLIC(
    texture2d<float, access::sample> vectorField [[texture(0)]],  // RG16F: screen-space vectors
    texture2d<float, access::sample> noiseInput  [[texture(1)]],  // R8: white noise
    texture2d<float, access::read>   depthBuffer [[texture(2)]],  // depth (for masking)
    texture2d<float, access::write>  licOutput   [[texture(3)]],  // R8: LIC result
    constant LICParams& params                   [[buffer(0)]],
    uint2 gid                                    [[thread_position_in_grid]])
{
    if (gid.x >= params.width || gid.y >= params.height) return;

    float2 resolution = float2(params.width, params.height);
    float2 uv = (float2(gid) + 0.5) / resolution;

    // Read depth to mask non-surface pixels
    float depth = depthBuffer.read(gid).r;
    if (depth >= 0.9999) {
        licOutput.write(float4(0), gid);
        return;
    }

    float2 vec = vectorField.sample(licSampler, uv).rg;
    float speed = length(vec);

    // Stagnant region: output raw noise (optionally blended with mask color)
    if (speed < params.minVelocity) {
        float n = noiseInput.sample(licSampler, uv).r;
        licOutput.write(float4(float3(n), 1.0), gid);
        return;
    }

    int L = params.kernelHalfLength;
    float sum = 0.0;
    float wSum = 0.0;

    // Forward trace using Euler integration in normalized UV coordinates
    float2 pos = uv;
    for (int i = 0; i <= L; i++) {
        // Sample noise at current streamline position
        // For animated LIC, offset the noise sampling position along the streamline
        float2 noisePos = pos;
        if (params.animationPhase > 0.0) {
            // Phase offset shifts the convolution window along the streamline
            noisePos += normalize(vectorField.sample(licSampler, pos).rg) / resolution
                        * params.animationPhase * float(L);
        }
        float noise = noiseInput.sample(licSampler, noisePos).r;

        // Kernel weight
        float t = float(i) / float(L + 1);
        float w;
        if (params.kernelType == 0u) {
            w = 1.0;                                         // box
        } else if (params.kernelType == 1u) {
            w = 0.5 * (1.0 + cos(3.14159265 * t));          // Hanning
        } else if (params.kernelType == 2u) {
            w = 1.0 - t;                                     // triangular
        } else {
            w = exp(-4.5 * t * t);                           // Gaussian (sigma = L/3)
        }

        sum += w * noise;
        wSum += w;

        // Advance along streamline
        float2 v = vectorField.sample(licSampler, pos).rg;
        if (length(v) < params.minVelocity) break;
        pos += normalize(v) / resolution * params.stepSize;
        pos = clamp(pos, float2(0.0005), float2(0.9995));
    }

    // Backward trace
    pos = uv;
    for (int i = 1; i <= L; i++) {
        float2 v = vectorField.sample(licSampler, pos).rg;
        if (length(v) < params.minVelocity) break;
        pos -= normalize(v) / resolution * params.stepSize;
        pos = clamp(pos, float2(0.0005), float2(0.9995));

        float2 noisePos = pos;
        if (params.animationPhase > 0.0) {
            noisePos += normalize(vectorField.sample(licSampler, pos).rg) / resolution
                        * params.animationPhase * float(L);
        }
        float noise = noiseInput.sample(licSampler, noisePos).r;

        float t = float(i) / float(L + 1);
        float w;
        if (params.kernelType == 0u) {
            w = 1.0;
        } else if (params.kernelType == 1u) {
            w = 0.5 * (1.0 + cos(3.14159265 * t));
        } else if (params.kernelType == 2u) {
            w = 1.0 - t;
        } else {
            w = exp(-4.5 * t * t);
        }

        sum += w * noise;
        wSum += w;
    }

    float lic = (wSum > 0.0) ? (sum / wSum) : 0.5;
    licOutput.write(float4(float3(lic), 1.0), gid);
}
```

### 4.4 Enhanced LIC (Two-Pass with Edge Enhancement)

VTK's "Enhanced LIC" mode produces significantly sharper, more legible streaks by running LIC twice. The first pass produces a standard LIC image. A Laplacian edge-detection filter is applied to detect streak boundaries. The edge-enhanced result replaces the noise texture for a second LIC pass, which amplifies streak definition.

```metal
// Pass 1: Standard LIC (as above)
// Pass 2: Edge enhancement (Laplacian)
kernel void edgeEnhanceLIC(
    texture2d<float, access::read>  licInput  [[texture(0)]],
    texture2d<float, access::write> licEdged  [[texture(1)]],
    constant uint2& dims                      [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= dims.x || gid.y >= dims.y) return;
    if (gid.x == 0 || gid.y == 0 || gid.x >= dims.x - 1 || gid.y >= dims.y - 1) {
        licEdged.write(licInput.read(gid), gid);
        return;
    }

    // 3x3 Laplacian kernel: center = 4, neighbors = -1
    float center = licInput.read(gid).r;
    float laplacian =
        4.0 * center
        - licInput.read(uint2(gid.x - 1, gid.y)).r
        - licInput.read(uint2(gid.x + 1, gid.y)).r
        - licInput.read(uint2(gid.x, gid.y - 1)).r
        - licInput.read(uint2(gid.x, gid.y + 1)).r;

    // Add edge signal back to original (unsharp-mask style)
    float enhanced = clamp(center + 0.5 * laplacian, 0.0, 1.0);
    licEdged.write(float4(float3(enhanced), 1.0), gid);
}

// Pass 3: Run computeLIC again, but using licEdged as the noise texture
// This second pass refines the streaks using the edge-enhanced pattern as input.
```

### 4.5 Multi-Pass Pipeline for Surface LIC

The complete GPU pipeline for image-space surface LIC:

```
Pass 0: Noise Texture Generation (once, or per-frame for animation)
  - Generate WxH white noise texture via compute shader
  - For animated LIC: use time-varying seed or phase-shift method
  - Noise texture is tiled if smaller than screen (VTK default: 200x200)

Pass 1: G-Buffer / Vector Field Projection (render pass)
  - Render surface mesh with forward renderer
  - Vertex shader: standard model-view-projection + pass tangent-plane velocity
  - Fragment shader: project 3D surface vector to screen space, write to MRT:
    RT0: lit surface color (standard PBR output)   [RGBA8 or RGBA16F]
    RT1: projected vector field in screen space     [RG16F]
    RT2: velocity magnitude (for masking/coloring)  [R16F]
    RTD: depth buffer
  - Vector projection in fragment shader:
      vec3 V_world = surface_vector_at_fragment;
      // Project to screen space: Jacobian of the projection
      vec3 V_tangent = V_world - dot(V_world, view_dir) * view_dir;
      vec2 V_screen = (projMatrix * vec4(V_tangent, 0)).xy;
      output.rg = V_screen;

Pass 2: LIC Computation (compute shader)
  - Input: vector field texture, noise texture, depth texture
  - Output: LIC texture (R8Unorm)
  - Per-pixel streamline tracing + convolution (as in Section 4.3)
  - Total fragments per pixel: 2*L + 1

Pass 2b (optional): Enhanced LIC
  - Edge-enhance Pass 2 output via Laplacian
  - Re-run LIC using edge-enhanced texture as noise input
  - Total fragments per pixel: 2 * (2*L + 1) + edge pass

Pass 3: Contrast Enhancement (compute shader)
  - Min-max histogram stretching on the LIC texture
  - Optional: separate low/high saturation factors
  - Alternative: CLAHE for spatially adaptive contrast

Pass 4: Composite with PBR Surface Shading
  - Blend LIC texture with Pass 1 lit surface
  - Multiple strategies available (see Section 8)
  - Result written to final framebuffer
```

### 4.6 Metal-Specific Implementation Notes

**Texture Formats**:
- Vector field projection: `MTLPixelFormatRG16Float` (2 x 16-bit float, 4 bytes/pixel)
- Noise texture: `MTLPixelFormatR8Unorm` (1 byte/pixel)
- LIC output: `MTLPixelFormatR8Unorm` or `MTLPixelFormatRGBA8Unorm`
- G-buffer positions: `MTLPixelFormatRGBA32Float`
- Velocity magnitude: `MTLPixelFormatR16Float`

**Sampler Configuration**:
```metal
constexpr sampler licSampler(
    coord::normalized,
    filter::linear,         // bilinear for smooth streamline tracing
    address::clamp_to_edge  // prevent wrap-around artifacts
);
```

**Threadgroup Sizing** (for compute shader):
```cpp
// Metal compute dispatch for LIC
// 16x16 = 256 threads per threadgroup is a good default for Apple GPUs.
// Apple Silicon GPUs have 32 threads per SIMD group, so 256 = 8 SIMD groups.
MTL::Size threadGroupSize(16, 16, 1);
MTL::Size gridSize(
    (width  + 15) / 16,
    (height + 15) / 16,
    1
);
computeEncoder->dispatchThreadgroups(gridSize, threadGroupSize);
```

**Apple Family 9+ GPU Considerations** [CONFIRMED from Apple developer documentation]:
- On newer Apple GPUs (M3+, Apple Family 9), shader core memory has dynamic allocation with flexible on-chip memory. Reading directly from device/constant buffers may be faster than manually copying to threadgroup memory.
- For the LIC compute kernel, the vector field and noise textures are accessed via the texture cache. Since each thread traces a different streamline path, cache locality is poor for vector field reads. Threadgroup memory pre-loading of vector field tiles is therefore **still beneficial** for LIC, because adjacent threads tend to sample from a local neighborhood.
- Use `half` (16-bit float) for intermediate LIC accumulation to reduce register pressure: `half sum = 0.0h; half wSum = 0.0h;`
- Use SIMD group barrier (`threadgroup_barrier(mem_flags::mem_threadgroup)`) when synchronizing within a SIMD group for threadgroup memory patterns. If the threadgroup fits in a single SIMD (32 threads), a SIMD barrier suffices.

**Threadgroup Tiling Optimization** (optional, Phase 2):

For LIC with kernel half-length L, a thread at (x,y) may sample vector field texels up to L pixels away. A 16x16 threadgroup with L=20 needs a (16+2*20) x (16+2*20) = 56x56 tile of vector field data. This is 56*56*4 = 12,544 bytes per threadgroup for RG16F -- well within Metal's 32KB threadgroup memory limit.

```metal
// Threadgroup tiling pseudocode for vector field caching
// Not recommended for Phase 1 -- the hardware texture cache is adequate
// for moderate L values. Consider if profiling shows texture cache thrashing.

threadgroup float2 tileVF[TILE_SIZE][TILE_SIZE];  // TILE_SIZE = 16 + 2*L

// Load tile cooperatively
uint2 tileOrigin = uint2(threadgroup_position_in_grid) * 16 - uint2(L);
for (cooperative tile loading...) {
    tileVF[local.y][local.x] = vectorField.read(tileOrigin + local).rg;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Then sample from tileVF instead of vectorField.read() in the LIC loop
```

**Render-to-Texture**: The existing VisuTwin Canvas engine already has `RenderTarget` infrastructure (`canvas/engine/platform/graphics/renderTarget.h`) with MRT support (`colorBuffers` vector), render pass composition (`canvas/engine/scene/graphics/renderPassCameraFrame.h`), and the `MetalVolumeRaycastPass` / `MetalTaaPass` / `MetalComposePass` decomposition pattern. The LIC pass fits naturally as a compute pass dispatched between the forward pass and the compose pass.

**Existing Compute Pipeline**: `MetalComputePipeline` (`canvas/engine/platform/graphics/metal/metalComputePipeline.h`) provides a shader-keyed cache (`get(shader)`) that creates `MTL::ComputePipelineState*` on demand. The LIC compute shader can reuse this pattern directly.

---

## 5. LIC Variants and Enhancements

### 5.1 OLIC (Oriented LIC) -- Wegenkittl et al., 1997

Standard LIC produces symmetric streaks, hiding the flow direction. OLIC uses an asymmetric kernel:

```
k_olic(s) = {  s/L    for s in [0, L]   (forward: bright)
             {  0      for s in [-L, 0)  (backward: dark)
```

This creates "droplet" patterns that taper in the upstream direction, revealing directionality in still images.

**Alternative**: Instead of an asymmetric kernel, use a periodic noise texture (e.g., sparse dots or dashes) whose periodicity creates a sense of direction when convolved along streamlines. VTK's `ImpulseNoiseProbability` parameter controls this: setting it to less than 1.0 produces sparse noise with gaps that become oriented streaks after convolution.

### 5.2 UFLIC (Unsteady Flow LIC) -- Shen & Kao, 1998

For time-varying vector fields, UFLIC extends LIC to show temporal evolution:

```
Algorithm: UFLIC(V_t, V_{t+dt}, LIC_t, noise)
  // 1. Advect the previous LIC texture forward in time
  for each pixel p:
      p_new = p + V_t(p) * dt
      LIC_advected[p_new] = LIC_t[p]

  // 2. Blend with fresh noise to prevent blurring
  LIC_blended = (1 - alpha) * LIC_advected + alpha * noise

  // 3. Perform LIC on the new vector field using the blended texture
  LIC_{t+dt} = LIC(V_{t+dt}, LIC_blended, L)
```

The parameter alpha (typically 0.05-0.2) controls the injection rate of fresh noise, balancing temporal coherence against blur accumulation.

**GPUFLIC** (Li, Tricoche & Hansen, 2006): First faithful GPU implementation of UFLIC using GLSL fragment shaders. Achieved interactive rates for unsteady flow on regular grids.

### 5.3 IBFV (Image-Based Flow Visualization) -- van Wijk, 2002

A simpler, faster alternative to LIC that achieves similar visual results through iterative texture advection and blending. Each frame is generated as a blend between a warped version of the preceding image and background images composed of spatially and temporally filtered white noise.

```
Algorithm: IBFV(V, alpha=0.15, num_background=32)
  // Pre-generate a set of background noise images
  for b = 0 to num_background - 1:
      bg[b] = band_pass_filtered_noise(spatial_freq, b)

  frame[0] = bg[0]

  for each frame k:
      // 1. Warp previous frame by the flow field
      //    Implemented as mesh deformation: render a grid mesh where
      //    each vertex is displaced backward by the flow vector.
      //    GPU reads the previous frame as a texture on this deformed mesh.
      frame_warped = warp_by_field(frame[k-1], V, dt)

      // 2. Blend with periodic noise (cycles through background set)
      noise_k = bg[k % num_background]
      frame[k] = (1 - alpha) * frame_warped + alpha * noise_k

      // 3. Display frame[k] composited with surface
```

**Key implementation details**:
- The warping is done by rendering a deformed mesh where each vertex at (x,y) has its texture coordinates offset by -V(x,y)*dt. The GPU's texture interpolation does the advection.
- The background images are filtered to remove high frequencies (prevents aliasing) and cycled to prevent pattern locking.
- Alpha (decay factor) controls the streak length: smaller alpha = longer streaks but more blur. Typical: 0.05-0.15.
- Achieves ~50 fps on consumer hardware with under 100 lines of code.
- Handles unsteady flows on arbitrary meshes.

**IBFVS (Surface extension)** (van Wijk, 2003): Same algorithm applied to the surface mesh. The mesh vertices are displaced in screen space according to the projected surface flow vectors, and the texture coordinates are advected accordingly. This directly leverages the existing rasterization pipeline.

**Comparison with LIC**: IBFV produces visually similar results to LIC but converges over multiple frames rather than computing a single-frame result. For interactive exploration where the camera is moving, the iterative nature of IBFV produces smooth temporal transitions. For static screenshots, LIC produces cleaner single-frame results.

### 5.4 Animated LIC

For steady-state flows, animation reveals direction by phase-shifting the noise:

```
Algorithm: AnimatedLIC(V, L, frame_count)
  // Method 1: Phase-shifted convolution kernel (preferred for GPU)
  //   Shift the convolution window along the streamline by a phase offset
  //   that increases each frame. This is implemented in the compute shader
  //   by offsetting the noise sampling position.
  for frame f = 0 to frame_count - 1:
      phase = f / frame_count    // [0, 1)
      LIC_f = LIC_with_phase(V, noise, L, phase)
      //   Inside the kernel: sample noise at pos + phase * L * normalize(V)

  // Method 2: Translate noise along streamlines (expensive, requires advection)
  for frame f = 0 to frame_count - 1:
      phase = f / frame_count
      noise_f = shift_noise_along_field(base_noise, V, phase * L)
      LIC_f = BasicLIC(V, noise_f, L)

  // Method 3: Use periodic noise with time-varying phase
  for frame f = 0 to frame_count - 1:
      phase = f / frame_count
      for each pixel p:
          noise_f[p] = sin(2*PI*(hash(p) + phase))
      LIC_f = BasicLIC(V, noise_f, L)
```

Method 1 (phase-shifted kernel) is the cheapest: the same noise texture is reused, and only the sampling offset changes. It is implemented in the compute shader in Section 4.3 via the `animationPhase` parameter. The animation cycle length is `frame_count` frames; typical values are 30-60 frames for a smooth loop.

### 5.5 LIC-R (LIC Revisited) -- Mohammadi, Agus, Abushaikha & Schneider, VISIGRAPP 2025

A recent reformulation inspired by the material derivative from continuum mechanics. Key properties:

- **Formulation**: Reinterprets LIC as a regularized directional curvature flow along streamlines, using the material derivative operator D/Dt = partial/partial_t + V . grad.
- **Eulerian framework**: Eliminates the need for explicit numerical integration of streamlines and high-order interpolation. Instead, the convolution is computed via local differential operators on a fixed grid.
- **Discrete nature**: Makes it well-suited for irregular grids and sparse data, broadening applicability beyond regular grids.
- **Performance**: Up to 10x faster than classic LIC while maintaining comparable visual quality. The speedup comes from avoiding per-pixel streamline tracing.
- **GPU compatibility**: The entirely grid-based formulation maps naturally to GPU compute shaders without the variable-length streamline tracing that limits parallelism.
- **Limitations**: As a newer method (2025), it lacks the extensive validation and production deployment of classic LIC. The visual quality may differ subtly from traditional LIC for highly curved flows.

**Assessment for VisuTwin Canvas**: LIC-R is a promising future optimization but not recommended for the initial implementation. Start with the well-understood classic LIC algorithm (Section 4.3), then consider LIC-R as a performance upgrade once the pipeline is working.

---

## 6. Surface LIC on Isosurfaces (Specific to VisuTwin Canvas Use Case)

### 6.1 Vector Field on Isosurface

For CFD data like the Hurricane Isabel dataset, the typical workflow is:

1. Extract isosurface from a scalar field (e.g., cloud density) using marching cubes
2. Sample the 3D vector field (e.g., wind velocity) at each isosurface vertex
3. Project the 3D vector onto the surface tangent plane:

```cpp
// Project 3D vector V onto surface tangent plane at point with normal N
Vec3f projectToTangentPlane(const Vec3f& V, const Vec3f& N) {
    // V_tangent = V - (V . N) * N
    float dot = V[0]*N[0] + V[1]*N[1] + V[2]*N[2];
    return { V[0] - dot*N[0], V[1] - dot*N[1], V[2] - dot*N[2] };
}
```

### 6.2 Integration with Existing Marching Cubes

The existing `viz/algorithms/marchingCubes.h` produces `IsosurfaceMesh` with vertices and normals. The vector field can be sampled at each vertex using `VectorField3D::sampleTrilinear()`:

```cpp
// After marching cubes extraction:
for (auto& vertex : isoMesh.vertices) {
    Vec3f V_3d = vectorField.sampleTrilinear(vertex.position);
    Vec3f N = { vertex.normal[0], vertex.normal[1], vertex.normal[2] };
    Vec3f V_tangent = projectToTangentPlane(V_3d, N);
    vertex.tangentVelocity = V_tangent;  // store for later use
}
```

### 6.3 Per-Vertex vs. Per-Texel Vector Storage

For image-space LIC, the vector field does not need to be stored per-texel on the surface. Instead, the vector is interpolated during rasterization:

- Store tangent-plane-projected velocity as a per-vertex attribute (3 floats)
- Vertex shader passes it to the fragment shader (interpolated across triangle)
- Fragment shader projects to screen space and writes to the vector field render target

This avoids the need for surface parameterization entirely.

### 6.4 Depth Discontinuity Handling

When the LIC streamline tracing crosses a depth discontinuity (e.g., from the isosurface to the background, or between two disjoint surface regions), the trace should be terminated. This prevents streaks from "leaking" across surface boundaries.

```metal
// In the LIC compute kernel, after each step:
float depthHere = depthBuffer.read(uint2(clamp(pos * resolution, float2(0), resolution - 1))).r;
float depthDelta = abs(depthHere - depthAtSeed);
if (depthDelta > params.depthDiscontinuityThreshold) break;  // typically 0.01-0.05
```

This is particularly important for marching-cubes isosurfaces where multiple isosurface layers may overlap in screen space (as in the Isabel demo with 5 cloud density layers at different thresholds).

---

## 7. Noise Texture Generation

### 7.1 White Noise

The standard input for LIC. Each texel is independently sampled from a uniform distribution U(0, 1).

```cpp
// CPU-side noise generation
std::vector<uint8_t> generateWhiteNoise(int width, int height, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint8_t> dist(0, 255);
    std::vector<uint8_t> noise(width * height);
    for (auto& n : noise) n = dist(rng);
    return noise;
}
```

### 7.2 VTK Noise Types [CONFIRMED from vtkSurfaceLICInterface]

VTK supports three noise distributions, configurable via `NoiseType`:

| Type | Description | Use Case |
|------|-------------|----------|
| **UNIFORM** | Standard white noise, each texel U(0,1) | Default, good general purpose |
| **GAUSSIAN** | Normal distribution, mean=0.5, std=configurable | Softer streaks, fewer sharp artifacts |
| **PERLIN** | Coherent noise with spatial structure | More organic appearance |

Additional VTK noise parameters:
- **NoiseTextureSize**: Side length in pixels (default 200, tiled across screen)
- **NoiseGrainSize**: Each grain is grainSize^2 pixels in area (default 1 = single-pixel grains). Larger grains produce thicker streaks.
- **MinNoiseValue / MaxNoiseValue**: Grayscale range [0, 1] (default 0 to 1)
- **NumberOfNoiseLevels**: Quantizes noise to N discrete levels (default 1024). Fewer levels produce more "poster-like" streaks.
- **ImpulseNoiseProbability**: Fraction of pixels that are non-zero (default 1.0 = all). Values < 1.0 produce sparse/impulse noise for directional encoding.
- **ImpulseNoiseBackgroundValue**: Color of "empty" pixels when probability < 1.0 (default 0.0)

### 7.3 Sparse Noise (for OLIC)

Instead of dense white noise, use sparse dots or dashes:

```cpp
// Sparse noise: only ~5-10% of pixels are non-zero
std::vector<uint8_t> generateSparseNoise(int width, int height, float density, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::vector<uint8_t> noise(width * height, 0);
    for (auto& n : noise) {
        if (dist(rng) < density)
            n = 255;
    }
    return noise;
}
```

### 7.4 Blue Noise

Produces more visually pleasing results than white noise (fewer clumps), but is more expensive to generate. A practical approximation: generate white noise, then apply a small Gaussian blur to remove high-frequency clusters.

### 7.5 GPU Noise Generation (Metal Compute)

```metal
// Metal compute shader for noise generation
// Supports multiple noise types via the noiseType parameter.

struct NoiseParams {
    uint width;
    uint height;
    uint seed;            // frame-varying seed for animation
    uint noiseType;       // 0=uniform, 1=Gaussian, 2=impulse
    float minValue;       // min noise value (default 0.0)
    float maxValue;       // max noise value (default 1.0)
    float probability;    // impulse noise density (default 1.0)
    uint grainSize;       // texels per grain (default 1)
};

kernel void generateNoise(
    texture2d<float, access::write> noiseTex [[texture(0)]],
    constant NoiseParams& params             [[buffer(0)]],
    uint2 gid                                [[thread_position_in_grid]])
{
    if (gid.x >= params.width || gid.y >= params.height) return;

    // Quantize to grain size (multiple pixels map to same random value)
    uint2 grainId = gid / params.grainSize;

    // Wang hash for high-quality pseudo-random
    uint h = grainId.x * 1973u + grainId.y * 9277u + params.seed * 26699u;
    h = (h ^ (h >> 16)) * 0x45d9f3bu;
    h = (h ^ (h >> 16)) * 0x45d9f3bu;
    h = h ^ (h >> 16);

    float noise;
    if (params.noiseType == 0u) {
        // Uniform noise
        noise = float(h & 0xFFFFu) / 65535.0;
    } else if (params.noiseType == 1u) {
        // Box-Muller Gaussian approximation (single uniform -> approx Gaussian)
        float u = float(h & 0xFFFFu) / 65535.0;
        noise = 0.5 + 0.15 * (u - 0.5) * 6.0;  // rough Gaussian, mean 0.5
    } else {
        // Impulse noise
        float u = float(h & 0xFFFFu) / 65535.0;
        if (u > params.probability) {
            noiseTex.write(float4(float3(0.0), 1.0), gid);
            return;
        }
        // Re-hash for the actual noise value
        h = h * 0x85ebca6bu;
        h = h ^ (h >> 13);
        noise = float(h & 0xFFFFu) / 65535.0;
    }

    // Remap to [minValue, maxValue]
    noise = params.minValue + noise * (params.maxValue - params.minValue);
    noiseTex.write(float4(float3(noise), 1.0), gid);
}
```

### 7.6 Noise Texture Tiling

VTK's default noise texture is 200x200 pixels, tiled across the screen. This is adequate because the LIC convolution naturally blurs and correlates the noise, so tiling boundaries are not visible in the output. Benefits:
- Much smaller GPU memory footprint (200x200 = 40KB vs 1920x1080 = 2MB)
- Faster to generate
- For animated LIC, only the small noise texture needs to be regenerated per frame

For VisuTwin Canvas, starting with screen-resolution noise is simpler (no tiling logic needed), but switching to tiled noise is a straightforward optimization.

---

## 8. Integration with PBR Rendering

### 8.1 Compositing Strategies

The LIC texture (grayscale streaks) must be combined with the PBR-shaded surface. Several strategies, drawn from both the visualization literature and VTK's production implementation:

**Strategy 1: Modulate Diffuse (Multiplicative Blend)**

The simplest approach. The LIC texture modulates the diffuse component of the PBR output:

```metal
float3 pbr_color = diffuse * (directDiffuse + indirectDiffuse) + directSpecular + indirectSpecular;
float lic_value = licTexture.sample(sampler, uv).r;
// Remap from [0,1] to [lic_min, lic_max] to avoid overly dark regions
float lic_modulated = mix(0.3, 1.0, lic_value);
float3 final = pbr_color * lic_modulated;
```

**Strategy 2: Overlay Blend**

Preserves both light and dark details better than multiplicative:

```metal
float3 overlay(float3 base, float overlay_val) {
    float3 result;
    for (int i = 0; i < 3; i++) {
        if (base[i] < 0.5)
            result[i] = 2.0 * base[i] * overlay_val;
        else
            result[i] = 1.0 - 2.0 * (1.0 - base[i]) * (1.0 - overlay_val);
    }
    return result;
}

float lic = licTexture.sample(sampler, uv).r;
float3 final = overlay(pbr_color, lic);
```

**Strategy 3: LIC as Albedo Modulation (Before Lighting) -- Recommended for Phase 1**

Apply LIC to the base color/albedo before PBR lighting. This is the most physically motivated approach because the LIC texture acts as a surface microstructure pattern:

```metal
// In the forward fragment shader (before PBR lighting computation):
float lic = licTexture.sample(sampler, surface_uv).r;
float lic_strength = 0.5;  // user parameter [0, 1]
float lic_factor = mix(1.0, lic, lic_strength);
baseLinear *= lic_factor;
// Then proceed with normal PBR lighting...
```

**Strategy 4: Color-Mapped LIC (Velocity Magnitude)**

Use the LIC texture for streak direction and map velocity magnitude to color:

```metal
float lic = licTexture.sample(sampler, uv).r;
float speed = speedTexture.sample(sampler, uv).r;
float t = clamp(speed / maxSpeed, 0.0, 1.0);
float3 color = transferFunction(t);   // e.g., turbo, viridis colormap
float3 final = color * lic;            // streaks modulated by color
```

**Strategy 5: VTK BLEND Mode (LICIntensity)**

VTK's default compositing mode: blend the LIC grayscale with the scalar-colored surface using a single `LICIntensity` parameter [0, 1]:

```metal
float lic = licTexture.sample(sampler, uv).r;
float3 surfaceColor = pbrOutput.rgb;
float intensity = params.licIntensity;  // 0.0 = no LIC, 1.0 = full LIC
float3 final = mix(surfaceColor, float3(lic), intensity);
```

When `LICIntensity = 0.0`, the result is identical to standard surface rendering. This is useful for interactive toggling.

**Strategy 6: VTK MAP Mode (MapModeBias)**

An alternative VTK mode that maps the LIC value to modulate surface brightness:

```metal
float lic = licTexture.sample(sampler, uv).r;
float bias = params.mapModeBias;  // adjusts overall brightness
float3 final = surfaceColor * (lic + bias);
```

### 8.2 Recommended Compositing for VisuTwin Canvas

Given the existing shader chunk architecture (7 Metal chunks with `PC_FEATURE_*` flags), two integration paths are available:

**Path A: PC_FEATURE_SURFACE_LIC Compile-Time Flag (Recommended)**

1. Add a new feature flag: `PC_FEATURE_SURFACE_LIC`
2. Add a LIC texture binding: `texture2d<float> licTexture [[texture(7)]]` (slot 7 is unused; texture slots 0-6 and 8 are already allocated in `forward-fragment-head.metal`)
3. Inject into `forward-fragment-head.metal` (after base color computation, before PBR lighting):

```metal
#if PC_FEATURE_SURFACE_LIC
    // LIC albedo modulation: apply before PBR lighting so that
    // the LIC pattern interacts naturally with light/shadow.
    if (licTexture.get_width() > 0) {
        // Sample LIC at screen UV (not surface UV, since this is image-space LIC)
        float2 screenUV = rd.position.xy / float2(params.screenWidth, params.screenHeight);
        float lic = licTexture.sample(defaultSampler, screenUV).r;
        float licStrength = material.licStrength;  // add to MaterialData struct
        float licFactor = mix(1.0, lic, licStrength);
        baseLinear *= clamp(licFactor, 0.0, 2.0);
    }
#endif
```

**Path B: Post-Process Composite Pass (Alternative)**

Instead of modifying the forward shader, add a dedicated composite pass after the forward pass that reads the framebuffer color and the LIC texture, and writes the blended result. This avoids any changes to the existing shader chunks but requires an extra full-screen pass.

### 8.3 Preserving Specular Highlights

When compositing LIC with PBR, specular highlights should not be fully modulated by the LIC texture (they represent light reflection, not surface detail). A refined approach:

```metal
float lic = licTexture.sample(sampler, uv).r;
float licFactor = mix(1.0, lic, licStrength);

// Modulate only the diffuse component; preserve specular
float3 diffuseContrib = diffuseColor * (directDiffuse + indirectDiffuse) * licFactor;
float3 specularContrib = directSpecular + indirectSpecular;  // unmodulated
float3 litLinear = diffuseContrib + specularContrib + emissiveLinear;
```

This is implemented most naturally via Path A (injection into the forward shader before lighting), where `baseLinear` modulation automatically affects only the diffuse pathway while `F0` (specular reflectance) remains unchanged.

---

## 9. Complete Implementation Architecture for VisuTwin Canvas

### 9.1 Proposed File Structure

```
viz/
  algorithms/
    surfaceLIC.h              -- CPU-side LIC computation (for precomputation/validation)
  rendering/
    licPass.h / licPass.cpp   -- GPU LIC render pass (image-space, compute-based)
  bridge/
    licSurfaceBridge.h        -- Bridge: isosurface mesh + vector field -> LIC-ready mesh
canvas/
  engine/platform/graphics/metal/
    metalLICPass.h            -- Metal-specific LIC pass (dispatch, resource management)
    metalLICPass.cpp          --   follows MetalTaaPass/MetalComposePass pattern
  shaders/metal/
    lic-compute.metal         -- Metal compute kernel for LIC (Section 4.3)
    lic-noise.metal           -- Metal compute kernel for noise generation (Section 7.5)
    lic-contrast.metal        -- Metal compute kernel for contrast enhancement
    lic-edge-enhance.metal    -- Metal compute kernel for Enhanced LIC (Section 4.4)
    lic-vector-project.metal  -- Fragment shader for vector field projection to screen space
  shaders/metal/chunks/
    forward-fragment-head.metal  -- (modified) add licTexture binding at slot 7
    common.metal                 -- (modified) add PC_FEATURE_SURFACE_LIC guard
```

### 9.2 CPU-Side Data Flow

```cpp
// Pseudocode for the complete LIC pipeline.
// Follows the MetalTaaPass/MetalVolumeRaycastPass decomposition pattern:
// lazy resource creation, shader caching, encoder dispatch.

class MetalLICPass {
public:
    struct Params {
        int   kernelHalfLength = 30;    // L: streak length in pixels
        float stepSize         = 1.0f;  // pixels per integration step
        float minVelocity      = 1e-4f; // threshold for zero-velocity pixels
        float licStrength      = 0.6f;  // compositing strength [0, 1]
        int   kernelType       = 1;     // 0=box, 1=Hanning, 2=triangular, 3=Gaussian
        bool  enhanced         = false; // two-pass Enhanced LIC
        bool  animated         = false;
        float animationSpeed   = 1.0f;
        int   noiseTextureSize = 0;     // 0 = match screen resolution
        int   noiseGrainSize   = 1;     // pixels per noise grain
        float lowContrastFactor  = 0.0f;   // histogram stretch low saturation
        float highContrastFactor = 0.0f;   // histogram stretch high saturation
        float depthDiscontinuity = 0.02f;  // depth delta threshold
    };

    explicit MetalLICPass(MetalGraphicsDevice* device);
    ~MetalLICPass();

    // Called once or on window resize
    void resize(int width, int height);

    // Execute the complete LIC pipeline on the current command buffer.
    // vectorFieldRT: screen-space projected vectors (RG16F)
    // depthTexture:  scene depth (for masking)
    // Returns: the LIC output texture (R8Unorm) for binding as licTexture[[texture(7)]]
    Texture* execute(MTL::CommandBuffer* cmdBuf, const Params& params, float dt,
                     Texture* vectorFieldRT, Texture* depthTexture);

private:
    void ensureResources();
    void dispatchNoise(MTL::ComputeCommandEncoder* enc);
    void dispatchLIC(MTL::ComputeCommandEncoder* enc, const Params& params,
                     Texture* vectorFieldRT, Texture* depthTexture);
    void dispatchEdgeEnhance(MTL::ComputeCommandEncoder* enc);
    void dispatchContrast(MTL::ComputeCommandEncoder* enc, const Params& params);

    MetalGraphicsDevice* _device;
    MetalComputePipeline* _computePipeline;  // shared from device

    // Textures (owned)
    std::shared_ptr<Texture> _noiseTexture;
    std::shared_ptr<Texture> _licOutput;
    std::shared_ptr<Texture> _licEdgeEnhanced;  // for Enhanced LIC
    std::shared_ptr<Texture> _licEnhanced;

    // Shaders (cached in MetalComputePipeline)
    std::shared_ptr<Shader> _noiseShader;
    std::shared_ptr<Shader> _licShader;
    std::shared_ptr<Shader> _edgeShader;
    std::shared_ptr<Shader> _contrastShader;

    int _width = 0;
    int _height = 0;
    float _animationPhase = 0.0f;
    uint32_t _noiseSeed = 42;
};
```

### 9.3 Vertex Attribute Extension for Surface Vectors

The isosurface bridge (`viz/bridge/isosurfaceMeshBridge.h`) currently uses a 14-float vertex layout (56 bytes/vertex). To carry the tangent-plane-projected velocity for the vector field projection pass, extend to 17 floats:

```
attribute(0) float3  position     offset  0
attribute(1) float3  normal       offset 12
attribute(2) float2  uv0          offset 24
attribute(3) float4  tangent      offset 32
attribute(4) float2  uv1          offset 48
attribute(5) float3  surfaceVel   offset 56   <-- NEW: tangent-plane velocity
stride = 68 bytes (17 floats)
```

The vertex shader then projects the 3D surface velocity to screen space:

```metal
// In vertex shader (vector field projection pass)
float3 velWorld = (model.normalMatrix * float4(v.surfaceVelocity, 0.0)).xyz;
float4 posClip = scene.projViewMatrix * float4(v.position, 1.0);

// Project velocity to screen space using the Jacobian of the projection.
// Method: compute clip-space positions of pos and pos+vel, then difference in NDC.
float4 velClip = scene.projViewMatrix * (model.modelMatrix * float4(v.position + v.surfaceVelocity * 0.01, 1.0));
float2 posNDC = posClip.xy / posClip.w;
float2 velNDC = velClip.xy / velClip.w;
rd.screenVelocity = (velNDC - posNDC) * float2(params.width, params.height) * 0.5;
// Result is in pixels (screen space)
```

The fragment shader writes this interpolated screen-space velocity to the vector field render target.

**Alternative (simpler)**: Rather than extending the vertex format, use a separate render pass that samples the `VectorFieldTexture3D` (already created by the existing bridge) in a fragment shader, using the world-space position from the G-buffer. This avoids any changes to the vertex layout and marching cubes pipeline.

### 9.4 Alternative: Texture-Space Approach for Isosurfaces

If temporal coherence is needed (and ISLiC is insufficient), a texture-space approach using the existing UV coordinates is viable. Since marching cubes does not produce natural UVs, a simple approach is:

1. **Triplanar UV mapping**: Project each vertex to the dominant axis plane (X, Y, or Z based on the normal direction) to generate UVs. This provides a reasonable parameterization without explicit UV unwrapping.

2. **Per-triangle local LIC**: For each triangle, compute LIC in the triangle's local coordinate system and pack the results into a texture atlas. This avoids global UV parameterization issues.

---

## 10. Performance Considerations

### 10.1 Computational Complexity

| Approach | Per-pixel cost | Total cost (1080p, L=30) | GPU time (est.) |
|----------|---------------|--------------------------|-----------------|
| Basic LIC (CPU) | O(L) field evaluations | ~62M field lookups | ~500ms |
| Fragment shader LIC | O(L) texture reads | ~62M texture fetches | ~2-5ms |
| Compute shader LIC | O(L) texture reads | ~62M texture fetches | ~2-5ms |
| Enhanced LIC (2-pass) | 2*O(L) + edge pass | ~128M texture fetches | ~5-10ms |
| Fast LIC (CPU) | O(1) amortized | ~2M (but sequential) | ~50ms |
| IBFV (GPU) | O(1) per pixel | ~2M texture ops + mesh warp | ~1ms |

GPU estimates assume an Apple M1 Pro or better with ~10 TFlops compute throughput and ~200 GB/s memory bandwidth. The LIC compute kernel is bandwidth-bound (texture reads dominate), not compute-bound.

### 10.2 GPU Memory Requirements

For a 1920x1080 display:

| Buffer | Format | Size |
|--------|--------|------|
| Vector field RT | RG16F | 8.3 MB |
| Velocity magnitude | R16F | 4.1 MB |
| Noise texture | R8 | 2.1 MB (or 40KB if tiled 200x200) |
| LIC output | R8 | 2.1 MB |
| Edge-enhanced (if Enhanced LIC) | R8 | 2.1 MB |
| Contrast-enhanced | R8 | 2.1 MB |
| **Total (standard)** | | **~16.6 MB** |
| **Total (enhanced)** | | **~18.7 MB** |

This is modest; all buffers fit easily in GPU memory alongside the existing framebuffer.

### 10.3 VTK/ParaView Performance Reference [CONFIRMED from vtkSurfaceLICInterface]

VTK's production Surface LIC implementation provides these performance-relevant design choices:
- **Stage caching**: Result of each pipeline stage is cached in a texture. During interaction, stages are skipped if their parameters have not changed. This means that camera rotation alone triggers only the vector projection and LIC recomputation, not noise regeneration.
- **Default parameters**: NumberOfSteps=40 (i.e., L=40, total 81 fragments per pixel), StepSize=0.01 in normalized image space, NoiseTextureSize=200.
- **AntiAlias pass**: Optional post-LIC anti-aliasing to reduce jagged streak artifacts. Default: disabled (0 iterations).

### 10.4 Performance Optimization Strategies

1. **Half-resolution LIC**: Compute LIC at half the screen resolution and bilinear-upsample. Reduces cost by 4x with minimal visual quality loss (the LIC texture is already low-frequency by nature). On Apple GPUs, this is a significant win because texture bandwidth is the bottleneck.

2. **Temporal reuse / stage caching**: For static viewpoints, cache the LIC texture and only recompute when the camera moves (detect via view matrix delta threshold). Cache the noise texture across frames when not animating.

3. **Variable kernel length**: Use shorter kernels (L=15) for interactive exploration, longer (L=40-50) for publication-quality renders.

4. **Limit streamline steps**: Terminate early if:
   - The streamline exits the surface region (depth discontinuity)
   - The vector magnitude falls below threshold
   - The streamline position goes out of bounds

5. **Async compute**: On Metal, the LIC compute pass can overlap with vertex processing for the next frame using `MTLEvent` synchronization between the compute and render command encoders.

6. **Tiled noise texture**: Use a small tiled noise texture (200x200) instead of full-screen noise. Saves memory and noise generation time.

7. **Half-precision accumulation**: Use `half` precision for the LIC sum and weight accumulators. The LIC output is R8Unorm (8-bit), so 16-bit accumulation precision is more than sufficient.

### 10.5 Expected Frame Budget

For a 1920x1080 target with L=30, the LIC pipeline stages contribute:

| Stage | Estimated GPU Time |
|-------|-------------------|
| Noise generation | 0.1ms (compute, once until resize) |
| Vector field projection | 0.5ms (render pass, with mesh rasterization) |
| LIC compute | 2-4ms (compute, bandwidth-bound) |
| Contrast enhancement | 0.2ms (compute) |
| Composite | 0ms (integrated into forward pass) |
| **Total** | **~3-5ms** |

This fits well within a 16.7ms (60 FPS) frame budget, leaving ample time for the forward renderer, volume raycasting, and compose passes.

---

## 11. Key References

### Foundational Papers

1. **Cabral, B. & Leedom, L.C. (1993)**. "Imaging Vector Fields Using Line Integral Convolution." Proceedings of ACM SIGGRAPH'93, pp. 263-270.
   -- Original LIC algorithm. [CONFIRMED]

2. **Stalling, D. & Hege, H.-C. (1995)**. "Fast and Resolution Independent Line Integral Convolution." Proceedings of ACM SIGGRAPH'95, pp. 249-256.
   -- Fast LIC with streamline reuse and running-sum optimization. [CONFIRMED]

3. **Forssell, L.K. & Cohen, D. (1995)**. "Using Line Integral Convolution for Flow Visualization: Curvilinear Grids, Variable-Speed Animation, and Unsteady Flows." IEEE TVCG, 1(2):133-141.
   -- Extension of LIC to curvilinear grids and surfaces. [CONFIRMED]

### Surface Extensions

4. **Mao, X., Kikukawa, M., Fujita, N. & Imamiya, A. (1998)**. "Line Integral Convolution for 3D Surfaces." Visualization in Scientific Computing '98, pp. 57-69.
   -- Per-triangle local LIC on triangle meshes. [CONFIRMED]

5. **Laramee, R.S., Jobard, B. & Hauser, H. (2003)**. "Image Space Based Visualization of Unsteady Flow on Surfaces." IEEE Visualization 2003.
   -- ISA (Image Space Advection) for surface flow. [CONFIRMED]

6. **van Wijk, J.J. (2003)**. "Image Based Flow Visualization for Curved Surfaces." IEEE Visualization 2003.
   -- IBFVS: IBFV extended to curved surfaces. [CONFIRMED]

7. **Laramee, R.S., Garth, C., Schneider, J. & Hauser, H. (2006)**. "Texture-Based Flow Visualization on Isosurfaces." IEEE TVCG, 12(5):1031-1038.
   -- LIC on isosurface patches with triangular tiling. [CONFIRMED]

### Surveys and Tutorials

8. **Laramee, R.S., Hauser, H., Doleisch, H., Vrolijk, B., Post, F.H. & Weiskopf, D. (2004)**. "The State of the Art in Flow Visualization: Dense and Texture-Based Techniques." Computer Graphics Forum, 23(2):203-221.
   -- Comprehensive survey and taxonomy of texture-based flow viz. [CONFIRMED]

9. **Weiskopf, D. (2007)**. "GPU-Based Interactive Visualization Techniques." Springer.
   -- Book covering GPU acceleration of LIC and texture advection. [CONFIRMED]

### GPU Implementations

10. **Li, G.-S., Tricoche, X. & Hansen, C. (2006)**. "GPUFLIC: Interactive and Accurate Dense Visualization of Unsteady Flows." Eurographics/IEEE-VGTC Symposium on Visualization.
    -- First faithful GPU implementation of UFLIC using GLSL fragment shaders. [CONFIRMED]

11. **Weiskopf, D. & Hopf, M. (2001)**. "Hardware-Accelerated Visualization of Time-Varying 2D and 3D Vector Fields by Texture Advection via Programmable Per-Pixel Operations." GPU Gems/VMV.
    -- Early GPU acceleration of texture advection (precursor to LIC on GPU). [CONFIRMED]

12. **van Wijk, J.J. (2002)**. "Image Based Flow Visualization." ACM SIGGRAPH 2002.
    -- IBFV: iterative advection+blending, ~50fps, under 100 lines of code. [CONFIRMED]

### Recent Work

13. **Huang, J. & Pei, W. (2012)**. "Output-Coherent Image-Space LIC for Surface Flow Visualization." IEEE PacificVis.
    -- Addresses temporal coherence of image-space LIC. [CONFIRMED]

14. **Lediaev, L. et al. (2015)**. "A Screen Space GPGPU Surface LIC Algorithm for Distributed Memory Data Parallel Sort Last Rendering Infrastructures." ADASS.
    -- Parallel screen-space LIC using GPGPU. [CONFIRMED]

15. **Mohammadi, K., Agus, M., Abushaikha, A. & Schneider, J. (2025)**. "LIC-R: Line Integral Convolution Revisited." VISIGRAPP 2025 (20th Int. Joint Conference on Computer Vision, Imaging and Computer Graphics Theory and Applications).
    -- Material-derivative Eulerian reformulation; up to 10x faster than classic LIC. [CONFIRMED]

16. **Spencer, B., Laramee, R.S., Chen, G. & Zhang, E. (2009)**. "Evenly Spaced Streamlines for Surfaces Using the Flow Charts Framework." Computer Graphics Forum.
    -- Overlapping chart-based parameterization for surface flow viz. [CONFIRMED]

### Production Implementations

17. **VTK vtkSurfaceLICInterface / vtkLineIntegralConvolution2D**. Kitware, VTK 9.x (2024). Open-source GPU surface LIC used in ParaView. Image-space approach with Enhanced LIC, histogram contrast enhancement, multiple noise types, and stage caching for interactive performance.
    -- Source: https://github.com/Kitware/VTK/blob/master/Rendering/LICOpenGL2/ [CONFIRMED]

18. **Lediaev, L. & Ahrens, J.P. (2015)**. "ParaView Surface LIC Implementation." VTK/ParaView Wiki.
    -- Documents the production implementation details. [CONFIRMED]

---

## 12. Research Gaps and Open Questions

### For VisuTwin Canvas Implementation

1. **Temporal coherence without object-space approach**: Output-coherent ISLiC (Huang & Pei, 2012) is the best known approach, but it is complex. The simpler IBFV/IBFVS approach may be sufficient for the use case. A pragmatic middle ground: anchor the noise texture to surface triangles (assign each triangle a stable random UV offset) so that the noise pattern does not swim as the camera rotates.

2. **LIC on non-isosurface geometries**: The research focuses on isosurfaces and regular meshes, but CFD data may also have flow on boundary surfaces, terrain, or building facades. The image-space approach handles all surface types equally.

3. **Interaction with existing Metal shader chunks**: The 7-chunk composition system (`PC_FEATURE_*` flags) is designed for compile-time variant selection. Adding LIC as a runtime feature (texture presence check) avoids doubling shader variants. The `licTexture.get_width() > 0` guard pattern is already used for other optional textures in the codebase.

4. **Multi-GPU LIC**: For large datasets, the LIC computation could be distributed. However, at typical screen resolutions (1080p-4K), single-GPU compute is fast enough.

5. **3D LIC (volumetric)**: Extending LIC to 3D volumes (trace streamlines through 3D noise) produces "hairy" visualizations of 3D vector fields. This is expensive but could complement the existing volume rendering pipeline. Not recommended as a first step.

### General Research Gaps

6. **Automatic parameter tuning**: Kernel length, contrast enhancement, and compositing strength are all user-tunable. Automatic selection based on vector field statistics (mean velocity, spatial frequency) is under-explored. VTK exposes ~20 parameters; a sensible auto-tuning heuristic would be valuable.

7. **LIC on unstructured meshes**: Most surface LIC work assumes triangle meshes with reasonable quality. For meshes with degenerate triangles (common from marching cubes), robustness is a concern. The image-space approach sidesteps this by working in screen space.

8. **Perceptual evaluation**: Limited formal perceptual studies comparing LIC compositing strategies (multiplicative vs. overlay vs. albedo modulation) with PBR-lit surfaces. The choice is largely aesthetic.

9. **LIC-R validation**: The material-derivative approach (Mohammadi & Agus, 2025) lacks extensive validation against classic LIC for surface flows on curved geometry. The Eulerian formulation may behave differently on highly curved isosurfaces where the streamline curvature is significant.

---

## 13. Implementation Roadmap

### Phase 1: Image-Space LIC Prototype (estimated: 2-3 days)
- [x] Research complete (this document)
- [ ] Add `PC_FEATURE_SURFACE_LIC` flag to shader chunk system
- [ ] Noise texture generation (Metal compute shader, Section 7.5)
- [ ] Vector field projection pass (per-vertex tangent-plane velocity + screen-space projection in vertex shader)
- [ ] LIC compute kernel (Metal compute shader, Hanning kernel, Section 4.3)
- [ ] Basic compositing (albedo modulation in forward-fragment-head.metal)
- [ ] Integration with existing render pass pipeline (MetalLICPass following MetalTaaPass pattern)
- [ ] Test with Hurricane Isabel cloud isosurface + wind velocity

### Phase 2: Quality Improvements (estimated: 2 days)
- [ ] Contrast enhancement compute pass (histogram stretching, Section 1.5)
- [ ] Enhanced LIC mode (two-pass with Laplacian edge enhancement, Section 4.4)
- [ ] Velocity-magnitude color mapping (transfer function integration with existing presets)
- [ ] Specular-preserving compositing (modulate only diffuse, preserve F0)
- [ ] Depth discontinuity handling (Section 6.4)
- [ ] Half-resolution optimization option
- [ ] Parameter tuning UI (kernel length, strength, animation speed)

### Phase 3: Animation (estimated: 1 day)
- [ ] Phase-shifted noise for animated LIC (steady flow, Section 5.4 Method 1)
- [ ] IBFV-style temporal advection for unsteady flow (Section 5.3)
- [ ] Temporal coherence improvements (noise anchoring to surface triangles)

### Phase 4: Advanced (estimated: 3-5 days, optional)
- [ ] Texture-space LIC for view-independent results
- [ ] Triplanar UV generation for marching-cubes meshes
- [ ] OLIC directional encoding (asymmetric kernel, Section 5.1)
- [ ] Stage caching (skip recomputation when parameters unchanged)
- [ ] Tiled noise texture (200x200 VTK-style, Section 7.6)
- [ ] LIC-R implementation (Eulerian reformulation, Section 5.5)
- [ ] Integration with temporal navigation for time-varying Isabel wind data
