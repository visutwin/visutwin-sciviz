// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// The GPU slice's uniforms (viz/rendering/sliceShader.h): the quad lies in the plane and reaches
// every corner of the box from any point in it; the window and the contours are as given.

#include <cmath>
#include <iostream>

#include "support/check.h"
#include "viz/rendering/sliceShader.h"

using namespace vis;
using namespace vis::test;

namespace
{
    Vec3f vec(const float* a) { return {a[0], a[1], a[2]}; }
    float dot3(const Vec3f& a, const Vec3f& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

    /// The quad (corners at +-0.5 of each axis) holds the projection of every box corner.
    bool covers(const SliceShaderData& d, const Domain3D& box)
    {
        const Vec3f u = vec(d.axisU), v = vec(d.axisV);
        for (int corner = 0; corner < 8; ++corner) {
            Vec3f p;
            for (size_t a = 0; a < 3; ++a) {
                p[a] = ((corner >> a) & 1 ? box.max[a] : box.min[a]) - d.center[a];
            }
            if (std::abs(dot3(u, p) / dot3(u, u)) > 0.5f || std::abs(dot3(v, p) / dot3(v, v)) > 0.5f) {
                return false;
            }
        }
        return true;
    }
}

int main()
{
    SliceShaderParams p;
    p.domain = Domain3D{{-1.0f, -2.0f, 10.0f}, {1.0f, 2.0f, 13.0f}};
    p.dims = {8, 16, 1};
    p.windowMin = -2.0f;
    p.windowMax = 2.0f;
    p.contours = 5;
    p.contourWidth = 0.01f;
    p.opacity = 3.0f;

    const Vec3f normals[] = {{0, 0, 1}, {0, 0, -5}, {1, 0, 0}, {0, 2, 0}, {1, 1, 1}, {1, 0, -1}, {1.0e-4f, 1, 1.0e-4f}, {-3, 2, 0.5f}};
    const Vec3f positions[] = {{0.5f, 0.5f, 0.5f}, {0, 0, 0}, {1, 1, 1}, {0.75f, 0.1f, 1.0f}};
    bool inPlane = true, square = true, reaches = true, centred = true;
    for (const Vec3f& n : normals) {
        for (const Vec3f& at : positions) {
            p.normal = n;
            p.position = at;
            const SliceShaderData d = sliceShaderData(p);
            const Vec3f u = vec(d.axisU), v = vec(d.axisV);
            const float nLength = vecmath::length(n), uLength = vecmath::length(u), vLength = vecmath::length(v);
            inPlane &= std::abs(dot3(u, n)) < 1e-4f * uLength * nLength && std::abs(dot3(v, n)) < 1e-4f * vLength * nLength;
            square &= near(uLength, vLength, 1e-3f) && std::abs(dot3(u, v)) < 1e-4f * uLength * vLength;
            reaches &= covers(d, p.domain);
            for (size_t a = 0; a < 3; ++a) {
                centred &= near(d.center[a], p.domain.min[a] + at[a] * (p.domain.max[a] - p.domain.min[a]), 1e-5f);
            }
        }
    }
    check(inPlane, "the quad's sides lie in the plane, whatever the normal");
    check(square, "at right angles and of one length");
    check(reaches, "from any point of the box the quad reaches every corner");
    check(centred, "centred on the plane's point");

    p.normal = {3, 0, 0};
    p.position = {0.75f, 0.5f, 0.5f};
    Domain3D cut = sliceBounds(p);
    check(near(cut.min[0], 0.5f, 1e-5f) && near(cut.max[0], 0.5f, 1e-5f) && cut.min[1] == -2.0f && cut.max[1] == 2.0f &&
              cut.min[2] == 10.0f && cut.max[2] == 13.0f,
        "the bounds of a plane across x: flat in x, the box's face in y and z");
    p.normal = {1, 0, -1};
    p.position = {0.5f, 0.5f, 0.5f};
    cut = sliceBounds(p);
    check(near(cut.min[0], -1.0f, 1e-5f) && near(cut.max[0], 1.0f, 1e-5f) && near(cut.min[2], 10.5f, 1e-4f) && near(cut.max[2], 12.5f, 1e-4f),
        "of an oblique plane: only as far as it cuts the box");
    p.normal = {1, 1, 1};
    p.position = {0, 0, 0};
    cut = sliceBounds(p);
    check(cut.min == p.domain.min && cut.max == p.domain.min, "of a plane touching a corner: that corner");

    p.normal = {0, 0, 1};
    p.position = {0.5f, 0.5f, 0.5f};
    const SliceShaderData d = sliceShaderData(p);
    check(d.boxMin[3] == -2.0f && near(d.boxMax[3], 0.25f, 1e-7f) && d.dims[3] == 5.0f, "the window and the contour levels are passed on");
    check(d.dims[0] == 8.0f && d.dims[1] == 16.0f && d.dims[2] == 2.0f, "an axis of one sample is given two, as the texture lookup needs");
    check(near(d.contour[3], 0.04f, 1e-6f), "the contour width is a fraction of the box's longest side");
    check(d.look[0] == 1.0f, "opacity is clamped to 1");
    p.windowMax = p.windowMin;
    const SliceShaderData flat = sliceShaderData(p);
    check(flat.dims[3] == 0.0f && std::isfinite(flat.boxMax[3]), "a window of no width: no contours, nothing infinite");
    check(flat.licOrigin[3] == 0.0f, "no LIC image unless asked for");

    // The LIC image lies over the box's cut: here the box's face, its corner at the origin.
    SliceShaderParams lic;
    lic.domain = {{0.0f, 0.0f, 0.0f}, {2.0f, 4.0f, 1.0f}};
    lic.normal = {0, 0, 1};
    lic.licStrength = 0.5f;
    const SliceLicFrame frame = sliceLicFrame(lic);
    const SliceShaderData ld = sliceShaderData(lic);
    check(near(frame.width, 2.0f, 1e-6f) && near(frame.height, 4.0f, 1e-6f) && near(frame.origin[2], 0.5f, 1e-6f) &&
              near(frame.origin[0], 0.0f, 1e-6f) && near(frame.origin[1], 0.0f, 1e-6f),
        "a plane across z: the image covers the box's x and y");
    check(ld.licOrigin[3] == 0.5f && near(ld.licU[0], 0.5f, 1e-6f) && near(ld.licV[1], 0.25f, 1e-6f),
        "the shader gets its strength and axes over its size");
    const Vec3f far = frame.at(1.0f, 1.0f);
    check(near(far[0], 2.0f, 1e-6f) && near(far[1], 4.0f, 1e-6f), "the image's far corner is the box's");
    lic.normal = {1, 1, 0};
    const SliceLicFrame oblique = sliceLicFrame(lic);
    bool covered = true;
    for (int i = 0; i < 8; ++i) {
        // Every corner of the box projects into the image, so every point of the cut does.
        const Vec3f c{i & 1 ? 2.0f : 0.0f, i & 2 ? 4.0f : 0.0f, i & 4 ? 1.0f : 0.0f};
        const Vec3f d{c[0] - oblique.origin[0], c[1] - oblique.origin[1], c[2] - oblique.origin[2]};
        const float u = (d[0] * oblique.u[0] + d[1] * oblique.u[1] + d[2] * oblique.u[2]) / oblique.width;
        const float v = (d[0] * oblique.v[0] + d[1] * oblique.v[1] + d[2] * oblique.v[2]) / oblique.height;
        covered = covered && u >= -1e-5f && u <= 1.0f + 1e-5f && v >= -1e-5f && v <= 1.0f + 1e-5f;
    }
    check(covered, "an oblique plane: the box projects inside its image");

    // An image in the volume's place lies as a LIC image does, with or without one.
    lic.licStrength = 0.0f;
    lic.nextImage = {7, 9};
    const SliceShaderData id = sliceShaderData(lic);
    check(id.image[0] == 0.0f && id.image[2] == 7.0f && id.image[3] == 9.0f && id.licOrigin[3] == 0.0f &&
              near(id.licU[0] * oblique.width, oblique.u[0], 1e-6f) && near(id.licOrigin[0], oblique.origin[0], 1e-6f),
        "an image in the volume's place: its size and frame, and no streaks");

    return finish("slice-shader");
}
