// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Volume3D::version names a volume's contents for the caches built from it (the GPU volume
// texture, an extracted surface), which compare nothing else. So no two volumes may share
// one: a counter per volume that every producer bumps from 0 to 1 hands the second volume
// the first one's cached texture. The versions come from one process-wide counter
// (Volume3D::touch), 0 meaning a volume never stamped. The loaders, the temporal blends and
// the in-situ decoder stamp the same way; they need files, a cache thread or a message, so
// only the generators are run here (the decoder is covered by snapshotSerializationTests).

#include <iostream>
#include <memory>
#include <set>
#include <vector>

#include "support/check.h"
#include "viz/generators/volumeGenerators3d.h"
#include "viz/volume.h"

using namespace vis;
using namespace vis::test;
using namespace vis::volumeGenerators3d;

int main()
{
    std::cout << std::unitbuf;

    std::cout << "stamping\n";
    {
        Volume3D v;
        check(v.version == 0, "a volume starts unstamped (version 0)");
        v.resize({4, 4, 4});
        const auto first = v.version;
        check(first != 0, "resize stamps it");
        v.touch();
        check(v.version != 0 && v.version != first, "touch gives it a new version");
        Volume3D w;
        w.resize({4, 4, 4});
        check(w.version != v.version && w.version != first, "another volume never gets one it had");
    }

    std::cout << "\nproducers\n";
    {
        const Domain3D domain{{0, 0, 0}, {1, 1, 1}};
        const Vec3i dims{8, 8, 8};
        std::vector<std::shared_ptr<Volume3D>> volumes{
            makeGaussianPlume(dims, domain, 0.0f), makeGaussianPlume(dims, domain, 1.0f),
            makeMetaballs(dims, domain), makeTangle(dims, domain), makeNucleon(dims, domain),
            makeCloudLayer(dims, domain)};

        std::set<uint64_t> versions;
        bool stamped = true;
        for (const auto& v : volumes) {
            stamped = stamped && v && v->version != 0;
            if (v) versions.insert(v->version);
        }
        check(stamped, "every generator stamps what it makes");
        check(versions.size() == volumes.size(), "and no two of them share a version");
    }

    return finish("volume-version");
}
