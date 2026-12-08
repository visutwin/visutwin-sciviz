// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Data far from zero: a box keeps where it is in doubles (Domain3D::origin) and its own
// coordinates near zero, through the files, the terrain, the data set and the in-situ wire.

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>

#include "support/check.h"
#include "viz/algorithms/floodVolumeGenerator.h"
#include "viz/algorithms/terrainMeshGenerator.h"
#include "viz/insitu/snapshotSerialization.h"
#include "viz/io/volumeFiles.h"
#include "viz/io/vtkLegacy.h"
#include "viz/io/vtkXml.h"
#include "viz/types/dataSet.h"

using namespace vis;
using namespace vis::test;
using namespace vis::io;

namespace
{
    // A grid in a map projection: metres in the millions, cells of 2.
    const Vec3d kCorner{536800.0804, 6295798.1206, 12.5};

    std::shared_ptr<Volume3D> farVolume()
    {
        auto v = std::make_shared<Volume3D>();
        v->resize({4, 3, 2});
        v->domain = {{0.0f, 0.0f, 0.0f}, {6.0f, 4.0f, 2.0f}};
        v->domain.origin = kCorner;
        for (size_t i = 0; i < v->data.size(); ++i) v->data[i] = static_cast<float>(i);
        v->touch();
        return v;
    }

    bool sameBox(const Domain3D& d, const Vec3d& origin, const Vec3f& max)
    {
        bool same = true;
        for (size_t a = 0; a < 3; ++a) {
            same &= d.origin[a] == origin[a] && d.min[a] == 0.0f && near(d.max[a], max[a], 1e-5f);
        }
        return same;
    }
}

int main()
{
    std::cout << "a box about an origin\n";
    {
        Domain3D box{{1.0f, 2.0f, 3.0f}, {2.0f, 4.0f, 6.0f}};
        check(box.origin == Vec3d{0.0, 0.0, 0.0} && box.globalMin()[1] == 2.0, "a plain box has its origin at zero");
        box.origin = kCorner;
        const Vec3d corner = box.globalMax();
        check(corner[0] == kCorner[0] + 2.0 && corner[1] == kCorner[1] + 4.0, "a point of the data is the origin plus its place in the box");
        const Vec3f back = box.toLocal({kCorner[0] + 1.25, kCorner[1] + 3.5, kCorner[2] + 4.0});
        check(back[0] == 1.25f && back[1] == 3.5f && back[2] == 4.0f, "and comes back exactly, where a float of it would not");
        const Domain3D moved = box.rebased({kCorner[0] - 10.0, kCorner[1], kCorner[2]});
        check(moved.min[0] == 11.0f && moved.max[0] == 12.0f && moved.min[1] == 2.0f && moved.globalMin() == box.globalMin(),
            "about another origin it is the same box");

        const Domain3D plain = gridDomain({-1.0, 0.0, 10.0}, {0.5, 0.5, 0.5}, {5, 5, 5});
        check(plain.origin == Vec3d{0.0, 0.0, 0.0} && plain.min[0] == -1.0f && plain.max[0] == 1.0f && plain.min[2] == 10.0f,
            "a grid near zero is a plain box, as before");
        const Domain3D far = gridDomain(kCorner, {2.0, 2.0, 1.0}, {4, 3, 2});
        check(sameBox(far, kCorner, {6.0f, 4.0f, 1.0f}), "a grid far from zero starts at zero, its first sample the origin");
        const Domain3D fine = gridDomain({100.0, 0.0, 0.0}, {0.001, 0.001, 0.001}, {3, 3, 3});
        check(fine.origin[0] == 100.0 && fine.min[0] == 0.0f, "so does a fine grid a little way off: what counts is the step");
    }

    std::cout << "\nthrough the files\n";
    {
        const auto dir = std::filesystem::temp_directory_path() / ("visutwin-viz-origin-" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(dir);
        const auto v = farVolume();
        const Vec3f size{6.0f, 4.0f, 2.0f};
        std::string error;

        const std::string vti = (dir / "far.vti").string();
        const bool wroteVti = writeVti(vti, *v, true, {}, &error);
        const auto readVti = readVtkXml(vti);
        check(wroteVti && readVti && readVti.value->volume && sameBox(readVti.value->volume->domain, kCorner, size) &&
                  readVti.value->volume->data == v->data,
            "a .vti written from a far box reads back with the same origin, to the last digit");

        const std::string vtk = (dir / "far.vtk").string();
        const bool wroteVtk = writeVtk(vtk, *v, true, {}, &error);
        const auto readLegacy = readVtk(vtk);
        check(wroteVtk && readLegacy && readLegacy.value->volume && sameBox(readLegacy.value->volume->domain, kCorner, size),
            "a legacy .vtk too");

        const std::string nrrd = (dir / "far.nrrd").string();
        const bool wroteNrrd = writeNrrd(nrrd, *v, &error);
        const auto readBack = readNrrd(nrrd);
        check(wroteNrrd && readBack && sameBox(readBack.value->domain, kCorner, size), "and a .nrrd");

        // A box near zero is written and read as it always was.
        auto nearby = farVolume();
        nearby->domain = {{-1.0f, 0.5f, 2.0f}, {5.0f, 4.5f, 4.0f}};
        const std::string plain = (dir / "near.vti").string();
        const bool wrotePlain = writeVti(plain, *nearby, false, {}, &error);
        const auto readPlain = readVtkXml(plain);
        check(wrotePlain && readPlain && readPlain.value->volume && readPlain.value->volume->domain.origin == Vec3d{0.0, 0.0, 0.0} &&
                  readPlain.value->volume->domain.min[0] == -1.0f && near(readPlain.value->volume->domain.max[1], 4.5f, 1e-6f),
            "a box near zero keeps its coordinates and a zero origin");
        std::filesystem::remove_all(dir);
    }

    std::cout << "\na terrain in map coordinates\n";
    {
        Heightfield2D hf;
        hf.cols = 5;
        hf.rows = 4;
        hf.xllcorner = kCorner[0];
        hf.yllcorner = kCorner[1];
        hf.cellsize = 0.25;     // finer than a float can tell apart at six million
        hf.data.assign(20, 3.0f);
        TerrainMeshParams params;
        params.generateSkirt = false;
        const TerrainMesh mesh = generateTerrainMesh(hf, params);
        bool exact = mesh.vertices.size() == 20;
        for (int row = 0; exact && row < 4; ++row) {
            for (int col = 0; col < 5; ++col) {
                const Vec3f& p = mesh.vertices[static_cast<size_t>(row * 5 + col)].position;
                exact &= p[0] == 0.25f * float(col) && p[1] == 0.25f * float(row);
            }
        }
        check(exact && mesh.origin[0] == kCorner[0] && mesh.origin[1] == kCorner[1],
            "the vertices are about the corner, each cell apart exactly; the corner is the mesh's origin");
        check(static_cast<float>(kCorner[1] + 0.1) == static_cast<float>(kCorner[1]), "(a float of the map coordinate cannot tell a tenth of a metre)");

        FloodVolumeParams flood;
        flood.waterLevel = 4.0f;
        flood.downsampleFactor = 1;
        const auto volume = generateFloodVolume(hf, flood);
        check(volume && volume->domain.origin[0] == kCorner[0] && volume->domain.origin[1] == kCorner[1] && volume->domain.min[0] == 0.0f &&
                  near(volume->domain.max[0], 1.0f, 1e-6f) && near(volume->domain.max[1], 0.75f, 1e-6f),
            "the flood volume's box is about the same corner");
    }

    std::cout << "\ngrids of points far from zero\n";
    {
        const auto dir = std::filesystem::temp_directory_path() / ("visutwin-viz-origin-grids-" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(dir);

        // One tetrahedron with sides of 0.25 m, where a float's spacing is 0.5 m.
        const double points[12] = {kCorner[0], kCorner[1], kCorner[2], kCorner[0] + 0.25, kCorner[1], kCorner[2],
            kCorner[0], kCorner[1] + 0.25, kCorner[2], kCorner[0], kCorner[1], kCorner[2] + 0.25};
        std::vector<Vec3f> local;
        const Vec3d origin = localPoints(points, local);
        check(origin == kCorner && local[1] == Vec3f{0.25f, 0.0f, 0.0f} && local[2] == Vec3f{0.0f, 0.25f, 0.0f},
            "points in doubles become floats about their low corner");
        const double close[6] = {0.0, 0.0, 0.0, 1.0, 2.0, 3.0};
        check(localPoints(close, local) == Vec3d{} && local[1] == Vec3f{1.0f, 2.0f, 3.0f}, "points near zero stay as they are");

        const auto legacy = (dir / "tet.vtk").string();
        {
            std::ofstream out(legacy);
            out.precision(17);
            out << "# vtk DataFile Version 3.0\nfar\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 4 double\n";
            for (const double p : points) out << p << ' ';
            out << "\nCELLS 1 5\n4 0 1 2 3\nCELL_TYPES 1\n10\nPOINT_DATA 4\nSCALARS s float 1\nLOOKUP_TABLE default\n0 1 2 3\n";
        }
        const auto read = readVtk(legacy);
        const auto grid = read ? read.value->unstructuredScalars : nullptr;
        check(grid && grid->domain.origin == kCorner && grid->positions[1] == Vec3f{0.25f, 0.0f, 0.0f} &&
                  grid->domain.min == Vec3f{0.0f, 0.0f, 0.0f} && grid->domain.max == Vec3f{0.25f, 0.25f, 0.25f} &&
                  near(grid->sampleTrilinear({0.125f, 0.0f, 0.0f}), 0.5f, 1e-5f),
            "an unstructured grid read from a file keeps its points apart and its place in doubles");

        const auto again = (dir / "again.vtk").string();
        for (const bool binary : {false, true}) {
            const auto back = grid && writeVtk(again, *grid, binary) ? readVtk(again) : Result<VtkData>{};
            const auto g = back ? back.value->unstructuredScalars : nullptr;
            check(g && g->domain.origin == kCorner && g->positions == grid->positions,
                binary ? "written binary and read back, the same" : "written as text and read back, the same");
        }

        const auto xml = (dir / "tet.vtu").string();
        {
            std::ofstream out(xml);
            out.precision(17);
            out << "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n"
                   "<UnstructuredGrid><Piece NumberOfPoints=\"4\" NumberOfCells=\"1\">\n"
                   "<PointData Scalars=\"s\"><DataArray type=\"Float32\" Name=\"s\" format=\"ascii\">0 1 2 3</DataArray></PointData>\n"
                   "<Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">";
            for (const double p : points) out << p << ' ';
            out << "</DataArray></Points>\n<Cells>"
                   "<DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">0 1 2 3</DataArray>"
                   "<DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">4</DataArray>"
                   "<DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">10</DataArray>"
                   "</Cells>\n</Piece></UnstructuredGrid></VTKFile>\n";
        }
        const auto readXml = readVtkXml(xml);
        const auto xmlGrid = readXml ? readXml.value->unstructuredScalars : nullptr;
        check(xmlGrid && xmlGrid->domain.origin == kCorner && xmlGrid->positions[3] == Vec3f{0.0f, 0.0f, 0.25f},
            "and so does one from a .vtu");

        const auto axes = (dir / "axes.vtk").string();
        {
            std::ofstream out(axes);
            out.precision(17);
            out << "# vtk DataFile Version 3.0\nfar\nASCII\nDATASET RECTILINEAR_GRID\nDIMENSIONS 2 2 2\n"
                << "X_COORDINATES 2 double\n" << kCorner[0] << ' ' << kCorner[0] + 0.25 << "\n"
                << "Y_COORDINATES 2 double\n" << kCorner[1] << ' ' << kCorner[1] + 0.75 << "\n"
                << "Z_COORDINATES 2 double\n" << kCorner[2] << ' ' << kCorner[2] + 1.0 << "\n"
                << "POINT_DATA 8\nSCALARS s float 1\nLOOKUP_TABLE default\n0 1 2 3 4 5 6 7\n";
        }
        const auto readAxes = readVtk(axes);
        const auto rect = readAxes ? readAxes.value->rectilinearScalars : nullptr;
        check(rect && rect->domain.origin == kCorner && rect->xCoords[1] == 0.25f && rect->yCoords[1] == 0.75f &&
                  rect->domain.max == Vec3f{0.25f, 0.75f, 1.0f},
            "a rectilinear grid's axes likewise");
        std::filesystem::remove_all(dir);

        Heightfield2D hf;
        hf.cols = 3;
        hf.rows = 2;
        hf.cellsize = 2.0;
        hf.xllcorner = kCorner[0];
        hf.yllcorner = kCorner[1];
        hf.data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        const Domain3D ground = hf.domain3D(0.0f);
        check(ground.origin == Vec3d{kCorner[0], kCorner[1], 0.0} && ground.min[0] == 0.0f && ground.min[2] == 1.0f &&
                  near(ground.max[0], static_cast<float>(hf.extentX()), 1e-5f),
            "a heightfield's box starts at zero with the corner as its origin");
    }

    std::cout << "\ntogether and over the wire\n";
    {
        const auto a = farVolume();
        auto b = farVolume();
        b->domain.origin = {kCorner[0] + 100.0, kCorner[1] - 50.0, kCorner[2]};
        DataSet set;
        set.set("a", DataSet::Scalar(a));
        set.set("b", DataSet::Scalar(b));
        const Domain3D box = set.bounds();
        check(box.origin == kCorner && box.min[0] == 0.0f && box.max[0] == 106.0f && box.min[1] == -50.0f && box.max[1] == 4.0f,
            "a data set's box takes the first array's origin and holds arrays about another");

        InSituDataStore::Snapshot snap;
        snap.time = 1.0;
        snap.step = 3;
        snap.volumes["a"] = farVolume();
        auto field = std::make_shared<VectorField3D>();
        field->domain = a->domain;
        field->resize({2, 2, 2});
        field->touch();
        snap.fields["f"] = field;
        const auto restored = deserializeSnapshot(serializeSnapshot(snap));
        check(restored && restored->volumes.count("a") && restored->volumes.at("a")->domain.origin == kCorner &&
                  restored->fields.count("f") && restored->fields.at("f")->domain.origin == kCorner &&
                  restored->volumes.at("a")->domain.max[0] == 6.0f,
            "a snapshot sent between processes keeps the origins");
    }

    return finish("origin");
}
