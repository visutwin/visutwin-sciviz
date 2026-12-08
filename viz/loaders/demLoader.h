// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// ESRI ASCII Grid (.asc) DEM loader into a Heightfield2D. Rows are flipped so row 0 is south.

#pragma once

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <spdlog/spdlog.h>

#include "../io/ioCommon.h"
#include "../types/heightfield2d.h"

namespace vis
{
    struct DemLoadResult
    {
        std::shared_ptr<Heightfield2D> heightfield;
        bool success = false;
        std::string error;
    };

    namespace detail_dem
    {
        inline bool keyEquals(const std::string& a, const std::string& b)
        {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i) {
                if (std::tolower(static_cast<unsigned char>(a[i])) !=
                    std::tolower(static_cast<unsigned char>(b[i]))) {
                    return false;
                }
            }
            return true;
        }
    }

    inline DemLoadResult loadEsriAsciiGrid(const std::string& path)
    {
        DemLoadResult result;

        spdlog::info("[DemLoader] Loading: {}", path);

        std::ifstream file(path);
        if (!file.is_open()) {
            result.error = "Cannot open file: " + path;
            spdlog::error("[DemLoader] {}", result.error);
            return result;
        }

        auto hf = std::make_shared<Heightfield2D>();

        int headersParsed = 0;
        std::string line;
        bool haveFirstRow = false;   // `line` already holds data row 0

        while (headersParsed < 6 && std::getline(file, line)) {
            std::istringstream iss(line);
            std::string key;
            iss >> key;

            // NODATA_value is optional: a line starting with a number is the first data row.
            if (!key.empty() && !std::isalpha(static_cast<unsigned char>(key[0]))) {
                haveFirstRow = true;
                break;
            }

            if (detail_dem::keyEquals(key, "ncols")) {
                iss >> hf->cols;
                ++headersParsed;
            } else if (detail_dem::keyEquals(key, "nrows")) {
                iss >> hf->rows;
                ++headersParsed;
            } else if (detail_dem::keyEquals(key, "xllcorner")) {
                iss >> hf->xllcorner;
                ++headersParsed;
            } else if (detail_dem::keyEquals(key, "yllcorner")) {
                iss >> hf->yllcorner;
                ++headersParsed;
            } else if (detail_dem::keyEquals(key, "cellsize")) {
                iss >> hf->cellsize;
                ++headersParsed;
            } else if (detail_dem::keyEquals(key, "nodata_value") ||
                       detail_dem::keyEquals(key, "NODATA_value")) {
                float nd;
                iss >> nd;
                hf->nodata = nd;
                ++headersParsed;
            }
        }

        if (headersParsed < 5) {  // NODATA_value is optional
            result.error = "Incomplete header: parsed " + std::to_string(headersParsed) + " fields";
            spdlog::error("[DemLoader] {}", result.error);
            return result;
        }

        if (hf->cols <= 0 || hf->rows <= 0) {
            result.error = "Invalid dimensions: " + std::to_string(hf->cols) + "x" + std::to_string(hf->rows);
            spdlog::error("[DemLoader] {}", result.error);
            return result;
        }

        spdlog::info("[DemLoader] Header: {}x{}, origin=({:.2f}, {:.2f}), cellsize={:.2f}, nodata={}",
            hf->cols, hf->rows, hf->xllcorner, hf->yllcorner, hf->cellsize, hf->nodata);


        // Checked before allocating: a cell takes a digit and a separator of the file.
        std::error_code sizeError;
        const auto fileSize = std::filesystem::file_size(path, sizeError);
        const auto cells = io::product(hf->cols, hf->rows, 1, size_t{1} << 31);
        if (sizeError || !cells || *cells > (fileSize + 1) / 2) {
            result.error = "The file is too short for " + std::to_string(hf->cols) + "x" + std::to_string(hf->rows) + " cells";
            spdlog::error("[DemLoader] {}", result.error);
            return result;
        }
        const size_t totalCells = *cells;
        hf->data.resize(totalCells);

        // ASC stores rows north to south.
        for (int fileRow = 0; fileRow < hf->rows; ++fileRow) {
            const int dataRow = hf->rows - 1 - fileRow;

            if (!(fileRow == 0 && haveFirstRow) && !std::getline(file, line)) {
                result.error = "Unexpected EOF at row " + std::to_string(fileRow);
                spdlog::error("[DemLoader] {}", result.error);
                return result;
            }

            std::istringstream rowStream(line);
            for (int col = 0; col < hf->cols; ++col) {
                float value;
                if (!(rowStream >> value)) {
                    result.error = "Parse error at row " + std::to_string(fileRow) +
                                   ", col " + std::to_string(col);
                    spdlog::error("[DemLoader] {}", result.error);
                    return result;
                }
                hf->at(col, dataRow) = value;
            }
        }


        const auto [minElev, maxElev] = hf->elevationRange();
        const double extX = hf->extentX();
        const double extY = hf->extentY();

        spdlog::info("[DemLoader] Loaded: {}x{} cells, elevation [{:.1f}, {:.1f}] m",
            hf->cols, hf->rows, minElev, maxElev);
        spdlog::info("[DemLoader] Extent: {:.1f} x {:.1f} m ({:.2f} MB)",
            extX, extY,
            static_cast<double>(totalCells * sizeof(float)) / (1024.0 * 1024.0));

        hf->version = 1;
        result.heightfield = std::move(hf);
        result.success = true;
        return result;
    }

}  // namespace vis
