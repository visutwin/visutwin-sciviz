//
// ESRI ASCII Grid (.asc) DEM loader.
//
// Parses the standard ESRI ASCII raster format used by LISFLOOD-FP, QGIS,
// and most GIS tools.  Produces a Heightfield2D with row 0 = southern-most
// (the ASC file stores rows north-to-south, so they are flipped on load).
//
// Header format (6 lines, case-insensitive keys):
//   ncols        3399
//   nrows        1079
//   xllcorner    536800.08
//   yllcorner    295798.12
//   cellsize     2.0
//   NODATA_value 0
//
// Data: nrows lines of ncols space-separated float values, north to south.
//

#pragma once

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <spdlog/spdlog.h>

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
        /// Case-insensitive key comparison.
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

    /// Load an ESRI ASCII Grid file into a Heightfield2D.
    ///
    /// The file is parsed line-by-line: 6 header lines followed by nrows lines
    /// of ncols space-separated values.  Rows are flipped so row 0 = south.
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

        // ── Parse header (6 key-value lines) ─────────────────────────
        int headersParsed = 0;
        std::string line;

        while (headersParsed < 6 && std::getline(file, line)) {
            std::istringstream iss(line);
            std::string key;
            iss >> key;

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

        // ── Read elevation data ──────────────────────────────────────

        const size_t totalCells = static_cast<size_t>(hf->cols) * static_cast<size_t>(hf->rows);
        hf->data.resize(totalCells);

        // ASC stores rows from north (top) to south (bottom).
        // We read into reversed row order so row 0 = south.
        for (int fileRow = 0; fileRow < hf->rows; ++fileRow) {
            const int dataRow = hf->rows - 1 - fileRow;  // flip: north row → last data row

            if (!std::getline(file, line)) {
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

        // ── Statistics ───────────────────────────────────────────────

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
