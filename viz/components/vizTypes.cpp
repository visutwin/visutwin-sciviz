// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
#include "vizTypes.h"

#include <mutex>

#include "framework/components/componentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/components/script/scriptComponent.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "framework/properties/propertyTable.h"
#include "framework/script/scriptRegistry.h"

#include "framework/components/screen/screenComponent.h"

#include "scene/meshInstance.h"

#include "colorLegend.h"
#include "coloredMesh.h"
#include "isosurface.h"
#include "particles.h"
#include "pathlines.h"
#include "streaklines.h"
#include "glyphs.h"
#include "probe.h"
#include "timeSeriesSource.h"
#include "dataSetSource.h"
#include "derivedField.h"
#include "originPlacement.h"
#include "hyperstreamlines.h"
#include "slice.h"
#include "streamSurface.h"
#include "unstructuredGrid.h"
#include "streamlines.h"
#include "volumeAxes.h"
#include "volumeRender.h"
#include "../data/transferFunctionPresets.h"
#include "../report.h"

#include "spdlog/spdlog.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        /// The script of type S on the entity's script component, parked or not; or null.
        template <class S>
        S* storedScriptOf(Entity& entity)
        {
            auto* scripts = entity.script();
            return scripts ? dynamic_cast<S*>(scripts->get(S::scriptName())) : nullptr;
        }

        /// The viz script of type S on the entity, or null (a parked one counts as removed).
        template <class S>
        S* scriptOf(Entity& entity)
        {
            S* script = storedScriptOf<S>(entity);
            return script && !script->parked() ? script : nullptr;
        }

        Isosurface* isosurfaceOf(Entity& entity) { return scriptOf<Isosurface>(entity); }

        /// Shows or hides the instances `script` drew, by its material.
        template <class S>
        void setDrawnVisible(Entity& entity, const S& script, const bool visible)
        {
            if constexpr (requires { script.drawnMaterial(); }) {
                if (auto* render = entity.findComponent<RenderComponent>()) {
                    for (MeshInstance* instance : render->meshInstances()) {
                        bool drawn = instance && instance->material() == script.drawnMaterial();
                        if constexpr (requires { script.casterMaterials(); }) {
                            for (const Material* caster : script.casterMaterials()) drawn = drawn || (instance && instance->material() == caster);
                        }
                        if (drawn) {
                            instance->setVisible(visible);
                        }
                    }
                }
            }
        }

        /// Gives the entity the script S, as a component by name.
        template <class S>
        bool addScript(Entity& entity)
        {
            if (S* existing = storedScriptOf<S>(entity)) {
                // Parked by a removal beside sibling scripts: bring it back, settings as they were.
                if (existing->parked()) {
                    existing->setParked(false);
                    existing->setEnabled(true);
                    setDrawnVisible(entity, *existing, true);
                }
                return true;
            }
            // Register in this engine's registry, not the process-wide ScriptFactories static: a
            // library hiding its inline symbols would fill a copy the engine never reads.
            Engine* engine = entity.findEngine();
            if (!engine || !engine->scripts()) {
                return false;
            }
            if (!engine->scripts()->has(S::scriptName())) {
                engine->scripts()->registerType<S>();
            }
            if (!entity.script() && !entity.addComponent<ScriptComponent>()) {
                return false;
            }
            return entity.script()->create<S>() != nullptr;
        }

        /// With sibling scripts on the script component, parks the script (parkable.h) instead
        /// of removing the component. True when parked.
        template <class S>
        bool parkBesideSiblings(Entity& entity, S& script)
        {
            if (entity.script()->scriptCount() <= 1) {
                return false;
            }
            script.setEnabled(false);
            script.setParked(true);
            return true;
        }

        /// Removes the script S and what it drew; the render component too when S added it and
        /// nothing else draws there. Sibling scripts and their mesh instances stay.
        template <class S>
        bool removeScript(Entity& entity)
        {
            S* script = scriptOf<S>(entity);
            if (!script) {
                return false;
            }
            if (parkBesideSiblings(entity, *script)) {
                setDrawnVisible(entity, *script, false);
                return true;
            }
            const bool ownsRender = script->ownsRenderComponent();
            auto* render = entity.findComponent<RenderComponent>();
            if (render) {
                detail_components::removeDrawn(*render, script->drawnMaterial());
                if constexpr (requires { script->casterMaterials(); }) {
                    for (const Material* caster : script->casterMaterials()) detail_components::removeDrawn(*render, caster);
                }
            }
            if (!entity.removeComponent<ScriptComponent>()) {
                return false;
            }
            if (ownsRender && render && render->meshInstances().empty()) {
                entity.removeComponent<RenderComponent>();
            }
            return true;
        }

        void registerIsosurface(PropertyRegistry& registry)
        {
            auto type = registry.registerType<Isosurface>("isosurface",
                "The surface where a scalar volume crosses the isovalue, drawn by the entity's render "
                "component (added when the entity has none). A script on the entity's script "
                "component; removing it removes that component, and the render component if it "
                "added it. The volume is set from C++ (Isosurface::setVolume) or uploaded through "
                "the C API.",
                [](Entity& entity) { return isosurfaceOf(entity); });
            type.component(addScript<Isosurface>, removeScript<Isosurface>);

            type.property("enabled", [](const Isosurface& s) { return s.enabled(); },
                    [](Isosurface& s, const bool value) { s.setEnabled(value); })
                .property("isovalue", &Isosurface::isovalue, &Isosurface::setIsovalue)
                    .describe("The value the surface is drawn at, in the volume's units "
                              "(valueMin to valueMax).")
                .property("algorithm", &Isosurface::algorithm, &Isosurface::setAlgorithm)
                    .options({{static_cast<int>(Isosurface::Algorithm::MarchingCubes), "marchingCubes"},
                        {static_cast<int>(Isosurface::Algorithm::FlyingEdges), "flyingEdges"}})
                    .describe("How the surface is extracted; flying edges is faster on large volumes.")
                .property("flipNormals", &Isosurface::flipNormals, &Isosurface::setFlipNormals)
                    .describe("The surface faces toward higher values instead of lower ones (by "
                              "default it faces out of where the field is high, as for a density).")
                .property("clipMin", &Isosurface::clipMin, &Isosurface::setClipMin)
                    .describe("The kept part's low corner, as fractions (0 to 1) of the volume's box.")
                .property("clipMax", &Isosurface::clipMax, &Isosurface::setClipMax)
                    .describe("Its high corner: triangles outside the two are dropped.")
                .property("largestRegions", &Isosurface::largestRegions, &Isosurface::setLargestRegions)
                    .range(0.0f, 64.0f, 1.0f)
                    .describe("Keeps this many of the surface's connected pieces, the largest by area; 0 keeps "
                              "them all. 1 takes a noisy field's specks off its one real surface.")
                .property("smoothing", &Isosurface::smoothing, &Isosurface::setSmoothing)
                    .range(0.0f, 100.0f, 1.0f)
                    .describe("Smoothing passes over the surface (they do not shrink it); 0 for none.")
                .property("reduction", &Isosurface::reduction, &Isosurface::setReduction)
                    .range(0.0f, 0.99f, 0.01f)
                    .describe("The share of the triangles taken away by decimation, the shape kept; 0 for none.")
                .property("color", &Isosurface::color, &Isosurface::setColor)
                    .describe("The surface colour (sRGB).")
                .property("opacity", &Isosurface::opacity, &Isosurface::setOpacity)
                    .range(0.0f, 1.0f, 0.01f)
                    .describe("Below 1 the surface blends over what is behind it.")
                .property("gloss", &Isosurface::gloss, &Isosurface::setGloss)
                    .range(0.0f, 1.0f, 0.01f)
                .property("metalness", &Isosurface::metalness, &Isosurface::setMetalness)
                    .range(0.0f, 1.0f, 0.01f)
                .property("twoSided", &Isosurface::twoSided, &Isosurface::setTwoSided)
                    .describe("Draw and light both faces; off, back faces are culled.")
                .property("licStrength", &Isosurface::licStrength, &Isosurface::setLicStrength)
                    .range(0.0f, 1.0f, 0.01f)
                    .describe("Surface LIC: streaks along a vector field where it runs in the surface, over its "
                              "colour; 0 for none. The field is the entity's (a dataSet's vector, a timeSeries' "
                              "field, or vtv_entity_set_vector_field). Made on a worker thread, kept across isovalues.")
                .property("licResolution", &Isosurface::licResolution, &Isosurface::setLicResolution)
                    .range(16.0f, 512.0f, 1.0f)
                    .describe("Samples of the LIC volume along the box's longest side: finer streaks, more memory and time.")
                .property("licLength", &Isosurface::licLength, &Isosurface::setLicLength)
                    .range(1.0f, 200.0f, 1.0f)
                    .describe("Streak length: samples followed each way.")
                .property("licComputing", &Isosurface::licComputing)
                    .describe("A LIC volume is being made.")
                .property("maxTriangles", &Isosurface::maxTriangles, &Isosurface::setMaxTriangles)
                    .range(100000.0f, 50000000.0f, 100000.0f)
                    .describe("Of a volume read in parts (max_samples): the most triangles its surface may have. Over it "
                              "every 2nd, 4th, ... sample is used (step); a tighter clip box leaves room for finer ones.")
                .property("step", &Isosurface::step)
                    .describe("The drawn surface is made of every step-th sample along each axis: 1 at full resolution.")
                .property("computing", &Isosurface::computing)
                    .describe("A new surface is being extracted on a worker thread, the last one drawn meanwhile; of a "
                              "volume read in parts, the coarser one's until the file has been read.")
                .property("valueMin", &Isosurface::valueMin)
                    .describe("The volume's smallest value.")
                .property("valueMax", &Isosurface::valueMax)
                    .describe("The volume's largest value.")
                .property("vertexCount", &Isosurface::vertexCount)
                    .describe("Vertices in the extracted surface.")
                .property("triangleCount", &Isosurface::triangleCount)
                    .describe("Triangles in the extracted surface.");
        }
    }

    namespace
    {
        /// A transfer-function preset by its index in presets::names().
        enum class PresetIndex : int {};

        std::vector<EnumOption> precisionOptions()
        {
            return {{static_cast<int>(VolumePrecision::Full), "full"}, {static_cast<int>(VolumePrecision::Half), "half"},
                {static_cast<int>(VolumePrecision::Normalized16), "normalized16"},
                {static_cast<int>(VolumePrecision::Normalized8), "normalized8"}};
        }

        void registerVolumeRender(PropertyRegistry& registry)
        {
            auto type = registry.registerType<VolumeRender>("volumeRender",
                "Direct volume rendering of a scalar volume: every view ray marched through the volume's "
                "box in the entity's space, its samples coloured by a transfer function and composited, "
                "stopping at the scene's depth. Drawn by the entity's render component (added when it has "
                "none); a script on its script component, removed as the isosurface is.",
                [](Entity& entity) { return scriptOf<VolumeRender>(entity); });
            type.component(addScript<VolumeRender>, removeScript<VolumeRender>);
            std::vector<EnumOption> transfer;
            const auto names = presets::names();
            for (size_t i = 0; i < names.size(); ++i) {
                transfer.push_back({static_cast<int>(i), names[i]});
            }
            type.property("enabled", [](const VolumeRender& s) { return s.enabled(); },
                    [](VolumeRender& s, const bool value) { s.setEnabled(value); })
                // Through an enum type, so the table makes an Enum property rather than an Int.
                .property("transferFunction", [](const VolumeRender& r) { return PresetIndex(r.transferFunction()); },
                    [](VolumeRender& r, const PresetIndex value) { r.setTransferFunction(static_cast<int>(value)); })
                    .options(transfer)
                    .describe("The colours values map to, over the value window; choosing one drops stops given "
                        "by hand (from C++ or the C API).")
                .property("mode", &VolumeRender::mode, &VolumeRender::setMode)
                    .options({{static_cast<int>(VolumeRender::Mode::Composite), "composite"},
                        {static_cast<int>(VolumeRender::Mode::Maximum), "maximum"}})
                    .describe("Samples composited front to back, or the largest value along each ray (which draws "
                        "neither lighting nor the isosurface).")
                .property("lighting", &VolumeRender::lighting, &VolumeRender::setLighting)
                    .describe("Composited samples are shaded by the field's gradient, lit as lightFrom says.")
                .property("lightFrom", &VolumeRender::lightFrom, &VolumeRender::setLightFrom)
                    .options({{static_cast<int>(VolumeRender::LightFrom::Headlight), "headlight"},
                        {static_cast<int>(VolumeRender::LightFrom::Scene), "scene"}})
                    .describe("Lit samples and the isosurface are lit from where the eye is, or by the scene's "
                        "lights (the eight brightest there).")
                .property("lightCount", &VolumeRender::lightCount)
                    .describe("The scene's lights that light it now.")
                .property("shadows", &VolumeRender::shadows, &VolumeRender::setShadows)
                    .describe("With the scene's lights: the volume shadows itself from those that cast shadows (up "
                        "to four), and the scene's geometry shadows it from directional ones (up to two, not VSM) and from point "
                        "and spot lights (up to four, under clustered lighting).")
                .property("shadowResolution", &VolumeRender::shadowResolution, &VolumeRender::setShadowResolution)
                    .range(8.0f, 192.0f, 8.0f)
                    .describe("Cells along the box's longest side in the grid that holds the light through the "
                        "volume: sharper shadows, made anew at more cost when the look or a light changes.")
                .property("castShadows", &VolumeRender::castShadows, &VolumeRender::setCastShadows)
                    .describe("The volume throws a shadow on the scene around it, from up to four lights that cast "
                        "shadows. An engine without casters for one light needs there to be only one.")
                .property("castingShadow", &VolumeRender::castingShadow)
                    .describe("Whether it does now.")
                .property("computing", &VolumeRender::computing)
                    .describe("Shadows or bricks are being made on a worker thread; the last ones are drawn meanwhile.")
                .property("ambient", &VolumeRender::ambient, &VolumeRender::setAmbient)
                    .range(0.0f, 1.0f, 0.01f)
                    .describe("The part of a lit colour that shows whatever the surface faces.")
                .property("specular", &VolumeRender::specular, &VolumeRender::setSpecular)
                    .range(0.0f, 2.0f, 0.01f)
                    .describe("The highlight's strength.")
                .property("shininess", &VolumeRender::shininess, &VolumeRender::setShininess)
                    .range(1.0f, 256.0f, 1.0f)
                    .describe("How tight the highlight is.")
                .property("isosurface", &VolumeRender::isosurface, &VolumeRender::setIsosurface)
                    .describe("A surface drawn inside the volume where it crosses isovalue, shaded as lit samples are.")
                .property("isovalue", &VolumeRender::isovalue, &VolumeRender::setIsovalue)
                    .describe("The data value the isosurface is drawn at.")
                .property("isoColor", &VolumeRender::isoColor, &VolumeRender::setIsoColor)
                    .describe("The isosurface's colour, taken as the transfer function's colours are; its alpha is the "
                        "surface's opacity.")
                .property("opacityFrom", &VolumeRender::opacityFrom, &VolumeRender::setOpacityFrom)
                    .options({{static_cast<int>(VolumeRender::OpacityFrom::Ramp), "ramp"},
                        {static_cast<int>(VolumeRender::OpacityFrom::TransferFunction), "transferFunction"},
                        {static_cast<int>(VolumeRender::OpacityFrom::Function), "function"}})
                    .describe("Opacity from a ramp over the window above the threshold, from the transfer "
                        "function's own alpha, or from opacity stops given apart from the colours (a ramp while "
                        "there are none); each times the density.")
                .property("gradientOpacity", &VolumeRender::gradientOpacity, &VolumeRender::setGradientOpacity)
                    .describe("A sample's opacity is scaled by how steep the field is there: the insides of "
                        "things go clear, the boundaries between them stay (composite mode).")
                .property("gradientLow", &VolumeRender::gradientLow, &VolumeRender::setGradientLow)
                    .range(0.0f, 1.0f, 0.005f)
                    .describe("Up to this fraction of gradientMax a sample is clear.")
                .property("gradientHigh", &VolumeRender::gradientHigh, &VolumeRender::setGradientHigh)
                    .range(0.0f, 1.0f, 0.005f)
                    .describe("From this fraction of gradientMax a sample keeps all its opacity; linear between the two.")
                .property("gradientMax", &VolumeRender::gradientMax)
                    .describe("The volume's largest gradient magnitude, in its values for each unit of distance "
                        "(0 until gradient opacity has been drawn).")
                .property("density", &VolumeRender::density, &VolumeRender::setDensity)
                    .range(0.0f, 50.0f, 0.1f)
                    .describe("Opacity per unit of distance at the top of the window (at alpha 1, for opacityFrom "
                        "transferFunction).")
                .property("threshold", &VolumeRender::threshold, &VolumeRender::setThreshold)
                    .range(0.0f, 0.99f, 0.01f)
                    .describe("Values below this fraction of the window are transparent (opacityFrom ramp).")
                .property("brightness", &VolumeRender::brightness, &VolumeRender::setBrightness)
                    .range(0.0f, 8.0f, 0.05f)
                .property("steps", &VolumeRender::steps, &VolumeRender::setSteps)
                    .range(8.0f, 2048.0f, 8.0f)
                    .describe("Samples along each ray through the box.")
                .property("emptySpaceSkipping", &VolumeRender::emptySpaceSkipping, &VolumeRender::setEmptySpaceSkipping)
                    .describe("Rays pass over the parts of the box where nothing would show (composite mode); the "
                        "picture is the same either way.")
                .property("emptySpace", &VolumeRender::emptySpace)
                    .describe("The part of the box (0 to 1) rays pass over now.")
                .property("precision", &VolumeRender::precision, &VolumeRender::setPrecision)
                    .options(precisionOptions())
                    .describe("The texels the GPU reads its volumes from: 32-bit floats, 16-bit floats, or 16- or "
                        "8-bit integers across the volume's range. The volume itself stays as it is.")
                .property("precisionInUse", &VolumeRender::precisionInUse)
                    .options(precisionOptions())
                    .describe("What the volume is drawn from now: missing samples need a float format, and a device "
                        "may lack one of the others.")
                .property("textureBudget", &VolumeRender::textureBudget, &VolumeRender::setTextureBudget)
                    .range(16.0f, 16384.0f, 16.0f)
                    .describe("MiB the volume's texture may take. A larger volume is cut into bricks, and only those "
                        "that show are kept; a coarser volume is drawn when those do not fit.")
                .property("brickMemory", &VolumeRender::brickMemory, &VolumeRender::setBrickMemory)
                    .range(0.0f, 16384.0f, 16.0f)
                    .describe("MiB of main memory for bricks of a volume that is read from its file as it is drawn, kept "
                        "for when the view comes back to them.")
                .property("textureMemory", &VolumeRender::textureMemory)
                    .describe("MiB it takes now.")
                .property("brickCount", &VolumeRender::brickCount)
                    .describe("Bricks kept; 0 when the volume is drawn from one texture.")
                .property("brickLevel", &VolumeRender::brickLevel)
                    .describe("How coarse the volume drawn is: every 2^level-th sample along each axis. The finest brick's, of a "
                        "volume read from its file as it is drawn.")
                .property("interactiveQuality", &VolumeRender::interactiveQuality, &VolumeRender::setInteractiveQuality)
                    .range(0.1f, 1.0f, 0.05f)
                    .describe("The fraction of steps a ray takes while the camera or the entity moves; all of them "
                        "once the view has stood still for a moment. 1 leaves them alone.")
                .property("stepsInUse", &VolumeRender::stepsInUse)
                    .describe("The samples a ray takes this frame.")
                .property("autoWindow", &VolumeRender::autoWindow, &VolumeRender::setAutoWindow)
                    .describe("The value window is the volume's range; off, windowMin and windowMax hold.")
                .property("windowMin", &VolumeRender::windowMin, &VolumeRender::setWindowMin)
                    .describe("The value mapped to the transfer function's start (sets autoWindow off).")
                .property("windowMax", &VolumeRender::windowMax, &VolumeRender::setWindowMax)
                    .describe("The value mapped to its end (sets autoWindow off).")
                .property("clipMin", &VolumeRender::clipMin, &VolumeRender::setClipMin)
                    .describe("The drawn part's low corner, as fractions (0 to 1) of the volume's box.")
                .property("clipMax", &VolumeRender::clipMax, &VolumeRender::setClipMax)
                    .describe("Its high corner: rays march only between the two.")
                .property("camera", &VolumeRender::camera, &VolumeRender::setCamera)
                    .describe("The camera it renders for; none for the scene's first camera.")
                .property("valueMin", &VolumeRender::valueMin)
                    .describe("The volume's smallest value.")
                .property("valueMax", &VolumeRender::valueMax)
                    .describe("The volume's largest value.")
                .property("detailStrength", &VolumeRender::detailStrength, &VolumeRender::setDetailStrength)
                    .range(0.0f, 1.0f, 0.01f)
                    .describe("How far the detail volume scales a sample's colour: 0 not at all, 1 from black at its "
                              "lowest value to twice as bright at its highest.")
                .property("detailOpacity", &VolumeRender::detailOpacity, &VolumeRender::setDetailOpacity)
                    .range(0.0f, 1.0f, 0.01f)
                    .describe("How far it thins a sample's opacity: 0 not at all, 1 to nothing at its lowest value.")
                .property("hasDetail", &VolumeRender::hasDetail)
                    .describe("Whether a detail volume is drawn now (one is set, in composite mode).")
                .property("channelCount", &VolumeRender::channelCount)
                    .describe("How many further volumes are mixed into the march now (channels with a volume, "
                              "enabled, in composite mode).");
        }
    }

    namespace
    {
        std::vector<EnumOption> transferOptions()
        {
            std::vector<EnumOption> transfer;
            const auto names = presets::names();
            for (size_t i = 0; i < names.size(); ++i) {
                transfer.push_back({static_cast<int>(i), names[i]});
            }
            return transfer;
        }

        /// What streamlines and pathlines share (TracedLines): seeding, drawing, colouring and
        /// what was traced.
        template <class T>
        void addTracedLineProperties(TypeBuilder<T>& type)
        {
            using Direction = TracedLines::Direction;
            using ColorBy = TracedLines::ColorBy;
            type.property("enabled", [](const T& s) { return s.enabled(); }, [](T& s, const bool value) { s.setEnabled(value); })
                .property("seedCount", &T::seedCount, &T::setSeedCount)
                    .range(1.0f, 4096.0f, 1.0f)
                    .describe("Seeds spread evenly through the seed box (ignored while seeds are given).")
                .property("seedMin", &T::seedMin, &T::setSeedMin)
                    .describe("The seed box's low corner, as fractions (0 to 1) of the field's box.")
                .property("seedMax", &T::seedMax, &T::setSeedMax)
                    .describe("Its high corner; equal to seedMin on an axis, the seeds lie in a plane.")
                .property("direction", &T::direction, &T::setDirection)
                    .options({{static_cast<int>(Direction::Forward), "forward"},
                        {static_cast<int>(Direction::Backward), "backward"}, {static_cast<int>(Direction::Both), "both"}})
                    .describe("Traced along the flow, against it, or both ways from each seed.")
                .property("maxSteps", &T::maxSteps, &T::setMaxSteps)
                    .range(10.0f, 10000.0f, 10.0f)
                    .describe("Steps each way, at most.")
                .property("radius", &T::radius, &T::setRadius)
                    .range(0.0f, 0.05f, 0.0005f)
                    .describe("The tubes' radius, as a fraction of the field's longest side.")
                .property("colorBy", &T::colorBy, &T::setColorBy)
                    .options({{static_cast<int>(ColorBy::Speed), "speed"}, {static_cast<int>(ColorBy::Solid), "solid"},
                        {static_cast<int>(ColorBy::Time), "time"}, {static_cast<int>(ColorBy::Volume), "volume"}})
                    .describe("Speed over the speed window, time along the line over its span, a scalar volume's "
                        "value along the line over the value window (the colour volume, set from C++ or the C API), "
                        "or one colour.")
                .property("transferFunction", [](const T& s) { return PresetIndex(s.transferFunction()); },
                    [](T& s, const PresetIndex value) { s.setTransferFunction(static_cast<int>(value)); })
                    .options(transferOptions())
                    .describe("The colours speeds (or times) map to.")
                .property("color", &T::color, &T::setColor)
                    .describe("Every line's colour when colorBy is solid (sRGB).")
                .property("autoRange", &T::autoRange, &T::setAutoRange)
                    .describe("The speed window is the traced lines' range; off, speedMin and speedMax hold.")
                .property("speedMin", &T::speedMin, &T::setSpeedMin)
                    .describe("The speed mapped to the transfer function's start (sets autoRange off).")
                .property("speedMax", &T::speedMax, &T::setSpeedMax)
                    .describe("The speed mapped to its end (sets autoRange off).")
                .property("valueAutoRange", &T::valueAutoRange, &T::setValueAutoRange)
                    .describe("The value window (colorBy volume) is the range the lines meet; off, valueMin and "
                        "valueMax hold, so a colour keeps its value from one time step to the next.")
                .property("valueMin", &T::valueMin, &T::setValueMin)
                    .describe("The colour volume's value mapped to the transfer function's start (sets valueAutoRange off).")
                .property("valueMax", &T::valueMax, &T::setValueMax)
                    .describe("The value mapped to its end (sets valueAutoRange off).")
                .property("mutedColor", &T::mutedColor, &T::setMutedColor)
                    .describe("The colour of the lines that are not selected, while any line of the entity's "
                        "selection is (sRGB).")
                .property("highlightScale", &T::highlightScale, &T::setHighlightScale)
                    .range(1.0f, 5.0f, 0.1f)
                    .describe("How many times thicker a highlighted line is drawn.")
                .property("gloss", &T::gloss, &T::setGloss)
                    .range(0.0f, 1.0f, 0.01f)
                .property("drawnLineCount", &T::drawnLineCount)
                    .describe("Lines drawn: those traced, less those the selection filters out.")
                .property("lineCount", &T::lineCount)
                    .describe("Lines traced (seeds outside the box, or where the field vanishes, give none).")
                .property("vertexCount", &T::vertexCount)
                    .describe("Points along all the lines.")
                .property("endsLeftDomain", [](const T& s) { return s.endCount(LineEnd::LeftDomain); })
                    .describe("Line ends that left the field's box. (A line traced both ways has two ends.)")
                .property("endsStepLimit", [](const T& s) { return s.endCount(LineEnd::StepLimit); })
                    .describe("Line ends that ran out of steps: the line could have gone on.")
                .property("endsSlowSample", [](const T& s) { return s.endCount(LineEnd::SlowSample); })
                    .describe("Line ends where the field vanishes or holds no data.")
                .property("endsStalled", [](const T& s) { return s.endCount(LineEnd::Stalled); })
                    .describe("Line ends whose steps stopped advancing (near a stagnation point).")
                .property("endsClosed", [](const T& s) { return s.endCount(LineEnd::Closed); })
                    .describe("Lines that came back to their seed and were closed there.")
                .property("endsTimeLimit", [](const T& s) { return s.endCount(LineEnd::TimeLimit); })
                    .describe("Pathline ends that used up the time they may span.")
                .property("lineSpeedMin", &T::lineSpeedMin)
                    .describe("The lowest speed along the lines.")
                .property("lineSpeedMax", &T::lineSpeedMax)
                    .describe("The highest speed along the lines.")
                .property("lineTimeMin", &T::lineTimeMin)
                    .describe("The earliest time along the lines (arc length for streamlines).")
                .property("lineTimeMax", &T::lineTimeMax)
                    .describe("The latest.")
                .property("lineValueMin", &T::lineValueMin)
                    .describe("The colour volume's lowest value along the lines, as last drawn with colorBy volume.")
                .property("lineValueMax", &T::lineValueMax)
                    .describe("The highest.");
        }

        void registerStreamlines(PropertyRegistry& registry)
        {
            auto type = registry.registerType<Streamlines>("streamlines",
                "Streamlines of a vector field: from seeds spread through a box (or given), the lines a "
                "massless particle follows with the field frozen, drawn as tubes coloured by the field's "
                "speed. Drawn by the entity's render component (added when it has none); a script on its "
                "script component, removed as the isosurface is. The field is set from C++ "
                "(Streamlines::setField) or uploaded through the C API.",
                [](Entity& entity) { return scriptOf<Streamlines>(entity); });
            type.component(addScript<Streamlines>, removeScript<Streamlines>);
            addTracedLineProperties(type);
            type.property("stepSize", &Streamlines::stepSize, &Streamlines::setStepSize)
                .range(0.0005f, 0.05f, 0.0005f)
                .describe("One step's length, as a fraction of the field's longest side.");
        }

        void registerPathlines(PropertyRegistry& registry)
        {
            auto type = registry.registerType<Pathlines>("pathlines",
                "Pathlines of a vector field that changes in time: particles released at startTime from "
                "seeds spread through a box (or given), followed through a series of snapshots "
                "interpolated in time, drawn as tubes coloured by speed or by time. Ends where the "
                "series does. Drawn by the entity's render component; a script on its script component. "
                "The series is set from C++ (Pathlines::setFields) or uploaded through the C API.",
                [](Entity& entity) { return scriptOf<Pathlines>(entity); });
            type.component(addScript<Pathlines>, removeScript<Pathlines>);
            addTracedLineProperties(type);
            type.property("startTime", &Pathlines::startTime, &Pathlines::setStartTime)
                    .describe("When the particles are released, in the series' time (clamped into it).")
                .property("duration", &Pathlines::duration, &Pathlines::setDuration)
                    .describe("How long they are followed; 0 for as far as the series goes.")
                .property("stepSize", &Pathlines::stepSize, &Pathlines::setStepSize)
                    .range(0.0005f, 0.05f, 0.0005f)
                    .describe("One step, as a fraction of the series' time span.")
                .property("timeMin", &Pathlines::timeMin)
                    .describe("The series' first time.")
                .property("timeMax", &Pathlines::timeMax)
                    .describe("Its last.");
        }

        void registerStreaklines(PropertyRegistry& registry)
        {
            using S = Streaklines;
            auto type = registry.registerType<S>("streaklines",
                "Streaklines of a vector field that changes in time: at `time`, the particles released from each "
                "seed at a steady rate over the last `duration`, joined into tubes, as dye injected at the seeds "
                "would show. Recomputed from the series, so time can be scrubbed; playing advances it, and a "
                "timeSeries beside it sets it. colorBy time colours by the particles' age. The series is set "
                "as for pathlines. Drawn by the entity's render component; a script on its script component.",
                [](Entity& entity) { return scriptOf<S>(entity); });
            type.component(addScript<S>, removeScript<S>);
            addTracedLineProperties(type);
            type.property("time", &S::time, &S::setTime)
                    .describe("The moment shown, in the series' time (clamped into it).")
                .property("duration", &S::duration, &S::setDuration)
                    .describe("How long particles have been released for; 0 for since the series began.")
                .property("releaseCount", &S::releaseCount, &S::setReleaseCount)
                    .range(2.0f, 1024.0f, 1.0f)
                    .describe("Particles along each line, released evenly over the duration.")
                .property("stepSize", &S::stepSize, &S::setStepSize)
                    .range(0.0005f, 0.05f, 0.0005f)
                    .describe("One step, as a fraction of the series' time span.")
                .property("playing", &S::playing, &S::setPlaying)
                .property("timeScale", &S::timeScale, &S::setTimeScale)
                    .describe("Series time per second while playing; 0 plays the whole series in 10 s.")
                .property("timeMin", &S::timeMin)
                .property("timeMax", &S::timeMax);
        }

        void registerParticles(PropertyRegistry& registry)
        {
            using S = Particles;
            auto type = registry.registerType<S>("particles",
                "Particles carried by a vector field: emitted at a steady rate in a seed box (or at given points) "
                "and moved each frame by RK4 through the field set then, so a field replaced step by step carries "
                "them through time. Each lives a random span, then respawns at its seed or dies. Drawn as "
                "instanced spheres coloured by speed. The field comes from a dataSet or timeSeries beside it, "
                "from C++ (Particles::setField) or through the C API.",
                [](Entity& entity) { return scriptOf<S>(entity); });
            type.component(addScript<S>, removeScript<S>);
            type.property("enabled", [](const S& s) { return s.enabled(); }, [](S& s, const bool value) { s.setEnabled(value); })
                .property("playing", &S::playing, &S::setPlaying)
                .property("timeScale", &S::timeScale, &S::setTimeScale)
                    .describe("Field time units per second.")
                .property("emitRate", &S::emitRate, &S::setEmitRate)
                    .describe("Particles emitted per field time unit.")
                .property("lifetimeMin", &S::lifetimeMin, &S::setLifetimeMin)
                .property("lifetimeMax", &S::lifetimeMax, &S::setLifetimeMax)
                    .describe("A particle lives between lifetimeMin and this, in field time units.")
                .property("maxParticles", &S::maxParticles, &S::setMaxParticles)
                .property("boundary", &S::boundary, &S::setBoundary)
                    .options({{static_cast<int>(S::Boundary::Respawn), "respawn"}, {static_cast<int>(S::Boundary::Kill), "kill"}})
                    .describe("What a particle that leaves the box or outlives its span does.")
                .property("seedMin", &S::seedMin, &S::setSeedMin)
                    .describe("The seed box's low corner, as fractions (0 to 1) of the field's box.")
                .property("seedMax", &S::seedMax, &S::setSeedMax)
                .property("radius", &S::radius, &S::setRadius)
                    .range(0.0005f, 0.05f, 0.0005f)
                    .describe("A fraction of the field's longest side.")
                .property("colorBy", &S::colorBy, &S::setColorBy)
                    .options({{static_cast<int>(S::ColorBy::Speed), "speed"}, {static_cast<int>(S::ColorBy::Solid), "solid"}})
                .property("transferFunction", [](const S& s) { return PresetIndex(s.transferFunction()); },
                    [](S& s, const PresetIndex value) { s.setTransferFunction(static_cast<int>(value)); })
                    .options(transferOptions())
                .property("color", &S::color, &S::setColor)
                .property("autoRange", &S::autoRange, &S::setAutoRange)
                .property("speedMin", &S::speedMin, &S::setSpeedMin)
                .property("speedMax", &S::speedMax, &S::setSpeedMax)
                .property("particleCount", &S::particleCount)
                .property("emittedCount", &S::emittedCount)
                .property("time", &S::time)
                    .describe("Field time advanced since the last reset.");
        }

        void registerHyperStreamlines(PropertyRegistry& registry)
        {
            using S = HyperStreamlines;
            auto type = registry.registerType<S>("hyperstreamlines",
                "Hyperstreamlines of a symmetric tensor field: lines along one of its eigenvector fields, drawn as "
                "tubes whose cross-section is an ellipse along the other two eigenvectors, as wide each way as "
                "that eigenvalue is large, coloured by the eigenvalue followed. A line ends where it leaves the "
                "box or reaches a degenerate point. The field is set from C++ (HyperStreamlines::setField) or "
                "through the C API. Drawn by the entity's render component; a script on its script component.",
                [](Entity& entity) { return scriptOf<S>(entity); });
            type.component(addScript<S>, removeScript<S>);
            type.property("enabled", [](const S& s) { return s.enabled(); }, [](S& s, const bool value) { s.setEnabled(value); })
                .property("along", &S::along, &S::setAlong)
                    .options({{static_cast<int>(TensorEigenvector::Major), "major"}, {static_cast<int>(TensorEigenvector::Medium), "medium"},
                        {static_cast<int>(TensorEigenvector::Minor), "minor"}})
                    .describe("The eigenvector field the lines follow, by its eigenvalue's rank.")
                .property("seedCount", &S::seedCount, &S::setSeedCount)
                    .range(1.0f, 2000.0f, 1.0f)
                    .describe("Seeds spread evenly through the seed box.")
                .property("seedMin", &S::seedMin, &S::setSeedMin)
                    .describe("The seed box's low corner, as fractions (0 to 1) of the field's box.")
                .property("seedMax", &S::seedMax, &S::setSeedMax)
                    .describe("Its high corner.")
                .property("steps", &S::steps, &S::setSteps)
                    .range(1.0f, 5000.0f, 1.0f)
                    .describe("Steps each way from a seed, at most.")
                .property("stepSize", &S::stepSize, &S::setStepSize)
                    .range(0.0005f, 0.05f, 0.0005f)
                    .describe("One step, as a fraction of the field's longest side.")
                .property("radius", &S::radius, &S::setRadius)
                    .range(0.001f, 0.2f, 0.001f)
                    .describe("The half-width the largest cross eigenvalue is drawn with, as a fraction of the "
                              "field's longest side; the others in proportion.")
                .property("exponent", &S::exponent, &S::setExponent)
                    .range(0.05f, 1.0f, 0.05f)
                    .describe("How eigenvalues are drawn across a wide range, in width and in colour alike: in "
                              "proportion at 1, the small ones given more below it (0.5: by square roots). For a "
                              "field where all but the largest tubes would be threads in one colour; the colour "
                              "scale follows.")
                .property("segments", &S::segments, &S::setSegments)
                    .range(3.0f, 64.0f, 1.0f)
                    .describe("Round a tube's cross-section.")
                .property("transferFunction", [](const S& s) { return PresetIndex(s.transferFunction()); },
                    [](S& s, const PresetIndex value) { s.setTransferFunction(static_cast<int>(value)); })
                    .options(transferOptions())
                .property("opacity", &S::opacity, &S::setOpacity)
                    .range(0.0f, 1.0f, 0.01f)
                .property("gloss", &S::gloss, &S::setGloss)
                    .range(0.0f, 1.0f, 0.01f)
                .property("lineCount", &S::lineCount)
                    .describe("Lines traced (seeds that gave one).")
                .property("vertexCount", &S::vertexCount)
                .property("triangleCount", &S::triangleCount)
                .property("valueMin", &S::valueMin)
                    .describe("The eigenvalue followed, at its least along the lines.")
                .property("valueMax", &S::valueMax)
                    .describe("And at its largest.");
        }

        void registerSlice(PropertyRegistry& registry)
        {
            using S = Slice;
            auto type = registry.registerType<S>("slice",
                "A slice through a scalar volume: a plane cut to the volume's box and coloured by its value "
                "through a transfer function, with contour lines of the value, and surface LIC streaks of a "
                "vector field, when asked for. The volume is "
                "set from C++ (Slice::setVolume) or through the C API. Drawn by the entity's render component; "
                "a script on its script component.",
                [](Entity& entity) { return scriptOf<S>(entity); });
            type.component(addScript<S>, removeScript<S>);
            type.property("enabled", [](const S& s) { return s.enabled(); }, [](S& s, const bool value) { s.setEnabled(value); })
                .property("position", &S::position, &S::setPosition)
                    .describe("A point the plane passes through, as fractions (0 to 1) of the volume's box.")
                .property("normal", &S::normal, &S::setNormal)
                    .describe("The direction the plane is across, in the volume's coordinates (any length).")
                .property("mode", &S::mode, &S::setMode)
                    .options({{static_cast<int>(S::Mode::Gpu), "gpu"}, {static_cast<int>(S::Mode::Cpu), "cpu"}})
                    .describe("gpu: sampled per pixel in a shader, unlit, the plane and look changed at no CPU cost "
                              "(cpu is used where the shader is not to be had, or the volume is longer than a "
                              "texture can be). cpu: a lit mesh at `resolution`.")
                .property("precision", &S::precision, &S::setPrecision)
                    .options(precisionOptions())
                    .describe("The texels the GPU reads the volume from (gpu mode), as volumeRender's.")
                .property("resolution", &S::resolution, &S::setResolution)
                    .range(8.0f, 1024.0f, 8.0f)
                    .describe("Samples across the slice's longer side (cpu mode).")
                .property("transferFunction", [](const S& s) { return PresetIndex(s.transferFunction()); },
                    [](S& s, const PresetIndex value) { s.setTransferFunction(static_cast<int>(value)); })
                    .options(transferOptions())
                .property("autoWindow", &S::autoWindow, &S::setAutoWindow)
                    .describe("The colours span the volume's value range; off, windowMin to windowMax.")
                .property("windowMin", &S::windowMin, &S::setWindowMin)
                .property("windowMax", &S::windowMax, &S::setWindowMax)
                .property("contours", &S::contours, &S::setContours)
                    .range(0.0f, 64.0f, 1.0f)
                    .describe("Contour lines of the value drawn on the slice, evenly spaced across the window; 0 for none.")
                .property("contourColor", &S::contourColor, &S::setContourColor)
                    .describe("The contour lines' colour (sRGB).")
                .property("contourWidth", &S::contourWidth, &S::setContourWidth)
                    .range(0.0005f, 0.02f, 0.0005f)
                    .describe("The lines' half-width, as a fraction of the box's longest side.")
                .property("licStrength", &S::licStrength, &S::setLicStrength)
                    .range(0.0f, 1.0f, 0.01f)
                    .describe("Surface LIC: streaks along a vector field's direction in the plane over the colours; "
                              "0 for none. The field is the entity's (a dataSet's vector, a timeSeries' field, "
                              "or vtv_entity_set_vector_field). Gpu mode only.")
                .property("licResolution", &S::licResolution, &S::setLicResolution)
                    .range(32.0f, 2048.0f, 1.0f)
                    .describe("Pixels along the LIC image's longer side.")
                .property("licLength", &S::licLength, &S::setLicLength)
                    .range(1.0f, 200.0f, 1.0f)
                    .describe("Streak length: pixels followed each way.")
                .property("opacity", &S::opacity, &S::setOpacity)
                    .range(0.0f, 1.0f, 0.01f)
                .property("gloss", &S::gloss, &S::setGloss)
                    .range(0.0f, 1.0f, 0.01f)
                .property("computing", &S::computing)
                    .describe("A volume read in parts (max_samples) is still drawn coarse, or the one it is blended with "
                              "still being read. Gpu mode only: the cpu draws the coarser volume.")
                .property("valueMin", &S::valueMin)
                    .describe("The volume's smallest value on the slice.")
                .property("valueMax", &S::valueMax)
                    .describe("And its largest.")
                .property("triangleCount", &S::triangleCount)
                .property("contourLineCount", &S::contourLineCount)
                    .describe("Contour lines drawn (a level can give several, or none).");
        }

        void registerGlyphs(PropertyRegistry& registry)
        {
            using S = Glyphs;
            auto type = registry.registerType<S>("glyphs",
                "Glyphs of a field: at every stride-th sample, an arrow along a vector field's vector (as long as "
                "the field is fast, coloured by speed) or an ellipsoid along a tensor field's eigenvectors (as "
                "wide each way as that eigenvalue is large, coloured by the von Mises equivalent). The field is "
                "set from C++ (Glyphs::setField, setTensorField) or through the C API; the one given last is "
                "drawn. Drawn by the entity's render component; a script on its script component.",
                [](Entity& entity) { return scriptOf<S>(entity); });
            type.component(addScript<S>, removeScript<S>);
            type.property("enabled", [](const S& s) { return s.enabled(); }, [](S& s, const bool value) { s.setEnabled(value); })
                .property("mode", &S::mode, &S::setMode)
                    .options({{static_cast<int>(S::Mode::Instanced), "instanced"}, {static_cast<int>(S::Mode::Mesh), "mesh"}})
                    .describe("instanced: the glyphs are instances of one mesh, drawn in one call. mesh: every glyph's "
                              "triangles in one mesh.")
                .property("stride", &S::stride, &S::setStride)
                    .range(1.0f, 64.0f, 1.0f)
                    .describe("A glyph at every this-many-th sample along each axis.")
                .property("scale", &S::scale, &S::setScale)
                    .range(0.005f, 0.5f, 0.005f)
                    .describe("The largest glyph's size, as a fraction of the box's longest side.")
                .property("scaleByMagnitude", &S::scaleByMagnitude, &S::setScaleByMagnitude)
                    .describe("Glyphs are sized by the field's magnitude; off, all are of one size.")
                .property("transferFunction", [](const S& s) { return PresetIndex(s.transferFunction()); },
                    [](S& s, const PresetIndex value) { s.setTransferFunction(static_cast<int>(value)); })
                    .options(transferOptions())
                .property("opacity", &S::opacity, &S::setOpacity)
                    .range(0.0f, 1.0f, 0.01f)
                .property("gloss", &S::gloss, &S::setGloss)
                    .range(0.0f, 1.0f, 0.01f)
                .property("glyphCount", &S::glyphCount)
                .property("triangleCount", &S::triangleCount)
                .property("valueMin", &S::valueMin)
                    .describe("Where the colours start: the field's slowest speed, or 0 for tensors.")
                .property("valueMax", &S::valueMax)
                    .describe("Where they end: its fastest speed, or its largest eigenvalue.");
        }

        void registerProbe(PropertyRegistry& registry)
        {
            using S = Probe;
            auto type = registry.registerType<S>("probe",
                "A probe of a scalar volume or a vector field: the value at a point, or along a line with the "
                "least, largest and mean of it (a vector field is read by its vectors' length). A ball marks "
                "the point, a rod the line. The data is set from C++ (Probe::setVolume, setField) or through "
                "the C API; the one given last is read. Drawn by the entity's render component; a script on "
                "its script component.",
                [](Entity& entity) { return scriptOf<S>(entity); });
            type.component(addScript<S>, removeScript<S>);
            type.property("enabled", [](const S& s) { return s.enabled(); }, [](S& s, const bool value) { s.setEnabled(value); })
                .property("shape", &S::shape, &S::setShape)
                    .options({{static_cast<int>(S::Shape::Point), "point"}, {static_cast<int>(S::Shape::Line), "line"}})
                .property("position", &S::position, &S::setPosition)
                    .describe("The point, or the line's start, as fractions (0 to 1) of the data's box.")
                .property("end", &S::end, &S::setEnd)
                    .describe("The line's end, as fractions of the box.")
                .property("samples", &S::samples, &S::setSamples)
                    .range(2.0f, 1024.0f, 1.0f)
                    .describe("Samples along the line, its ends included.")
                .property("showMarker", &S::showMarker, &S::setShowMarker)
                .property("color", &S::color, &S::setColor)
                    .describe("The marker's colour (sRGB); an alpha below 1 blends.")
                .property("size", &S::size, &S::setSize)
                    .range(0.002f, 0.1f, 0.001f)
                    .describe("The ball's radius, as a fraction of the box's longest side.")
                .property("valid", &S::valid)
                    .describe("Whether the point has a value: inside the box, not on a missing sample.")
                .property("value", &S::value)
                    .describe("At the point: the scalar, or the vector's length; 0 when not valid.")
                .property("vector", &S::vector)
                    .describe("At the point, of a vector field.")
                .property("worldPosition", &S::worldPosition)
                    .describe("The point in the data's coordinates.")
                .property("valueMin", &S::valueMin)
                    .describe("The least value along the line.")
                .property("valueMax", &S::valueMax)
                    .describe("And the largest.")
                .property("mean", &S::mean)
                .property("length", &S::length)
                    .describe("The line's length in the data's coordinates.")
                .property("computing", &S::computing)
                    .describe("A volume read in parts (max_samples) is still being read here: the values are a coarser one's.")
                .property("validCount", &S::validCount)
                    .describe("How many of the line's samples have a value.");
        }

        void registerTimeSeries(PropertyRegistry& registry)
        {
            using S = TimeSeriesSource;
            auto type = registry.registerType<S>("timeSeries",
                "A series of volumes or vector fields over time, for the other viz components on the entity: "
                "at every update each is given the frame in force at `time` (isosurface, volumeRender, slice, "
                "probe; streamlines, streamSurface, glyphs), and pathlines the whole series. Following the "
                "latest, they track a simulation as it publishes. A series of data sets goes to the entity's "
                "dataSet. The series are set from C++ (TimeSeriesSource::setVolumes, setFields, setDataSets). Draws nothing; a script on the script component.",
                [](Entity& entity) { return scriptOf<S>(entity); });
            type.component(addScript<S>, removeScript<S>);
            type.property("enabled", [](const S& s) { return s.enabled(); }, [](S& s, const bool value) { s.setEnabled(value); })
                .property("followLatest", &S::followLatest, &S::setFollowLatest)
                    .describe("The time shown stays at the series' end as it grows.")
                .property("time", &S::time, &S::setTime)
                    .describe("The time shown; setting it stops following the latest.")
                .property("playing", &S::playing, &S::setPlaying)
                    .describe("The time advances by `speed` a second (not while following the latest).")
                .property("speed", &S::speed, &S::setSpeed)
                .property("interpolate", &S::interpolate, &S::setInterpolate)
                    .describe("Between two frames their samples are mixed for the time shown, so playing flows where it would step.")
                .property("loop", &S::loop, &S::setLoop)
                    .describe("At an end, playing starts again from the other; off, it stops there.")
                .property("timeMin", &S::timeMin)
                .property("timeMax", &S::timeMax)
                .property("frameCount", &S::frameCount)
                .property("frameIndex", &S::frameIndex)
                    .describe("The frame handed out: its place in the series, -1 for none.")
                .property("frameTime", &S::frameTime);
        }

        void registerDerivedField(PropertyRegistry& registry)
        {
            using S = DerivedField;
            auto type = registry.registerType<S>("derivedField",
                "A scalar derived from a vector field: Q criterion, lambda2, or forward or backward FTLE, computed on a worker "
                "thread when the field or a setting changes and handed to the volumeRender, slice, isosurface and probe on the "
                "entity. The field comes from a dataSet on the entity (whose scalar this then replaces), from C++ "
                "(DerivedField::setField) or through the C API (vtv_entity_set_vector_field). Draws nothing; a script on the "
                "script component.",
                [](Entity& entity) { return scriptOf<S>(entity); });
            type.component(addScript<S>, removeScript<S>);
            type.property("enabled", [](const S& s) { return s.enabled(); }, [](S& s, const bool value) { s.setEnabled(value); })
                .property("quantity", &S::quantity, &S::setQuantity)
                    .options({{static_cast<int>(S::Quantity::QCriterion), "q"}, {static_cast<int>(S::Quantity::Lambda2), "lambda2"},
                        {static_cast<int>(S::Quantity::FtleForward), "ftleForward"},
                        {static_cast<int>(S::Quantity::FtleBackward), "ftleBackward"}})
                    .describe("Q > 0 and lambda2 < 0 mark vortex cores; FTLE ridges are repelling (forward) or attracting "
                              "(backward) Lagrangian coherent structures.")
                .property("ftleTime", &S::ftleTime, &S::setFtleTime)
                    .describe("FTLE: how long particles are advected, in the field's time units.")
                .property("ftleResolution", &S::ftleResolution, &S::setFtleResolution)
                    .describe("FTLE: samples along each axis; 0 for the field's own (at most 128).")
                .property("ftleSteps", &S::ftleSteps, &S::setFtleSteps)
                    .describe("FTLE: RK4 steps per time unit.")
                .property("autoIsovalue", &S::autoIsovalue, &S::setAutoIsovalue)
                    .describe("Sets the isosurface on the entity to suggestedIsovalue as each result arrives.")
                .property("computing", &S::computing)
                .property("valueMin", &S::valueMin)
                .property("valueMax", &S::valueMax)
                .property("suggestedIsovalue", &S::suggestedIsovalue)
                    .describe("A tenth of the way to the strongest vortex for Q and lambda2, the 95th percentile for FTLE.")
                .property("computeMs", &S::computeMs);
        }

        void registerDataSet(PropertyRegistry& registry)
        {
            using S = DataSetSource;
            auto type = registry.registerType<S>("dataSet",
                "The named arrays of one result, for the other viz components on the entity: at every update "
                "the scalar picked goes to isosurface, volumeRender, slice and probe; the vector to streamlines, "
                "streamSurface, glyphs and probe; the tensor to hyperstreamlines, and to glyphs when no vector "
                "is picked; the grid to unstructuredGrid. The set is given from C++ (DataSetSource::setDataSet) or by a timeSeries of data "
                "sets on the entity. Draws nothing; a script on the script component.",
                [](Entity& entity) { return scriptOf<S>(entity); });
            type.component(addScript<S>, removeScript<S>);
            type.property("enabled", [](const S& s) { return s.enabled(); }, [](S& s, const bool value) { s.setEnabled(value); })
                .property("scalar", [](const S& s) { return std::string(s.scalar()); },
                    [](S& s, const std::string& value) { s.setScalar(value); })
                    .describe("The array shown as a scalar: empty for the set's first; a vector array's name gives its magnitude.")
                .property("vector", [](const S& s) { return std::string(s.vector()); },
                    [](S& s, const std::string& value) { s.setVector(value); })
                    .describe("Empty for the set's first vector array.")
                .property("tensor", [](const S& s) { return std::string(s.tensor()); },
                    [](S& s, const std::string& value) { s.setTensor(value); })
                    .describe("Empty for the set's first tensor array.")
                .property("grid", [](const S& s) { return std::string(s.grid()); },
                    [](S& s, const std::string& value) { s.setGrid(value); })
                    .describe("Empty for the set's first array on an unstructured grid.")
                .property("activeScalar", [](const S& s) { return std::string(s.activeScalar()); })
                    .describe("What was handed out at the last update; empty for none.")
                .property("activeVector", [](const S& s) { return std::string(s.activeVector()); })
                .property("activeTensor", [](const S& s) { return std::string(s.activeTensor()); })
                .property("activeGrid", [](const S& s) { return std::string(s.activeGrid()); })
                .property("arrayCount", &S::arrayCount)
                .property("scalarNames", [](const S& s) { return s.names(DataSet::Kind::Scalar); })
                    .describe("Space-separated, in the order added.")
                .property("vectorNames", [](const S& s) { return s.names(DataSet::Kind::Vector); })
                .property("tensorNames", [](const S& s) { return s.names(DataSet::Kind::Tensor); })
                .property("gridNames", [](const S& s) { return s.names(DataSet::Kind::Grid); });
        }

        void registerUnstructuredGrid(PropertyRegistry& registry)
        {
            using S = UnstructuredGrid;
            auto type = registry.registerType<S>("unstructuredGrid",
                "An unstructured scalar field (tetrahedra, pyramids, wedges and hexahedra with a value at every "
                "vertex): its outer surface coloured by the field, or an isosurface of it, after a threshold "
                "(the cells of a value range) and a clip (the part on one side of a plane, cut cleanly) have "
                "narrowed it down. The field is set from C++ (UnstructuredGrid::setField) or through the C API. "
                "Drawn by the entity's render component; a script on its script component.",
                [](Entity& entity) { return scriptOf<S>(entity); });
            type.component(addScript<S>, removeScript<S>);
            type.property("enabled", [](const S& s) { return s.enabled(); }, [](S& s, const bool value) { s.setEnabled(value); })
                .property("show", &S::show, &S::setShow)
                    .options({{static_cast<int>(S::Show::Surface), "surface"}, {static_cast<int>(S::Show::Isosurface), "isosurface"}})
                    .describe("The outer surface coloured by the field, or the isosurface at isovalue.")
                .property("isovalue", &S::isovalue, &S::setIsovalue)
                    .describe("The value the isosurface is drawn at (valueMin to valueMax).")
                .property("threshold", &S::threshold, &S::setThreshold)
                    .describe("Keeps only the cells whose values lie from thresholdMin to thresholdMax.")
                .property("thresholdMin", &S::thresholdMin, &S::setThresholdMin)
                .property("thresholdMax", &S::thresholdMax, &S::setThresholdMax)
                .property("clip", &S::clip, &S::setClip)
                    .describe("Keeps only the part on the side of a plane its normal points to, cut along it.")
                .property("clipPosition", &S::clipPosition, &S::setClipPosition)
                    .describe("A point the clip plane passes through, as fractions (0 to 1) of the grid's box.")
                .property("clipNormal", &S::clipNormal, &S::setClipNormal)
                    .describe("The direction the kept side lies in.")
                .property("transferFunction", [](const S& s) { return PresetIndex(s.transferFunction()); },
                    [](S& s, const PresetIndex value) { s.setTransferFunction(static_cast<int>(value)); })
                    .options(transferOptions())
                .property("autoWindow", &S::autoWindow, &S::setAutoWindow)
                    .describe("The colours span the field's value range; off, windowMin to windowMax.")
                .property("windowMin", &S::windowMin, &S::setWindowMin)
                .property("windowMax", &S::windowMax, &S::setWindowMax)
                .property("opacity", &S::opacity, &S::setOpacity)
                    .range(0.0f, 1.0f, 0.01f)
                .property("gloss", &S::gloss, &S::setGloss)
                    .range(0.0f, 1.0f, 0.01f)
                .property("valueMin", &S::valueMin)
                    .describe("The field's smallest value.")
                .property("valueMax", &S::valueMax)
                    .describe("And its largest.")
                .property("computing", &S::computing)
                    .describe("A new surface is being made on a worker thread, the last one drawn meanwhile.")
                .property("cellCount", &S::cellCount)
                .property("shownCellCount", &S::shownCellCount)
                    .describe("The cells the threshold and the clip left (cut cells as the tetrahedra they became).")
                .property("triangleCount", &S::triangleCount);
        }

        void registerStreamSurface(PropertyRegistry& registry)
        {
            using S = StreamSurfaceComponent;
            auto type = registry.registerType<S>("streamSurface",
                "A stream surface: the surface a line of seeds sweeps through a steady vector field, "
                "grown as an advancing front and refined where it spreads; it tears where the flow "
                "leaves the box or stops. Coloured by time from the seed line, or one colour. Drawn by "
                "the entity's render component; a script on its script component.",
                [](Entity& entity) { return scriptOf<S>(entity); });
            type.component(addScript<S>, removeScript<S>);
            type.property("enabled", [](const S& s) { return s.enabled(); }, [](S& s, const bool value) { s.setEnabled(value); })
                .property("seedStart", &S::seedStart, &S::setSeedStart)
                    .describe("The seed line's start, as fractions (0 to 1) of the field's box.")
                .property("seedEnd", &S::seedEnd, &S::setSeedEnd)
                    .describe("Its end.")
                .property("seedCount", &S::seedCount, &S::setSeedCount)
                    .range(2.0f, 1024.0f, 1.0f)
                    .describe("Points along the seed line at the start.")
                .property("steps", &S::steps, &S::setSteps)
                    .range(1.0f, 5000.0f, 1.0f)
                    .describe("Front advances.")
                .property("stepSize", &S::stepSize, &S::setStepSize)
                    .range(0.0005f, 0.05f, 0.0005f)
                    .describe("One advance, as a fraction of the field's longest side.")
                .property("maxGap", &S::maxGap, &S::setMaxGap)
                    .range(0.001f, 0.1f, 0.001f)
                    .describe("Neighbours farther apart than this (a fraction of the longest side) get a point between.")
                .property("colorBy", &S::colorBy, &S::setColorBy)
                    .options({{static_cast<int>(S::ColorBy::Time), "time"}, {static_cast<int>(S::ColorBy::Solid), "solid"}})
                    .describe("Time from the seed line through the transfer function, or one colour.")
                .property("transferFunction", [](const S& s) { return PresetIndex(s.transferFunction()); },
                    [](S& s, const PresetIndex value) { s.setTransferFunction(static_cast<int>(value)); })
                    .options(transferOptions())
                .property("color", &S::color, &S::setColor)
                    .describe("The surface's colour when colorBy is solid (sRGB).")
                .property("opacity", &S::opacity, &S::setOpacity)
                    .range(0.0f, 1.0f, 0.01f)
                .property("gloss", &S::gloss, &S::setGloss)
                    .range(0.0f, 1.0f, 0.01f)
                .property("twoSided", &S::twoSided, &S::setTwoSided)
                    .describe("Draw and light both faces (on by default).")
                .property("vertexCount", &S::vertexCount)
                .property("triangleCount", &S::triangleCount);
        }
    }

    namespace
    {
        bool removeColorLegend(Entity& entity)
        {
            auto* legend = scriptOf<ColorLegend>(entity);
            if (!legend) {
                return false;
            }
            const bool ownsScreen = legend->ownsScreenComponent();
            legend->clear();   // the elements it drew, while it is still there to say which
            if (parkBesideSiblings(entity, *legend)) {
                return true;
            }
            if (!entity.removeComponent<ScriptComponent>()) {
                return false;
            }
            if (ownsScreen) {
                entity.removeComponent<ScreenComponent>();
            }
            return true;
        }

        void registerColorLegend(PropertyRegistry& registry)
        {
            using L = ColorLegend;
            auto type = registry.registerType<L>("colorLegend",
                "A colour legend in a corner of the screen for another entity's volumeRender, streamlines or "
                "pathlines (source): their colours as a bar between the values at its ends, ticked at round numbers "
                "and titled with the quantity and unit. A script on an entity of its own, which it makes a screen "
                "(a screen component, added when the entity has none); removing it removes what it drew. Its text "
                "needs a font file (fontFile); without one the bar and ticks are drawn alone.",
                [](Entity& entity) { return scriptOf<L>(entity); });
            type.component(addScript<L>, removeColorLegend);
            type.property("enabled", [](const L& s) { return s.enabled(); }, [](L& s, const bool value) { s.setEnabled(value); })
                .property("source", &L::source, &L::setSource)
                    .describe("The entity whose colours it explains; none draws nothing.")
                .property("channel", &L::channel, &L::setChannel)
                    .range(0.0f, static_cast<float>(VolumeRender::kMaxChannels), 1.0f)
                    .describe("Which of a volumeRender's volumes it explains: 0 the volume itself, 1 and up a channel "
                              "mixed into it.")
                .property("title", [](const L& s) { return std::string(s.title()); },
                    [](L& s, const std::string& value) { s.setTitle(value); })
                    .describe("In place of the source's quantity; empty for the source's own.")
                .property("fontFile", [](const L& s) { return std::string(s.fontFile()); },
                    [](L& s, const std::string& value) { s.setFontFile(value); })
                    .describe("The font the text is drawn with: a file in the engine's JSON font format. Empty for no text.")
                .property("fontSize", &L::fontSize, &L::setFontSize)
                    .range(4.0f, 64.0f, 1.0f)
                .property("tickCount", &L::tickCount, &L::setTickCount)
                    .range(2.0f, 20.0f, 1.0f)
                    .describe("About how many ticks; they fall on round numbers.")
                .property("corner", &L::corner, &L::setCorner)
                    .options({{static_cast<int>(L::Corner::BottomRight), "bottomRight"}, {static_cast<int>(L::Corner::TopRight), "topRight"},
                        {static_cast<int>(L::Corner::BottomLeft), "bottomLeft"}, {static_cast<int>(L::Corner::TopLeft), "topLeft"}})
                    .describe("The corner of the screen it sits in.")
                .property("barWidth", &L::barWidth, &L::setBarWidth)
                    .range(1.0f, 100.0f, 1.0f)
                    .describe("The bar's width, in the screen's pixels.")
                .property("barLength", &L::barLength, &L::setBarLength)
                    .range(8.0f, 1000.0f, 1.0f)
                    .describe("Its length.")
                .property("margin", &L::margin, &L::setMargin)
                    .range(0.0f, 200.0f, 1.0f)
                    .describe("Its distance from the screen's edges.")
                .property("textColor", &L::textColor, &L::setTextColor)
                    .describe("The colour of the text and the tick marks.")
                .property("shown", &L::shown)
                    .describe("Whether a legend is drawn now: the source colours by a value.")
                .property("rangeMin", &L::rangeMin)
                    .describe("The value at the bar's start.")
                .property("rangeMax", &L::rangeMax)
                    .describe("The value at its end.")
                .property("caption", [](const L& s) { return std::string(s.caption()); })
                    .describe("The title as drawn: the quantity, then the labels' common exponent and the unit.")
                .property("tickLabels", [](const L& s) { return std::string(s.tickLabels()); })
                    .describe("The ticks' labels from the bar's start, joined by spaces.")
                .property("ticks", &L::ticks)
                    .describe("How many ticks the bar has.")
                .property("hasText", &L::hasText)
                    .describe("Whether the labels and the title are drawn: a font is there.");
        }

        void registerOriginPlacement(PropertyRegistry& registry)
        {
            using S = OriginPlacement;
            auto type = registry.registerType<S>("originPlacement",
                "Places its entity by the origin of the data drawn on it, so data with different origins lines "
                "up: after every update the entity's position is the data's origin less the scene's, taken in "
                "doubles. The scene's origin is that of the data on the anchor entity, or one given from C++ "
                "(OriginPlacement::setReference); with neither the entity is left alone. Draws nothing; a script "
                "on the script component.",
                [](Entity& entity) { return scriptOf<S>(entity); });
            type.component(addScript<S>, removeScript<S>);
            type.property("enabled", [](const S& s) { return s.enabled(); }, [](S& s, const bool value) { s.setEnabled(value); })
                .property("anchor", &S::anchor, &S::setAnchor)
                    .describe("The entity whose data's origin is the scene's: this one is placed from the anchor's "
                              "position, so both belong under one unrotated, unscaled parent. 0 for the reference.")
                .property("placed", &S::placed)
                    .describe("Whether the entity was placed at the last update: it has data and a scene origin.")
                .property("offset", [](const S& s) { return Vector3(s.offset()[0], s.offset()[1], s.offset()[2]); })
                    .describe("Where it was placed.");
        }

        bool removeVolumeAxes(Entity& entity)
        {
            auto* axes = scriptOf<VolumeAxes>(entity);
            if (!axes) {
                return false;
            }
            const bool ownsScreen = axes->ownsScreenComponent();
            axes->clear();   // the text it made, while it is still there to say which
            if (parkBesideSiblings(entity, *axes)) {
                return true;
            }
            if (!entity.removeComponent<ScriptComponent>()) {
                return false;
            }
            if (ownsScreen) {
                entity.removeComponent<ScreenComponent>();
            }
            return true;
        }

        void registerVolumeAxes(PropertyRegistry& registry)
        {
            using A = VolumeAxes;
            auto type = registry.registerType<A>("volumeAxes",
                "Ticked axes along the edges of the box of another entity's data (source: its volumeRender, isosurface, "
                "streamlines, pathlines, streamSurface, hyperstreamlines, slice, glyphs or unstructuredGrid): one edge for each of x, y and z, ticked at round numbers in "
                "the data's own coordinates and titled with the axis's name and unit. A script on an entity of its "
                "own; the lines are drawn in the world, the labels on a screen (a screen component, added when the "
                "entity has none) where the camera sees their ticks. The text needs a font file (fontFile) and a "
                "camera; without them the lines are drawn alone.",
                [](Entity& entity) { return scriptOf<A>(entity); });
            type.component(addScript<A>, removeVolumeAxes);
            type.property("enabled", [](const A& s) { return s.enabled(); }, [](A& s, const bool value) { s.setEnabled(value); })
                .property("source", &A::source, &A::setSource)
                    .describe("The entity whose data's box is given axes; none draws nothing.")
                .property("camera", &A::camera, &A::setCamera)
                    .describe("The camera the labels are placed for; none for the first enabled camera.")
                .property("placement", &A::placement, &A::setPlacement)
                    .options({{static_cast<int>(A::Placement::Outside), "outside"}, {static_cast<int>(A::Placement::Corner), "corner"}})
                    .describe("Outside: each axis on the edge of the box's outline lowest on the screen, following the "
                              "view. Corner: on the three edges meeting at the box's low corner.")
                .property("showBox", &A::showBox, &A::setShowBox)
                    .describe("Draw the box's other edges too, dimmer than the axes.")
                .property("showX", [](const A& s) { return s.showAxis(0); }, [](A& s, const bool value) { s.setShowAxis(0, value); })
                    .describe("Whether the x axis has its ticks, labels and title; without them its edges are the box's.")
                .property("showY", [](const A& s) { return s.showAxis(1); }, [](A& s, const bool value) { s.setShowAxis(1, value); })
                .property("showZ", [](const A& s) { return s.showAxis(2); }, [](A& s, const bool value) { s.setShowAxis(2, value); })
                .property("titleX", [](const A& s) { return std::string(s.title(0)); },
                    [](A& s, const std::string& value) { s.setTitle(0, value); })
                    .describe("The x axis's name in place of the data's own; empty for the data's (or \"x\").")
                .property("titleY", [](const A& s) { return std::string(s.title(1)); },
                    [](A& s, const std::string& value) { s.setTitle(1, value); })
                .property("titleZ", [](const A& s) { return std::string(s.title(2)); },
                    [](A& s, const std::string& value) { s.setTitle(2, value); })
                .property("fontFile", [](const A& s) { return std::string(s.fontFile()); },
                    [](A& s, const std::string& value) { s.setFontFile(value); })
                    .describe("The font the text is drawn with: a file in the engine's JSON font format. Empty for no text.")
                .property("fontSize", &A::fontSize, &A::setFontSize)
                    .range(4.0f, 64.0f, 1.0f)
                .property("tickCount", &A::tickCount, &A::setTickCount)
                    .range(2.0f, 20.0f, 1.0f)
                    .describe("About how many ticks on each axis; they fall on round numbers.")
                .property("tickLength", &A::tickLength, &A::setTickLength)
                    .range(0.0f, 0.2f, 0.005f)
                    .describe("A tick mark's length, as a fraction of the box's longest side.")
                .property("color", &A::color, &A::setColor)
                    .describe("The colour of the lines and the text.")
                .property("shown", &A::shown)
                    .describe("Whether axes are drawn now: the source has data with a box.")
                .property("captionX", [](const A& s) { return std::string(s.caption(0)); })
                    .describe("The x axis's title as drawn: its name, then the labels' common exponent and the unit.")
                .property("captionY", [](const A& s) { return std::string(s.caption(1)); })
                .property("captionZ", [](const A& s) { return std::string(s.caption(2)); })
                .property("tickLabelsX", [](const A& s) { return std::string(s.tickLabels(0)); })
                    .describe("The x axis's tick labels from its start, joined by spaces.")
                .property("tickLabelsY", [](const A& s) { return std::string(s.tickLabels(1)); })
                .property("tickLabelsZ", [](const A& s) { return std::string(s.tickLabels(2)); })
                .property("edgeX", [](const A& s) { return s.edge(0); })
                    .describe("Which of the x axis's four edges it is on now: bit 0 the high side in y, bit 1 in z; -1 "
                              "when not drawn.")
                .property("edgeY", [](const A& s) { return s.edge(1); })
                .property("edgeZ", [](const A& s) { return s.edge(2); })
                .property("hasText", &A::hasText)
                    .describe("Whether the labels and titles are there: a font and a screen are.");
        }
    }

    void registerVizTypes()
    {
        static std::once_flag once;
        std::call_once(once, [] {
            // What the engine-free side reports goes where the engine's own log goes.
            report::setSink([](const report::Level level, const std::string_view line) {
                spdlog::log(level == report::Level::Error ? spdlog::level::err
                    : level == report::Level::Warn ? spdlog::level::warn : spdlog::level::info, "{}", line);
            });
            auto& registry = PropertyRegistry::instance();
            if (!registry.type("isosurface")) {
                registerIsosurface(registry);
            }
            if (!registry.type("volumeRender")) {
                registerVolumeRender(registry);
            }
            if (!registry.type("streamlines")) {
                registerStreamlines(registry);
            }
            if (!registry.type("pathlines")) {
                registerPathlines(registry);
            }
            if (!registry.type("streamSurface")) {
                registerStreamSurface(registry);
            }
            if (!registry.type("hyperstreamlines")) {
                registerHyperStreamlines(registry);
            }
            if (!registry.type("slice")) {
                registerSlice(registry);
            }
            if (!registry.type("glyphs")) {
                registerGlyphs(registry);
            }
            if (!registry.type("probe")) {
                registerProbe(registry);
            }
            if (!registry.type("timeSeries")) {
                registerTimeSeries(registry);
            }
            if (!registry.type("dataSet")) {
                registerDataSet(registry);
            }
            if (!registry.type("streaklines")) {
                registerStreaklines(registry);
            }
            if (!registry.type("particles")) {
                registerParticles(registry);
            }
            if (!registry.type("derivedField")) {
                registerDerivedField(registry);
            }
            if (!registry.type("originPlacement")) {
                registerOriginPlacement(registry);
            }
            if (!registry.type("unstructuredGrid")) {
                registerUnstructuredGrid(registry);
            }
            if (!registry.type("colorLegend")) {
                registerColorLegend(registry);
            }
            if (!registry.type("volumeAxes")) {
                registerVolumeAxes(registry);
            }
        });
    }
}
