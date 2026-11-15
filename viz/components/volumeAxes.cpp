// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
#include "volumeAxes.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string_view>
#include <utility>

#include "core/math/matrix4.h"
#include "core/math/vector2.h"
#include "core/math/vector3.h"
#include "core/math/vector4.h"
#include "framework/components/camera/cameraComponent.h"
#include "framework/components/componentSystem.h"
#include "framework/components/element/elementComponent.h"
#include "framework/components/screen/screenComponent.h"
#include "framework/components/script/scriptComponent.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "framework/handlers/fontResource.h"
#include "scene/scene.h"
#include "spdlog/spdlog.h"

#include "glyphs.h"
#include "hyperstreamlines.h"
#include "isosurface.h"
#include "pathlines.h"
#include "slice.h"
#include "streamSurface.h"
#include "unstructuredGrid.h"
#include "streamlines.h"
#include "volumeRender.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        constexpr float kLabelGap = 5.0f;      // between a tick's end and its label, in pixels
        constexpr float kBoxDim = 0.45f;       // the box's other edges, against the axes

        template <class S>
        S* scriptOf(Entity& entity)
        {
            auto* scripts = entity.script();
            return scripts ? dynamic_cast<S*>(scripts->get(S::scriptName())) : nullptr;
        }

        /// FNV-1a over whatever decides what text there is.
        struct Hash
        {
            uint64_t value = 1469598103934665603ull;

            void bytes(const void* data, const size_t size)
            {
                const auto* p = static_cast<const unsigned char*>(data);
                for (size_t i = 0; i < size; ++i) {
                    value = (value ^ p[i]) * 1099511628211ull;
                }
            }
            template <class T>
            void add(const T& v) { bytes(&v, sizeof(v)); }
            void add(const std::string& s)
            {
                add(s.size());
                bytes(s.data(), s.size());
            }
        };

        Vector3 point(const Vec3f& p) { return Vector3(p[0], p[1], p[2]); }

        void setShown(Engine* engine, const EntityId id, const bool shown)
        {
            if (Entity* e = id ? engine->entityById(id) : nullptr; e && e->enabled() != shown) {
                e->setEnabled(shown);
            }
        }
    }

    VolumeAxes::VolumeAxes() = default;
    VolumeAxes::~VolumeAxes() = default;

    void VolumeAxes::setFontSize(const int value) { _fontSize = std::clamp(value, 4, 200); }
    void VolumeAxes::setTickCount(const int value) { _tickCount = std::clamp(value, 2, 50); }
    void VolumeAxes::setTickLength(const float value) { _tickLength = std::clamp(value, 0.0f, 1.0f); }

    void VolumeAxes::initialize() {}

    bool VolumeAxes::sourceBox(Entity*& source, Domain3D& box, std::array<std::string, 3>& names,
        std::array<std::string, 3>& units) const
    {
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        source = engine && _source ? engine->entityById(_source) : nullptr;
        if (!source) {
            return false;
        }
        const Volume3D* volume = nullptr;
        if (const auto* render = scriptOf<VolumeRender>(*source); render && render->volume()) {
            volume = render->volume().get();
        } else if (const auto* surface = scriptOf<Isosurface>(*source); surface && surface->volume()) {
            volume = surface->volume().get();
        } else if (const auto* slice = scriptOf<Slice>(*source); slice && slice->volume()) {
            volume = slice->volume().get();
        }
        const Domain3D* domain = nullptr;
        if (volume) {
            domain = &volume->domain;
            names = volume->axisNames;
            units = volume->axisUnits;
        } else {
            const VectorField3D* field = nullptr;
            if (const auto* lines = scriptOf<Streamlines>(*source); lines && lines->fieldBox()) {
                domain = lines->fieldBox();
                field = lines->fieldTraced();
            } else if (const auto* paths = scriptOf<Pathlines>(*source); paths && paths->fieldBox()) {
                domain = paths->fieldBox();
                field = paths->fieldTraced();
            } else if (const auto* sheet = scriptOf<StreamSurfaceComponent>(*source); sheet && sheet->field()) {
                domain = &sheet->field()->domain;
                field = sheet->field().get();
            } else if (const auto* hyper = scriptOf<HyperStreamlines>(*source); hyper && hyper->field()) {
                domain = &hyper->field()->domain;   // a tensor field's axes have no names
            } else if (const auto* glyphs = scriptOf<Glyphs>(*source); glyphs && glyphs->field()) {
                domain = &glyphs->field()->domain;
                field = glyphs->field().get();
            } else if (const auto* glyphs = scriptOf<Glyphs>(*source); glyphs && glyphs->tensorField()) {
                domain = &glyphs->tensorField()->domain;
            } else if (const auto* grid = scriptOf<UnstructuredGrid>(*source); grid && grid->field()) {
                domain = &grid->field()->domain;    // nor an unstructured grid's
            }
            if (field) {
                names = field->axisNames;
                units = field->axisUnits;
            }
        }
        if (!domain) {
            return false;
        }
        for (int a = 0; a < 3; ++a) {
            if (!std::isfinite(domain->min[a]) || !std::isfinite(domain->max[a])) {
                return false;
            }
        }
        box = *domain;
        return true;
    }

    FontResource* VolumeAxes::font()
    {
        if (_givenFont) {
            return _givenFont;
        }
        if (_fontFile != _loadedFontFile) {
            // Read once for each file named, whether or not it could be.
            _loadedFontFile = _fontFile;
            _loadedFont.reset();
            Engine* engine = entity() ? entity()->findEngine() : nullptr;
            if (!_fontFile.empty() && engine && engine->graphicsDevice()) {
                if (auto loaded = loadBitmapFontResource(_fontFile, engine->graphicsDevice()); loaded && *loaded) {
                    _loadedFont.reset(*loaded);
                } else {
                    spdlog::warn("[volumeAxes] the font {} could not be read; the axes are drawn without text", _fontFile);
                }
            }
        }
        return _loadedFont.get();
    }

    CameraComponent* VolumeAxes::viewCamera()
    {
        Engine* engine = entity()->findEngine();
        if (_camera) {
            Entity* e = engine->entityById(_camera);
            return e ? e->findComponent<CameraComponent>() : nullptr;
        }
        // The one found before, while it is still there and on; else the first that is.
        if (Entity* e = _foundCamera ? engine->entityById(_foundCamera) : nullptr; e && e->enabled()) {
            if (auto* camera = e->findComponent<CameraComponent>(); camera && camera->enabled()) {
                return camera;
            }
        }
        _foundCamera = {};
        if (Entity* root = engine->root()) {
            for (CameraComponent* camera : root->findComponents<CameraComponent>()) {
                if (camera && camera->enabled() && camera->entity() && camera->entity()->enabled()) {
                    _foundCamera = camera->entity()->id();
                    return camera;
                }
            }
        }
        return nullptr;
    }

    void VolumeAxes::clear()
    {
        Engine* engine = entity() ? entity()->findEngine() : nullptr;
        if (Entity* group = engine && _group ? engine->entityById(_group) : nullptr) {
            group->destroy();   // and the text below it
        }
        _group = {};
        for (Axis& axis : _axes) {
            axis.labels.clear();
            axis.title = {};
        }
        _hasText = false;
    }

    void VolumeAxes::postUpdate(float /*dt*/)
    {
        if (!entity() || !entity()->findEngine()) {
            return;
        }
        Entity* source = nullptr;
        Domain3D box;
        std::array<std::string, 3> names, units;
        const bool has = sourceBox(source, box, names, units);

        Hash key;
        key.add(has);
        if (has) {
            for (int a = 0; a < 3; ++a) {
                key.add(box.min[a]);
                key.add(box.max[a]);
                key.add(names[a]);
                key.add(units[a]);
                key.add(_titles[a]);
            }
            key.add(_fontFile);
            key.add(_givenFont);
            key.add(_fontSize);
            key.add(_tickCount);
            key.add(_color.r);
            key.add(_color.g);
            key.add(_color.b);
            key.add(_color.a);
        }
        if (!_hasBuilt || key.value != _builtKey) {
            _builtKey = key.value;
            _hasBuilt = true;
            _shown = has;
            _box = has ? box : Domain3D{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
            build(names, units);
        }
        if (!_shown) {
            _edges = {-1, -1, -1};
            return;
        }
        draw(*source, viewCamera());
    }

    void VolumeAxes::build(const std::array<std::string, 3>& names, const std::array<std::string, 3>& units)
    {
        ++_buildCount;
        clear();
        for (int a = 0; a < 3; ++a) {
            _axes[a].scale = {};
            _captions[a].clear();
            _tickLabels[a].clear();
        }
        if (!_shown) {
            return;
        }
        Entity* e = entity();
        Engine* engine = e->findEngine();

        // The numbers and the words, which need nothing of the screen.
        static constexpr const char* kNames[3] = {"x", "y", "z"};
        for (int a = 0; a < 3; ++a) {
            _axes[a].scale = niceTicks(_box.min[a], _box.max[a], _tickCount);
            const std::string_view name = !_titles[a].empty() ? std::string_view(_titles[a])
                                        : !names[a].empty() ? std::string_view(names[a]) : std::string_view(kNames[a]);
            _captions[a] = axisCaption(name, units[a], _axes[a].scale.exponent);
            for (const auto& tick : _axes[a].scale.ticks) {
                if (!_tickLabels[a].empty()) _tickLabels[a] += ' ';
                _tickLabels[a] += tick.label;
            }
        }

        FontResource* face = font();
        if (!face) {
            return;
        }
        auto* screen = e->findComponent<ScreenComponent>();
        if (!screen) {
            screen = static_cast<ScreenComponent*>(e->addComponent<ScreenComponent>());
            if (!screen) {
                spdlog::warn("[volumeAxes] entity '{}' cannot have a screen component (the engine has no screen "
                             "system); the axes are drawn without text", e->name());
                return;
            }
            _ownsScreen = true;
        }
        screen->setScreenSpace(true);

        const auto element = [&](Entity* parent, const char* name, const ElementDesc& desc) -> ElementComponent* {
            auto* child = new Entity();
            child->setEngine(engine);
            child->setName(name);
            auto* made = static_cast<ElementComponent*>(child->addComponent<ElementComponent>());
            if (!made) {
                delete child;
                return nullptr;
            }
            made->setup(desc);
            parent->addChild(child);
            return made;
        };

        // Everything is below one group covering the screen; its children are placed from the
        // screen's bottom left corner, y up, by their centres.
        ElementComponent* group = element(e, "volumeAxes", {.type = ElementType::Group,
            .anchor = Vector4(0.0f, 0.0f, 1.0f, 1.0f), .pivot = Vector2(0.5f, 0.5f)});
        if (!group) {
            spdlog::warn("[volumeAxes] entity '{}' cannot have elements (the engine has no element system); the axes "
                         "are drawn without text", e->name());
            return;
        }
        Entity* parent = group->entity();
        _group = parent->id();

        const auto text = [&](const std::string& words, const float value) {
            Label label;
            label.value = value;
            ElementComponent* made = element(parent, "volumeAxesText", {.type = ElementType::Text,
                .anchor = Vector4(0.0f, 0.0f, 0.0f, 0.0f), .pivot = Vector2(0.5f, 0.5f)});
            if (!made) {
                return label;
            }
            made->setFontResource(face);
            made->setFontSize(_fontSize);
            made->setColor(_color);
            made->setText(words);
            const auto measure = made->measureLayout();
            label.entity = made->entity()->id();
            label.width = measure.width;
            label.height = std::max(measure.height, static_cast<float>(_fontSize));
            return label;
        };
        for (int a = 0; a < 3; ++a) {
            for (const auto& tick : _axes[a].scale.ticks) {
                _axes[a].labels.push_back(text(tick.label, static_cast<float>(tick.value)));
            }
            _axes[a].title = text(_captions[a], 0.5f * (_box.min[a] + _box.max[a]));
        }
        _hasText = true;
    }

    void VolumeAxes::draw(Entity& source, CameraComponent* camera)
    {
        Engine* engine = entity()->findEngine();
        const auto& scene = engine->scene();
        if (!scene) {
            return;
        }
        const Matrix4 world = source.worldTransform();
        const Vector3 lo = point(_box.min), hi = point(_box.max);
        const auto corner = [&](const int a, const float along, const int sb, const int sc) {
            float p[3];
            p[a] = along;
            p[(a + 1) % 3] = sb ? _box.max[(a + 1) % 3] : _box.min[(a + 1) % 3];
            p[(a + 2) % 3] = sc ? _box.max[(a + 2) % 3] : _box.min[(a + 2) % 3];
            return Vector3(p[0], p[1], p[2]);
        };
        const auto unit = [](const int a, const float sign) {
            return Vector3(a == 0 ? sign : 0.0f, a == 1 ? sign : 0.0f, a == 2 ? sign : 0.0f);
        };

        // The view: where the eye is in the box's own coordinates, and where points fall on the
        // screen.
        Entity* eyeEntity = camera ? camera->entity() : nullptr;
        const bool view = eyeEntity != nullptr;
        Vector3 eye, forward, eyeLocal;
        if (view) {
            const Matrix4 cameraWorld = eyeEntity->worldTransform();
            eye = cameraWorld.getTranslation();
            forward = (cameraWorld.transformPoint(Vector3(0.0f, 0.0f, -1.0f)) - eye).normalized();
            eyeLocal = world.inverse().transformPoint(eye);
        }
        const auto inFront = [&](const Vector3& p) { return (p - eye).dot(forward) > 1.0e-6f; };
        const auto onScreen = [&](const Vector3& p) {
            const Vector3 s = camera->worldToScreen(p);
            return Vector2(s.getX(), s.getY());
        };
        const float local[3] = {eyeLocal.getX(), eyeLocal.getY(), eyeLocal.getZ()};
        // Whether the box's face on the low (0) or high (1) side of an axis is turned to the eye.
        const auto faces = [&](const int axis, const int side) {
            return side ? local[axis] > _box.max[axis] : local[axis] < _box.min[axis];
        };

        const Color dim(_color.r * kBoxDim, _color.g * kBoxDim, _color.b * kBoxDim, _color.a);
        const float longest = std::max({hi.getX() - lo.getX(), hi.getY() - lo.getY(), hi.getZ() - lo.getZ()});
        const float tick = _tickLength * longest;
        const bool text = _hasText && view;
        // The text is placed from the screen's bottom left corner, y up; the camera's points are
        // counted from its top.
        float screenHeight = 0.0f;
        if (const auto* screen = entity()->findComponent<ScreenComponent>(); screen && screen->scale() > 0.0f) {
            screenHeight = screen->resolution().y / screen->scale();
        }
        setShown(engine, _group, text);

        for (int a = 0; a < 3; ++a) {
            const int b = (a + 1) % 3, c = (a + 2) % 3;
            const float mid = 0.5f * (_box.min[a] + _box.max[a]);

            // The edge: the low corner's, or the one of the outline lowest on the screen.
            int sb = 0, sc = 0;
            if (_placement == Placement::Outside && view) {
                float best = -std::numeric_limits<float>::max();
                for (int candidate = 0; candidate < 4; ++candidate) {
                    const int cb = candidate & 1, cc = candidate >> 1;
                    const Vector3 middle = world.transformPoint(corner(a, mid, cb, cc));
                    if (!inFront(middle)) {
                        continue;
                    }
                    // An edge of the outline lies between a face turned to the eye and one turned away.
                    const bool outline = faces(b, cb) != faces(c, cc);
                    const float score = onScreen(middle).y + (outline ? 1.0e6f : 0.0f);
                    if (score > best) {
                        best = score;
                        sb = cb;
                        sc = cc;
                    }
                }
            }
            _edges[a] = sb | (sc << 1);

            // Away from the box: along the face turned from the eye, so the ticks continue the
            // face that is seen; across the corner when that says nothing.
            const float signB = sb ? 1.0f : -1.0f, signC = sc ? 1.0f : -1.0f;
            Vector3 away;
            if (view && faces(b, sb) != faces(c, sc)) {
                away = faces(b, sb) ? unit(c, signC) : unit(b, signB);
            } else {
                away = (unit(b, signB) + unit(c, signC)) * 0.70710678f;
            }

            for (int candidate = 0; candidate < 4; ++candidate) {
                const int cb = candidate & 1, cc = candidate >> 1;
                const bool axis = cb == sb && cc == sc;
                if (axis || _showBox) {
                    scene->drawLine(world.transformPoint(corner(a, _box.min[a], cb, cc)),
                        world.transformPoint(corner(a, _box.max[a], cb, cc)), axis ? _color : dim);
                }
            }

            // Where a point of the axis and its tick's end fall on the screen, and from them the
            // way out of the box there.
            struct Placed { float x, y, width, height; };
            std::vector<Placed> placed;     // this axis's tick labels, in the camera's points
            const auto place = [&](const Label& label, const float along, const bool title) {
                if (!label.entity) {
                    return;
                }
                const Vector3 from = world.transformPoint(corner(a, along, sb, sc));
                const Vector3 to = world.transformPoint(corner(a, along, sb, sc) + away * tick);
                if (!text || !inFront(from) || !inFront(to)) {
                    setShown(engine, label.entity, false);
                    return;
                }
                const Vector2 start = onScreen(from), end = onScreen(to);
                float ux = end.x - start.x, uy = end.y - start.y;
                if (const float length = std::sqrt(ux * ux + uy * uy); length > 1.0e-3f) {
                    ux /= length;
                    uy /= length;
                } else {
                    ux = 0.0f;
                    uy = 1.0f;
                }
                // The label's centre: far enough along the way out for its box to clear the tick.
                float distance = kLabelGap + 0.5f * (std::abs(ux) * label.width + std::abs(uy) * label.height);
                float x = end.x + ux * distance, y = end.y + uy * distance;
                if (title) {
                    // And the title further, until it is clear of every tick label: on an axis
                    // that slants across the screen they do not sit in one row.
                    const auto clear = [&] {
                        return std::none_of(placed.begin(), placed.end(), [&](const Placed& other) {
                            return std::abs(x - other.x) < 0.5f * (label.width + other.width) + kLabelGap &&
                                   std::abs(y - other.y) < 0.5f * (label.height + other.height) + kLabelGap;
                        });
                    };
                    for (int step = 0; step < 400 && !clear(); ++step) {
                        distance += 2.0f;
                        x = end.x + ux * distance;
                        y = end.y + uy * distance;
                    }
                } else {
                    placed.push_back({x, y, label.width, label.height});
                }
                if (Entity* e = engine->entityById(label.entity)) {
                    e->setLocalPosition(x, screenHeight - y, 0.0f);
                    if (!e->enabled()) e->setEnabled(true);
                }
            };

            for (const auto& mark : _axes[a].scale.ticks) {
                const Vector3 at = corner(a, static_cast<float>(mark.value), sb, sc);
                if (tick > 0.0f) {
                    scene->drawLine(world.transformPoint(at), world.transformPoint(at + away * tick), _color);
                }
            }
            for (const Label& label : _axes[a].labels) {
                place(label, label.value, false);
            }
            place(_axes[a].title, mid, true);
        }
    }
}
