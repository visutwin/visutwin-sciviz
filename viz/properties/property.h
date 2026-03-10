//
// Inviwo-inspired typed property system for visualization nodes.
//
// Provides:
//   - Property          — abstract base with identifier, observer, serialization
//   - PropertyOwner     — mixin for objects that own properties
//   - OrdinalProperty<T>— clamped numeric (float, int, double, Vec3f, Vec4f)
//   - BoolProperty      — boolean toggle
//   - StringProperty    — text value
//   - EnumProperty<E>   — enumeration with display names
//   - TransferFunctionProperty — wraps TransferFunction1D
//
// Observer pattern:
//   When a property value changes, all registered callbacks are invoked.
//   If the property is owned by a PropertyOwner, the owner's
//   onPropertyChanged() is called, which (for DataflowNode subclasses)
//   calls bumpVersion() to trigger NetworkEvaluator re-evaluation.
//
// Usage:
//
//   class MyNode : public DataflowNode, public PropertyOwner {
//       FloatProperty scale_{"scale", "Scale", 1.0f, 0.1f, 10.0f};
//       Vec3Property  offset_{"offset", "Offset",
//                              {0,0,0}, {-10,-10,-10}, {10,10,10}};
//   public:
//       MyNode() {
//           addProperty(&scale_);
//           addProperty(&offset_);
//       }
//       AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override {
//           float s = scale_.get();
//           Vec3f o = offset_.get();
//           // ...
//       }
//   };
//

#pragma once

#include <algorithm>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <functional>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../data/transferFunction.h"
#include "../types/vectorTypes.h"

namespace vis
{

// Forward declarations
class Property;
class PropertyOwner;

// ═══════════════════════════════════════════════════════════════════════════
// PropertySemantics — hints for UI rendering
// ═══════════════════════════════════════════════════════════════════════════

enum class PropertySemantics
{
    Default,
    Color,        ///< RGB/RGBA color picker
    Angle,        ///< Degrees, circular widget
    Filename,     ///< File browser
    Directory,    ///< Directory browser
    Multiline,    ///< Multi-line text editor
    SpinBox,      ///< Numeric spinner
    Slider,       ///< Horizontal slider
    LogSlider     ///< Logarithmic slider
};

// ═══════════════════════════════════════════════════════════════════════════
// PropertyTraits — type-specific helpers for serialization and clamping
// ═══════════════════════════════════════════════════════════════════════════

namespace detail
{
    // ── Scalar traits (float, double, int) ───────────────────────────

    template <typename T>
    struct PropertyTraits
    {
        static T clamp(const T& v, const T& lo, const T& hi)
        {
            return std::clamp(v, lo, hi);
        }

        static bool equal(const T& a, const T& b) { return a == b; }

        static std::string toString(const T& v)
        {
            if constexpr (std::is_floating_point_v<T>) {
                std::ostringstream ss;
                ss.precision(8);
                ss << v;
                return ss.str();
            } else {
                return std::to_string(v);
            }
        }

        static T fromString(const std::string& s)
        {
            T result{};
            if constexpr (std::is_same_v<T, float>) {
                try { result = std::stof(s); } catch (...) {}
            } else if constexpr (std::is_same_v<T, double>) {
                try { result = std::stod(s); } catch (...) {}
            } else if constexpr (std::is_same_v<T, int>) {
                try { result = std::stoi(s); } catch (...) {}
            } else if constexpr (std::is_same_v<T, uint32_t>) {
                try { result = static_cast<uint32_t>(std::stoul(s)); } catch (...) {}
            }
            return result;
        }
    };

    // ── Vec3f traits ─────────────────────────────────────────────────

    template <>
    struct PropertyTraits<Vec3f>
    {
        static Vec3f clamp(const Vec3f& v, const Vec3f& lo, const Vec3f& hi)
        {
            return {std::clamp(v[0], lo[0], hi[0]),
                    std::clamp(v[1], lo[1], hi[1]),
                    std::clamp(v[2], lo[2], hi[2])};
        }

        static bool equal(const Vec3f& a, const Vec3f& b)
        {
            return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
        }

        static std::string toString(const Vec3f& v)
        {
            std::ostringstream ss;
            ss.precision(8);
            ss << v[0] << " " << v[1] << " " << v[2];
            return ss.str();
        }

        static Vec3f fromString(const std::string& s)
        {
            Vec3f r{0, 0, 0};
            std::istringstream ss(s);
            ss >> r[0] >> r[1] >> r[2];
            return r;
        }
    };

    // ── Vec4f traits ─────────────────────────────────────────────────

    template <>
    struct PropertyTraits<Vec4f>
    {
        static Vec4f clamp(const Vec4f& v, const Vec4f& lo, const Vec4f& hi)
        {
            return {std::clamp(v[0], lo[0], hi[0]),
                    std::clamp(v[1], lo[1], hi[1]),
                    std::clamp(v[2], lo[2], hi[2]),
                    std::clamp(v[3], lo[3], hi[3])};
        }

        static bool equal(const Vec4f& a, const Vec4f& b)
        {
            return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3];
        }

        static std::string toString(const Vec4f& v)
        {
            std::ostringstream ss;
            ss.precision(8);
            ss << v[0] << " " << v[1] << " " << v[2] << " " << v[3];
            return ss.str();
        }

        static Vec4f fromString(const std::string& s)
        {
            Vec4f r{0, 0, 0, 0};
            std::istringstream ss(s);
            ss >> r[0] >> r[1] >> r[2] >> r[3];
            return r;
        }
    };

    // ── Vec2f traits ─────────────────────────────────────────────────

    template <>
    struct PropertyTraits<Vec2f>
    {
        static Vec2f clamp(const Vec2f& v, const Vec2f& lo, const Vec2f& hi)
        {
            return {std::clamp(v[0], lo[0], hi[0]),
                    std::clamp(v[1], lo[1], hi[1])};
        }

        static bool equal(const Vec2f& a, const Vec2f& b)
        {
            return a[0] == b[0] && a[1] == b[1];
        }

        static std::string toString(const Vec2f& v)
        {
            std::ostringstream ss;
            ss.precision(8);
            ss << v[0] << " " << v[1];
            return ss.str();
        }

        static Vec2f fromString(const std::string& s)
        {
            Vec2f r{0, 0};
            std::istringstream ss(s);
            ss >> r[0] >> r[1];
            return r;
        }
    };

} // namespace detail

// ═══════════════════════════════════════════════════════════════════════════
// Property — Abstract base class
// ═══════════════════════════════════════════════════════════════════════════

class Property
{
public:
    using ChangeCallback = std::function<void(Property&)>;

    Property(std::string identifier, std::string displayName,
             PropertySemantics semantics = PropertySemantics::Default)
        : identifier_(std::move(identifier))
        , displayName_(std::move(displayName))
        , semantics_(semantics)
    {
    }

    virtual ~Property() = default;

    // Non-copyable (pointers are registered with owners)
    Property(const Property&) = delete;
    Property& operator=(const Property&) = delete;

    // ── Identity ─────────────────────────────────────────────────────

    [[nodiscard]] const std::string& identifier() const { return identifier_; }
    [[nodiscard]] const std::string& displayName() const { return displayName_; }
    void setDisplayName(const std::string& name) { displayName_ = name; }

    [[nodiscard]] PropertySemantics semantics() const { return semantics_; }
    void setSemantics(PropertySemantics s) { semantics_ = s; }

    // ── Visibility / Read-only ───────────────────────────────────────

    [[nodiscard]] bool visible() const { return visible_; }
    void setVisible(bool v) { visible_ = v; }

    [[nodiscard]] bool readOnly() const { return readOnly_; }
    void setReadOnly(bool r) { readOnly_ = r; }

    // ── Owner ────────────────────────────────────────────────────────

    [[nodiscard]] PropertyOwner* owner() const { return owner_; }
    void setOwner(PropertyOwner* o) { owner_ = o; }

    // ── Observer pattern ─────────────────────────────────────────────

    /// Register a callback invoked when the property value changes.
    void onChange(ChangeCallback cb)
    {
        callbacks_.push_back(std::move(cb));
    }

    // ── Serialization ────────────────────────────────────────────────

    /// Serialize the property value to a string.
    [[nodiscard]] virtual std::string serialize() const = 0;

    /// Deserialize the property value from a string.
    /// Returns true on success.
    virtual bool deserialize(const std::string& str) = 0;

    /// Return the type name (e.g., "float", "Vec3f", "bool").
    [[nodiscard]] virtual std::string typeName() const = 0;

protected:
    /// Call after value changes to notify observers and owner.
    void notifyChange();

private:
    std::string identifier_;
    std::string displayName_;
    PropertySemantics semantics_ = PropertySemantics::Default;
    bool visible_  = true;
    bool readOnly_ = false;
    PropertyOwner* owner_ = nullptr;
    std::vector<ChangeCallback> callbacks_;
};

// ═══════════════════════════════════════════════════════════════════════════
// PropertyOwner — Mixin for objects that own properties
// ═══════════════════════════════════════════════════════════════════════════

class PropertyOwner
{
public:
    virtual ~PropertyOwner() = default;

    /// Register a property with this owner.
    /// The property must outlive the owner (typically a member variable).
    void addProperty(Property* prop)
    {
        assert(prop);
        prop->setOwner(this);
        properties_.push_back(prop);
    }

    /// Remove a previously registered property.
    void removeProperty(Property* prop)
    {
        auto it = std::find(properties_.begin(), properties_.end(), prop);
        if (it != properties_.end()) {
            (*it)->setOwner(nullptr);
            properties_.erase(it);
        }
    }

    /// Look up a property by identifier.
    [[nodiscard]] Property* getProperty(const std::string& id) const
    {
        for (auto* p : properties_) {
            if (p->identifier() == id) return p;
        }
        return nullptr;
    }

    /// Look up and cast a property by identifier.
    template <typename T>
    [[nodiscard]] T* getPropertyAs(const std::string& id) const
    {
        return dynamic_cast<T*>(getProperty(id));
    }

    /// All registered properties.
    [[nodiscard]] const std::vector<Property*>& properties() const
    {
        return properties_;
    }

    /// Number of registered properties.
    [[nodiscard]] size_t propertyCount() const { return properties_.size(); }

    /// Called when any owned property changes its value.
    /// Override in subclasses for custom behavior (e.g., bumpVersion()).
    virtual void onPropertyChanged(Property& /*prop*/) {}

private:
    std::vector<Property*> properties_;
};

// ── Property::notifyChange() implementation (needs PropertyOwner) ────

inline void Property::notifyChange()
{
    for (auto& cb : callbacks_) {
        cb(*this);
    }
    if (owner_) {
        owner_->onPropertyChanged(*this);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// OrdinalProperty<T> — Clamped numeric property with range
// ═══════════════════════════════════════════════════════════════════════════

template <typename T>
class OrdinalProperty : public Property
{
    using Traits = detail::PropertyTraits<T>;

public:
    OrdinalProperty(std::string id, std::string displayName,
                    T value, T minValue, T maxValue,
                    T increment = T{},
                    PropertySemantics sem = PropertySemantics::Default)
        : Property(std::move(id), std::move(displayName), sem)
        , value_(Traits::clamp(value, minValue, maxValue))
        , minValue_(minValue)
        , maxValue_(maxValue)
        , increment_(increment)
    {
    }

    // ── Value access ─────────────────────────────────────────────────

    [[nodiscard]] const T& get() const { return value_; }

    void set(const T& value)
    {
        T clamped = Traits::clamp(value, minValue_, maxValue_);
        if (Traits::equal(clamped, value_)) return;
        value_ = clamped;
        notifyChange();
    }

    /// Implicit conversion for convenience: `float f = myFloatProp;`
    operator const T&() const { return value_; }

    // ── Range ────────────────────────────────────────────────────────

    [[nodiscard]] const T& minValue() const { return minValue_; }
    [[nodiscard]] const T& maxValue() const { return maxValue_; }
    [[nodiscard]] const T& increment() const { return increment_; }

    void setRange(const T& minVal, const T& maxVal)
    {
        minValue_ = minVal;
        maxValue_ = maxVal;
        // Re-clamp current value
        set(value_);
    }

    void setIncrement(const T& inc) { increment_ = inc; }

    // ── Serialization ────────────────────────────────────────────────

    [[nodiscard]] std::string serialize() const override
    {
        return Traits::toString(value_);
    }

    bool deserialize(const std::string& str) override
    {
        T val = Traits::fromString(str);
        set(val);
        return true;
    }

    [[nodiscard]] std::string typeName() const override
    {
        if constexpr (std::is_same_v<T, float>)    return "float";
        if constexpr (std::is_same_v<T, double>)   return "double";
        if constexpr (std::is_same_v<T, int>)      return "int";
        if constexpr (std::is_same_v<T, uint32_t>) return "uint32";
        if constexpr (std::is_same_v<T, Vec2f>)    return "Vec2f";
        if constexpr (std::is_same_v<T, Vec3f>)    return "Vec3f";
        if constexpr (std::is_same_v<T, Vec4f>)    return "Vec4f";
        return "ordinal";
    }

private:
    T value_;
    T minValue_;
    T maxValue_;
    T increment_;
};

// ── Convenience aliases ──────────────────────────────────────────────

using FloatProperty  = OrdinalProperty<float>;
using DoubleProperty = OrdinalProperty<double>;
using IntProperty    = OrdinalProperty<int>;
using UintProperty   = OrdinalProperty<uint32_t>;
using Vec2Property   = OrdinalProperty<Vec2f>;
using Vec3Property   = OrdinalProperty<Vec3f>;
using Vec4Property   = OrdinalProperty<Vec4f>;

// ═══════════════════════════════════════════════════════════════════════════
// BoolProperty
// ═══════════════════════════════════════════════════════════════════════════

class BoolProperty : public Property
{
public:
    BoolProperty(std::string id, std::string displayName, bool value = false)
        : Property(std::move(id), std::move(displayName))
        , value_(value)
    {
    }

    [[nodiscard]] bool get() const { return value_; }

    void set(bool value)
    {
        if (value == value_) return;
        value_ = value;
        notifyChange();
    }

    operator bool() const { return value_; }

    [[nodiscard]] std::string serialize() const override
    {
        return value_ ? "true" : "false";
    }

    bool deserialize(const std::string& str) override
    {
        if (str == "true" || str == "1") { set(true); return true; }
        if (str == "false" || str == "0") { set(false); return true; }
        return false;
    }

    [[nodiscard]] std::string typeName() const override { return "bool"; }

private:
    bool value_;
};

// ═══════════════════════════════════════════════════════════════════════════
// StringProperty
// ═══════════════════════════════════════════════════════════════════════════

class StringProperty : public Property
{
public:
    StringProperty(std::string id, std::string displayName,
                   std::string value = {},
                   PropertySemantics sem = PropertySemantics::Default)
        : Property(std::move(id), std::move(displayName), sem)
        , value_(std::move(value))
    {
    }

    [[nodiscard]] const std::string& get() const { return value_; }

    void set(const std::string& value)
    {
        if (value == value_) return;
        value_ = value;
        notifyChange();
    }

    operator const std::string&() const { return value_; }

    [[nodiscard]] std::string serialize() const override { return value_; }

    bool deserialize(const std::string& str) override
    {
        set(str);
        return true;
    }

    [[nodiscard]] std::string typeName() const override { return "string"; }

private:
    std::string value_;
};

// ═══════════════════════════════════════════════════════════════════════════
// EnumProperty<E> — Enumeration with display names
// ═══════════════════════════════════════════════════════════════════════════

template <typename E>
class EnumProperty : public Property
{
public:
    struct Option
    {
        E value;
        std::string displayName;
    };

    EnumProperty(std::string id, std::string displayName,
                 E initialValue, std::vector<Option> options)
        : Property(std::move(id), std::move(displayName))
        , value_(initialValue)
        , options_(std::move(options))
    {
    }

    // ── Value access ─────────────────────────────────────────────────

    [[nodiscard]] E get() const { return value_; }

    void set(E value)
    {
        if (value == value_) return;
        value_ = value;
        notifyChange();
    }

    /// Set by display name.  Returns false if the name is not found.
    bool setByName(const std::string& name)
    {
        for (const auto& opt : options_) {
            if (opt.displayName == name) {
                set(opt.value);
                return true;
            }
        }
        return false;
    }

    operator E() const { return value_; }

    // ── Options ──────────────────────────────────────────────────────

    [[nodiscard]] const std::vector<Option>& options() const { return options_; }

    void addOption(E value, const std::string& name)
    {
        options_.push_back({value, name});
    }

    /// Get the display name for the current value.
    [[nodiscard]] std::string currentDisplayName() const
    {
        for (const auto& opt : options_) {
            if (opt.value == value_) return opt.displayName;
        }
        return "";
    }

    /// Get the index of the current value in the options list.
    [[nodiscard]] int currentIndex() const
    {
        for (int i = 0; i < static_cast<int>(options_.size()); ++i) {
            if (options_[static_cast<size_t>(i)].value == value_) return i;
        }
        return -1;
    }

    /// Set by index in the options list.
    void setByIndex(int index)
    {
        if (index >= 0 && index < static_cast<int>(options_.size())) {
            set(options_[static_cast<size_t>(index)].value);
        }
    }

    // ── Serialization ────────────────────────────────────────────────

    [[nodiscard]] std::string serialize() const override
    {
        // Serialize as the display name (human-readable)
        return currentDisplayName();
    }

    bool deserialize(const std::string& str) override
    {
        return setByName(str);
    }

    [[nodiscard]] std::string typeName() const override { return "enum"; }

private:
    E value_;
    std::vector<Option> options_;
};

// ═══════════════════════════════════════════════════════════════════════════
// TransferFunctionProperty
// ═══════════════════════════════════════════════════════════════════════════

class TransferFunctionProperty : public Property
{
public:
    TransferFunctionProperty(
        std::string id, std::string displayName,
        TransferFunction1D value = TransferFunction1D{})
        : Property(std::move(id), std::move(displayName))
        , value_(std::move(value))
    {
    }

    // ── Value access ─────────────────────────────────────────────────

    [[nodiscard]] const TransferFunction1D& get() const { return value_; }

    void set(const TransferFunction1D& tf)
    {
        value_ = tf;
        notifyChange();
    }

    void set(TransferFunction1D&& tf)
    {
        value_ = std::move(tf);
        notifyChange();
    }

    operator const TransferFunction1D&() const { return value_; }

    /// Direct access for in-place modification (caller must call
    /// notifyChanged() when done).
    TransferFunction1D& getMutable() { return value_; }

    /// Call after in-place modification via getMutable().
    void notifyChanged() { notifyChange(); }

    // ── Stop manipulation shortcuts ──────────────────────────────────

    void addStop(float position, const Vec4f& color)
    {
        value_.addStop(position, color);
        notifyChange();
    }

    void clearStops()
    {
        value_.clear();
        notifyChange();
    }

    // ── Serialization ────────────────────────────────────────────────

    /// Serialize as "pos r g b a; pos r g b a; ..."
    [[nodiscard]] std::string serialize() const override
    {
        std::ostringstream ss;
        ss.precision(6);
        const auto& stops = value_.stops();
        for (size_t i = 0; i < stops.size(); ++i) {
            if (i > 0) ss << "; ";
            const auto& s = stops[i];
            ss << s.position << " "
               << s.color[0] << " " << s.color[1] << " "
               << s.color[2] << " " << s.color[3];
        }
        return ss.str();
    }

    bool deserialize(const std::string& str) override
    {
        TransferFunction1D tf;

        // Parse "pos r g b a; pos r g b a; ..."
        std::istringstream outer(str);
        std::string segment;
        while (std::getline(outer, segment, ';')) {
            std::istringstream ss(segment);
            float pos, r, g, b, a;
            if (ss >> pos >> r >> g >> b >> a) {
                tf.addStop(pos, {r, g, b, a});
            }
        }

        if (tf.stopCount() > 0) {
            set(std::move(tf));
            return true;
        }
        return false;
    }

    [[nodiscard]] std::string typeName() const override
    {
        return "TransferFunction1D";
    }

private:
    TransferFunction1D value_;
};

// ═══════════════════════════════════════════════════════════════════════════
// PropertyOwnerNode — Convenience base for nodes with properties
// ═══════════════════════════════════════════════════════════════════════════
//
// Combines DataflowNode + PropertyOwner, with automatic version bumping
// when any property changes.  Inherit from this instead of DataflowNode
// when your node uses the property system.
//
// Example:
//   class MyNode : public PropertyOwnerNode { ... };
//

class PropertyOwnerNode : public DataflowNode, public PropertyOwner
{
public:
    /// When a property changes, automatically bump the node version
    /// so that NetworkEvaluator detects the change.
    void onPropertyChanged(Property& /*prop*/) override
    {
        bumpVersion();
    }
};

} // namespace vis
