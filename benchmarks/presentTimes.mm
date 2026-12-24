// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers

#include "presentTimes.h"

#include <chrono>
#include <mutex>
#include <stdexcept>

#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>

struct bench::PresentTimes::State
{
    std::mutex mutex;
    std::vector<int64_t> times;
};

namespace
{
    std::shared_ptr<bench::PresentTimes::State> watching;   // one layer in this program

    /// presentedTime is on CACurrentMediaTime()'s clock.
    int64_t toSteady(const CFTimeInterval time)
    {
        const auto steady = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        return steady - static_cast<int64_t>((CACurrentMediaTime() - time) * 1e9);
    }
}

// The engine takes its drawables itself, so the layer it was given is made one of these.
@interface VisuTwinBenchTimedLayer : CAMetalLayer
@end

@implementation VisuTwinBenchTimedLayer
- (id<CAMetalDrawable>)nextDrawable
{
    id<CAMetalDrawable> drawable = [super nextDrawable];
    if (drawable) {
        const auto state = watching;
        size_t index = 0;
        {
            const std::lock_guard lock(state->mutex);
            index = state->times.size();
            state->times.push_back(-1);
        }
        [drawable addPresentedHandler:^(id<MTLDrawable> shown) {
            const int64_t at = shown.presentedTime > 0.0 ? toSteady(shown.presentedTime) : 0;
            const std::lock_guard lock(state->mutex);
            state->times[index] = at;
        }];
    }
    return drawable;
}
@end

bench::PresentTimes::PresentTimes(void* metalLayer) : _state(std::make_shared<State>())
{
    CAMetalLayer* layer = (__bridge CAMetalLayer*)metalLayer;
    // Only a plain layer: another subclass's behaviour would be lost.
    if (!layer || object_getClass(layer) != [CAMetalLayer class]) throw std::runtime_error("no plain CAMetalLayer to watch");
    watching = _state;
    object_setClass(layer, [VisuTwinBenchTimedLayer class]);
}

size_t bench::PresentTimes::acquired() const
{
    const std::lock_guard lock(_state->mutex);
    return _state->times.size();
}

std::vector<int64_t> bench::PresentTimes::times() const
{
    const std::lock_guard lock(_state->mutex);
    return _state->times;
}
