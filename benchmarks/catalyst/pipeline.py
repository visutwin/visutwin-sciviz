# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
"""Runs inside the simulation: what ParaView Live may take, and the parameters it may change."""

from paraview import catalyst
from paraview.simple import *

port, n, wanted = catalyst.get_args()
grid = exported = TrivialProducer(registrationName="grid")
if wanted == "slice":
    cut = exported = Slice(registrationName="slice", Input=grid, SliceType="Plane")
    cut.SliceType.Origin = [(int(n) - 1) / 2.0] * 3
    cut.SliceType.Normal = [0.0, 0.0, 1.0]
steering = CreateSteerableParameters("BenchmarkSteering")

options = catalyst.Options()
options.EnableCatalystLive = 1
options.CatalystLiveURL = "localhost:" + port


def catalyst_execute(info):
    exported.UpdatePipeline(info.time)   # the live link sends what is there, and updates nothing
    # ParaView sets the parameters to the simulation's own before each step, but does not push them.
    steering.UpdateVTKObjects()
    steering.UpdatePipeline()
