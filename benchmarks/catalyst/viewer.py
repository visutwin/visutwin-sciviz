# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
"""The benchmark's receiver as a ParaView Live client. visutwin-insitu-benchmark runs it in pvpython.

It polls without a pause, where the ParaView application does every 100 ms: the simulation waits for
an answer at each step, so this shows the link at its best.
"""

import json
import os
import random
import sys
import time

from paraview import live, servermanager
from paraview.modules.vtkRemotingCore import vtkProcessModule
from paraview.simple import *
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkLogger

PATIENCE = 120.0
now = time.monotonic_ns   # the clock of the simulation's steady_clock, on Linux


class Viewer:
    def __init__(self, run):
        self.run = run
        self.name = "slice" if run["transport"] == "catalyst-slice" else "grid"
        self.arrivals, self.frames, self.checks = [], [], []
        self.data = self.view = None
        self.closed = False
        self.error = None
        self.updates = 0
        LoadPlugin(os.path.join(os.path.dirname(os.path.abspath(__file__)), "steering.xml"), remote=False, ns=globals())
        self.network = vtkProcessModule.GetProcessModule().GetNetworkAccessManager()
        self.link = live.ConnectToCatalyst("localhost", int(run["channel"]))
        self.link.AddObserver("UpdateEvent", self.updated)
        self.link.AddObserver("ConnectionClosedEvent", self.ended)
        self.pump(lambda: self.steering() is not None)
        self.data = self.link.CreateExtract("sources", self.name, 0)
        self.pump(lambda: self.updates >= 2)
        if run["scenario"] == "display":
            self.prepare()

    def ended(self, *_):
        self.closed = True

    def pump(self, condition, may_close=False):
        deadline = time.monotonic() + PATIENCE
        while not condition():
            if self.error:
                raise self.error
            if self.closed:
                if may_close:
                    return
                raise RuntimeError("the simulation went away")
            if time.monotonic() > deadline:
                raise RuntimeError("nothing came in time")
            self.network.ProcessEvents(1)

    def steering(self):
        proxies = self.link.GetInsituProxyManager()
        return proxies.GetProxy("sources", "SteeringParameters") if proxies else None

    def change(self, request, value, marker, control):
        proxy = self.steering()
        for i, x in enumerate((request, value, marker)):
            proxy.GetProperty("Request").SetElement(i, float(x))
        proxy.GetProperty("Control").SetElement(0, control)
        proxy.UpdateVTKObjects()
        # What marks the link's state as changed; it goes out after the next step's data.
        self.link.GetInsituProxyManager().InvokeEvent("ModifiedEvent")
        if self.run["transport"] == "catalyst-early":
            self.link.PushUpdatedStates()   # with the answer to the next step instead

    def dataset(self):
        data = self.data.GetClientSideObject().GetOutputDataObject(0) if self.data else None
        while data is not None and data.IsA("vtkCompositeDataSet"):
            data = data.GetPartition(0) if data.IsA("vtkPartitionedDataSet") else data.GetBlock(0)
        return data

    def updated(self, *_):
        try:
            self.take(now())
        except Exception as error:   # VTK would only print it
            self.error = self.error or error

    def take(self, arrived):
        data = self.dataset()
        fields = data.GetFieldData() if data else None
        if not fields or not fields.GetArray("step"):
            return
        self.updates += 1
        step, request = (int(fields.GetArray(name).GetValue(0)) for name in ("step", "request"))
        if step < 0:
            return
        self.arrivals.append([step, request, arrived, arrived])
        if self.view:
            begin = now()
            Render(self.view)
            self.view.GetRenderWindow().WaitForCompletion()
            self.frames.append([len(self.frames), "live", begin, step, request, now(), 0])
            if self.run["captures"] and request > 0:
                self.checks.append((request, self.centre()))
        if self.run["delayMs"]:
            time.sleep(self.run["delayMs"] / 1000)

    def prepare(self):
        """As insituDisplayViewer.cpp: a slice through the middle, in gray from 0 to 2."""
        source = servermanager._getPyProxy(self.data)
        n = self.run["n"]
        self.view = CreateRenderView(ViewSize=[1280, 720], Background=[0, 0, 0], UseColorPaletteForBackground=0,
                                     OrientationAxesVisibility=0, CameraParallelProjection=1)
        if self.name == "grid":
            source = Slice(Input=source, SliceType="Plane")
            source.SliceType.Origin = [(n - 1) / 2] * 3
            source.SliceType.Normal = [0, 0, 1]
        shown = Show(source, self.view)
        ColorBy(shown, ("POINTS", "field"))
        shown.LookupTable = GetColorTransferFunction("field")
        shown.LookupTable.RGBPoints = [0, 0, 0, 0, 2, 1, 1, 1]
        shown.LookupTable.ColorSpace = "RGB"
        shown.LookupTable.AutomaticRescaleRangeMode = "Never"
        shown.Ambient, shown.Diffuse = 1, 0
        self.view.CameraFocalPoint = [(n - 1) / 2] * 3
        self.view.CameraPosition = [(n - 1) / 2, (n - 1) / 2, 4 * n]
        self.view.CameraParallelScale = 0.55 * n
        Render(self.view)

    def centre(self):
        image = self.view.CaptureWindow(1)
        width, height, _ = image.GetDimensions()
        x0, _, y0, _, z0, _ = image.GetExtent()
        return image.GetScalarComponentAsDouble(x0 + width // 2, y0 + height // 2, z0, 1)

    def steer(self):
        run, rows = self.run, []
        dice = random.Random(run["id"])
        self.pump(lambda: len(self.arrivals) >= 2 and self.arrivals[-1][0] >= run["warmup"])
        for i in range(run["requests"]):
            # At a random phase of the step, answering the simulation meanwhile.
            a, b = self.arrivals[-2:]
            until = now() + dice.random() * (b[3] - a[3])
            self.pump(lambda: now() >= until)
            sent, revision = now(), i + 1
            self.change(revision, 1.0 + 0.01 * i, (i + 1) % 2, 1)
            self.pump(lambda: self.arrivals[-1][1] >= revision)
            first = next(x for x in self.arrivals if x[1] >= revision)
            frame = next((f for f in self.frames if f[4] >= revision), [0] * 7)
            rows.append([i, revision, sent, 0, 0, 0, first[0], first[2], first[3], frame[2], frame[5], 0])
        self.change(run["requests"], 1.0, 0, 2)
        return rows

    def check(self):
        """That what arrived is what was sent, and that the frames show it."""
        if self.view and len(self.checks) < self.run["requests"]:
            raise RuntimeError("frames were not checked")
        for request, green in self.checks:
            if (green >= 192) != (request % 2 == 1) or 64 < green < 192:
                raise RuntimeError(f"the frame of request {request} shows {green}")
        import numpy
        n = self.run["n"]
        sent = numpy.fromfile(f"{self.run['captures']}/run{self.run['id']}.raw", numpy.float32).reshape(n, n, n)
        data = self.dataset()
        got = vtk_to_numpy(data.GetPointData().GetArray("field"))
        if self.name == "grid":
            same = numpy.array_equal(got.reshape(n, n, n), sent)
        else:   # n is even: halfway between two layers
            points = numpy.rint(vtk_to_numpy(data.GetPoints().GetData())).astype(int)
            middle = (sent[n // 2 - 1] + sent[n // 2]) / 2
            same = len(got) == n * n and numpy.allclose(got, middle[points[:, 1], points[:, 0]], rtol=1e-5, atol=1e-6)
        if not same:
            raise RuntimeError("the field that arrived is not the one sent")

    def receive(self):
        self.change(0, 1.0, 0, 1)
        rows = self.steer() if self.run["requests"] else []
        self.pump(lambda: False, may_close=True)
        if self.error:
            raise self.error
        if self.run["captures"]:
            self.check()
        result = {"steering": rows, "arrivals": self.arrivals, "frames": self.frames, "received": len(self.arrivals)}
        if self.view:
            window = self.view.GetRenderWindow()
            lines = [x.strip() for x in window.ReportCapabilities().splitlines() if "renderer string" in x]
            result["display"] = f"{window.GetClassName()}, off screen, {' '.join(lines)}"
        return result


def main():
    vtkLogger.SetStderrVerbosity(vtkLogger.VERBOSITY_ERROR)   # the reader warns at every step
    run, path = json.loads(sys.argv[-2]), sys.argv[-1]
    try:
        result = Viewer(run).receive()
    except Exception as error:
        result = {"error": f"viewer: {type(error).__name__}: {error}"}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f)
    sys.stdout.flush()
    os._exit(1 if "error" in result else 0)   # past ParaView's teardown of a closed link


main()
