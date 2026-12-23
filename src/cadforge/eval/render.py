"""Рендер STL в PNG без окна."""

from __future__ import annotations

import math
from pathlib import Path

import vtkmodules.vtkRenderingOpenGL2  # noqa: F401  # включает рендер OpenGL
from vtkmodules.vtkCommonCore import vtkCommand  # noqa: F401  # порядок загрузки VTK
from vtkmodules.vtkFiltersCore import vtkFeatureEdges, vtkPolyDataNormals
from vtkmodules.vtkIOGeometry import vtkSTLReader
from vtkmodules.vtkIOImage import vtkPNGWriter
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkRenderWindow,
    vtkWindowToImageFilter,
)

_COLOR = (0.45, 0.60, 0.78)
_FEATURE_ANGLE = 25


def render_stl(
    stl_path: str | Path,
    png_path: str | Path,
    *,
    size: int = 480,
    direction: tuple[float, float, float] = (1.0, -1.4, 1.0),
) -> None:
    """Рисует деталь в параллельной проекции. direction — откуда смотрит камера."""
    reader = vtkSTLReader()
    reader.SetFileName(str(stl_path))
    normals = vtkPolyDataNormals()
    normals.SetInputConnection(reader.GetOutputPort())
    normals.SetFeatureAngle(_FEATURE_ANGLE)
    edges = vtkFeatureEdges()
    edges.SetInputConnection(reader.GetOutputPort())
    edges.SetFeatureAngle(_FEATURE_ANGLE)
    edges.ColoringOff()

    renderer = vtkRenderer()
    renderer.SetBackground(1, 1, 1)
    for source, color in ((normals, _COLOR), (edges, (0.1, 0.1, 0.1))):
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(source.GetOutputPort())
        mapper.ScalarVisibilityOff()
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetAmbient(0.25)
        actor.GetProperty().SetLineWidth(1.5)
        renderer.AddActor(actor)

    window = vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetMultiSamples(8)
    window.SetSize(size, size)
    window.AddRenderer(renderer)
    camera = renderer.GetActiveCamera()
    camera.ParallelProjectionOn()
    camera.SetFocalPoint(0, 0, 0)
    camera.SetPosition(*direction)
    vertical = math.hypot(direction[0], direction[1]) < 1e-6
    camera.SetViewUp(*((0, 1, 0) if vertical else (0, 0, 1)))
    renderer.ResetCamera()
    window.Render()

    image = vtkWindowToImageFilter()
    image.SetInput(window)
    image.ReadFrontBufferOff()
    writer = vtkPNGWriter()
    writer.SetFileName(str(png_path))
    writer.SetInputConnection(image.GetOutputPort())
    writer.Write()
    window.Finalize()
