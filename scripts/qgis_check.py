"""Open a Nadir orthomosaic in QGIS (headless) and render it over OpenStreetMap.

Run with QGIS's own Python, e.g. on macOS:
  Q=/Applications/QGIS-LTR.app/Contents; R=$Q/Resources/python3.11
  PYTHONHOME=$Q/Frameworks PYTHONPATH=$R:$R/lib-dynload:$R/site-packages:$Q/Resources/python \
    $Q/MacOS/python3.12 scripts/qgis_check.py out/ortho.tif check.png
"""

import json
import sys

from qgis.core import (QgsApplication, QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsMapRendererParallelJob,
                       QgsMapSettings, QgsProject, QgsRasterLayer)
from qgis.PyQt.QtCore import QSize
from qgis.PyQt.QtGui import QColor

ortho_path, png = sys.argv[1], sys.argv[2]
app = QgsApplication([], False)
app.initQgis()
ortho = QgsRasterLayer(ortho_path, "ortho")
osm = QgsRasterLayer("type=xyz&url=https://tile.openstreetmap.org/{z}/{x}/{y}.png&zmax=19&zmin=0", "OSM", "wms")
web = QgsCoordinateReferenceSystem("EPSG:3857")
to_web = QgsCoordinateTransform(ortho.crs(), web, QgsProject.instance())
extent = to_web.transformBoundingBox(ortho.extent())
wgs = QgsCoordinateTransform(ortho.crs(), QgsCoordinateReferenceSystem("EPSG:4326"), QgsProject.instance())
center = wgs.transform(ortho.extent().center())
ortho.renderer().setOpacity(0.6)
settings = QgsMapSettings()
settings.setLayers([ortho, osm])
settings.setDestinationCrs(web)
settings.setExtent(extent.buffered(extent.width() * 0.25))
settings.setOutputSize(QSize(1400, 1000))
settings.setBackgroundColor(QColor(255, 255, 255))
job = QgsMapRendererParallelJob(settings)
job.start()
job.waitForFinished()
job.renderedImage().save(png)
print(json.dumps({"valid": ortho.isValid(), "osm_valid": osm.isValid(), "crs": ortho.crs().authid(),
                  "bands": ortho.bandCount(), "width": ortho.width(), "height": ortho.height(),
                  "center_lat_lon": [round(center.y(), 6), round(center.x(), 6)], "png": png}))
app.exitQgis()
