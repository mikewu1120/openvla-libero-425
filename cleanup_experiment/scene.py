"""Local task asset: wider basket so the original plate fits through its opening."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from robosuite.models.objects import MujocoXMLObject
from libero.libero.envs.base_object import register_object

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'LIBERO/libero/libero/assets/stable_scanned_objects/basket'

def build_asset():
 tree=ET.parse(SOURCE/'basket.xml')
 for e in tree.iter():
  if e.get('file'):e.set('file',(SOURCE/e.get('file')).as_posix())
  # Basket walls use rotated box axes; scale uniformly for physically consistent meshes.
  for key in ['pos','size','scale']:
   if e.get(key):e.set(key,' '.join(str(float(v)*1.6) for v in e.get(key).split()))
 tree.write(ROOT/'basket_large.xml',encoding='utf-8')

@register_object
class CleanupBasket(MujocoXMLObject):
 def __init__(self,name='basket_1'):
  build_asset()
  super().__init__(str(ROOT/'basket_large.xml'),name=name,joints=[dict(type='free',damping=.0005)],obj_type='all',duplicate_collision_geoms=False)
  self.category_name='cleanup_basket';self.rotation=(np.pi/2,np.pi/2);self.rotation_axis='x'
  self.object_properties={'vis_site_names':{}}
