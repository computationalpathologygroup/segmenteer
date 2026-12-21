"""Prepare classified tissue reference without modifying original GeoJSON."""
import hashlib
import math
from collections import Counter
import shapely
from shapely.geometry import shape, mapping
from shapely.ops import unary_union
from segmenteer.metrics.supervised import prepare_reference

POLICY = 'classified tissue union minus hole union; invalid polygons repaired in memory with GEOS MakeValid linework; clip to slide; preserve interior rings; reject empty or unknown classes'

def geometry_hash(g):
    return hashlib.sha256(shapely.to_wkb(shapely.normalize(g), byte_order=1)).hexdigest()

def polygon_parts(g, discarded):
    if g.is_empty:
        return []
    if g.geom_type == 'Polygon':
        return [g]
    if hasattr(g, 'geoms'):
        return [p for child in g.geoms for p in polygon_parts(child, discarded)]
    discarded[g.geom_type] += 1
    return []

def classified_reference(data, *, image_size=None, mpp=None):
    if not isinstance(data, dict) or data.get('type') != 'FeatureCollection' or not isinstance(data.get('features'), list):
        raise ValueError('Expected GeoJSON FeatureCollection')
    groups={'tissue': [], 'hole': []}
    repairs=[]
    for i, feature in enumerate(data['features']):
        cls = feature.get('properties', {}).get('classification', {})
        name = cls.get('name') if isinstance(cls, dict) else None
        if name not in groups:
            raise ValueError(f'Feature {i}: expected explicit tissue or hole classification, got {name!r}')
        g=shape(feature['geometry'])
        if g.geom_type not in ('Polygon','MultiPolygon') or g.is_empty:
            raise ValueError(f'Feature {i}: empty or nonpolygon annotation')
        if not g.is_valid:
            original=g
            reason=shapely.is_valid_reason(g)
            result=shapely.make_valid(g, method='linework')
            discarded=Counter()
            parts=polygon_parts(result, discarded)
            if not parts:
                raise ValueError(f'Feature {i}: repair produced no polygonal area ({reason})')
            g=unary_union(parts)
            repairs.append({'feature_index':i,'classification':name,'invalidity_reason':reason,'original_geometry_type':original.geom_type,'make_valid_geometry_type':result.geom_type,'repaired_geometry_type':g.geom_type,'original_area_diagnostic_px2':float(original.area) if math.isfinite(original.area) else None,'repaired_area_px2':float(g.area),'original_geometry_sha256':geometry_hash(original),'repaired_geometry_sha256':geometry_hash(g),'discarded_nonpolygon_components':dict(discarded),'polygon_component_count':len(parts)})
        if g.is_empty or not g.is_valid or g.geom_type not in ('Polygon','MultiPolygon') or not math.isfinite(g.area) or g.area <= 0:
            raise ValueError(f'Feature {i}: unusable polygon after preparation')
        groups[name].append(g)
    if not groups['tissue']:
        raise ValueError('No classified tissue polygons')
    t=unary_union(groups['tissue']); h=unary_union(groups['hole'])
    # Use the original reference function on the unchanged document for the
    # compatibility path, preserving its exact union/clipping operations.
    legacy_compatible=not repairs and not groups['hole']
    if legacy_compatible:
        ref=prepare_reference(data,image_size=image_size,mpp=mpp)
    else:
        target=t.difference(h) if groups['hole'] else t
        if target.is_empty or not target.is_valid or target.geom_type not in ('Polygon','MultiPolygon'):
            raise ValueError('Empty or invalid tissue after hole subtraction')
        ref=prepare_reference({'type':'FeatureCollection','features':[{'type':'Feature','properties':{},'geometry':mapping(target)}]},image_size=image_size,mpp=mpp)
    if ref.geometry.is_empty or not ref.geometry.is_valid:
        raise ValueError('Empty or invalid reference after clipping')
    meta={'annotation_repaired':bool(repairs),'annotation_repair_method':'make_valid_linework','annotation_feature_count':len(data['features']),'annotation_tissue_feature_count':len(groups['tissue']),'annotation_hole_feature_count':len(groups['hole']),'annotation_repaired_feature_count':len(repairs),'annotation_repaired_feature_indices':[r['feature_index'] for r in repairs],'annotation_repair_details':repairs,'annotation_hole_area_px2':float(h.area),'annotation_hole_outside_tissue_area_px2':float(h.difference(t).area),'annotation_hole_subtracted_area_px2':float(h.intersection(t).area),'reference_geometry_sha256':geometry_hash(ref.geometry),'shapely_version':shapely.__version__,'geos_version':shapely.geos_version_string,'legacy_reference_compatible':legacy_compatible}
    return ref,meta
