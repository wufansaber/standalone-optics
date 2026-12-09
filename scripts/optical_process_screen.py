"""Screen conventional spherical optics; axial thickness is not manufacturability.

Face separation is the minimum Euclidean distance between the two finished
axisymmetric face profiles, including an explicitly modeled front annulus.
Risk thresholds are declared engineering screens, not ISO or supplier limits.
"""
import argparse
import copy
from hashlib import sha256
import json
from math import sqrt, hypot, asin, degrees, isfinite
from pathlib import Path

TOL=1e-9

def thickness_limits(policy,diameter,surface):
    """Explicit diameter-scaled project floors; weaker local entries cannot win."""
    local=policy.get('by_front_surface',{}).get(str(surface),{})
    ct=max(float(policy.get('min_center_mm',0.)),float(local.get('min_center_mm',0.)))
    radial=max(float(policy.get('min_finished_mm',0.)),float(local.get('min_finished_mm',0.)))
    face=max(float(policy.get('min_face_separation_mm',radial)),float(local.get('min_face_separation_mm',radial)))
    profile=policy.get('diameter_scaled_thickness')
    if profile is not None:
        keys={'supported_min_diameter_mm','supported_max_diameter_mm','center_floor_mm','center_fraction',
            'face_floor_mm','face_fraction','diameter_break_mm','radial_floor_small_mm','radial_floor_large_mm'}
        if not isinstance(profile,dict) or set(profile)!=keys:raise ValueError('Incomplete/unknown diameter thickness profile')
        if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and isfinite(v) and v>0 for v in profile.values()):
            raise ValueError('Invalid diameter thickness profile values')
        if not profile['supported_min_diameter_mm']<=diameter<=profile['supported_max_diameter_mm']:
            raise ValueError('Lens OD outside the declared process profile range')
        ct=max(ct,profile['center_floor_mm'],profile['center_fraction']*diameter)
        face=max(face,profile['face_floor_mm'],profile['face_fraction']*diameter)
        radial=max(radial,profile['radial_floor_small_mm'] if diameter<profile['diameter_break_mm'] else profile['radial_floor_large_mm'])
    if not all(isfinite(v) and v>=0 for v in (ct,radial,face)):raise ValueError('Invalid thickness limit')
    return dict(min_center_mm=ct,min_finished_mm=radial,min_face_separation_mm=face)

def strengthen_policy(model,policy):
    result=copy.deepcopy(policy)
    if 'diameter_scaled_thickness' not in result:return result
    rows=model['surface_rows'];names=model['material_names'];cover=model.get('cover_surface_range',[0,0]);ann=model.get('front_annulus') or {}
    for i in range(len(rows)-1):
        if str(names[i+1]).upper() in ('AIR','VACUUM') or cover[0]-1<=i<cover[1]-1:continue
        rf=float(rows[i]['mechanical_radius_mm']);rb=float(rows[i+1]['mechanical_radius_mm'])
        if ann.get('optical_surface',ann.get('surface_number'))==i+1:rf=float(ann['outer_radius_mm'])
        local=result.setdefault('by_front_surface',{}).setdefault(str(i+1),{})
        if local.get('glass',names[i+1])!=names[i+1]:raise ValueError('Material override mismatch')
        local.update(thickness_limits(result,2*max(rf,rb),i+1));local['glass']=names[i+1]
    return result

def sag(c,r):
    if abs(c*r)>1+TOL:raise ValueError('Spherical profile outside domain')
    return c*r*r/(1+sqrt(max(0.,1-(c*r)**2)))

def point(zone,r):
    return (r,zone['z']+sag(zone['c'],r))

def nearest(p,zone):
    lo,hi=zone['lo'],zone['hi'];c=zone['c'];z=zone['z']
    options=[point(zone,lo),point(zone,hi)]
    if c==0:
        options.append((min(hi,max(lo,p[0])),z))
    else:
        R=1/c;centre=z+R;length=hypot(p[0],p[1]-centre)
        if length:
            q=(abs(R)*p[0]/length,centre+abs(R)*(p[1]-centre)/length)
            if lo-TOL<=q[0]<=hi+TOL and R*(q[1]-centre)<=TOL:
                options.append(q)
    q=min(options,key=lambda q:hypot(p[0]-q[0],p[1]-q[1]))
    return hypot(p[0]-q[0],p[1]-q[1]),q

def face_separation(front,rear):
    choices=[]
    for a in front:
        for b in rear:
            for r in (a['lo'],a['hi']):
                p=point(a,r);d,q=nearest(p,b);choices.append((d,p,q))
            for r in (b['lo'],b['hi']):
                q=point(b,r);d,p=nearest(q,a);choices.append((d,p,q))
    # For coaxial circles, interior common normals lie on the axis or the
    # circles are concentric. Endpoint-to-arc projections cover both cases.
    return min(choices,key=lambda x:x[0])

def screen(model,policy=None):
    policy=policy or {};rows=model['surface_rows'];z=model['vertices_mm'];names=model['material_names']
    types=model.get('surface_types',['STANDARD']*len(rows))
    if len(rows)!=len(z) or len(names)!=len(rows)+1 or len(types)!=len(rows):
        raise ValueError('Inconsistent surface/vertex/material arrays')
    if model.get('surface_model_data') or model.get('front_annuli'):
        raise ValueError('Unsupported optical or mechanical profile data')
    if not all(isfinite(float(v)) for v in z):raise ValueError('Nonfinite vertex')
    cover=model.get('cover_surface_range',[0,0]);ann=model.get('front_annulus') or {}
    ann_surface=ann.get('optical_surface',ann.get('surface_number'))
    add=float(policy.get('blank_diameter_add_mm',1.))
    configured_ratio=policy.get('process_min_abs_radius_over_diameter')
    ratio=float(configured_ratio) if configured_ratio is not None else .7
    edge_floor=float(policy.get('min_optical_edge_reserve_mm',0.))
    ca_ratio_limit=float(policy.get('max_clear_to_mechanical_diameter_ratio',1.))
    if not isfinite(ca_ratio_limit) or not 0<ca_ratio_limit<=1:raise ValueError('Invalid CA/OD limit')
    if not all(isfinite(v) for v in (add,ratio,edge_floor)) or add<=0 or ratio<=0 or edge_floor<0:
        raise ValueError('Invalid process policy')
    elements=[];faces={};problems=[];warnings=[]
    for i in range(len(rows)-1):
        if str(names[i+1]).upper() in ('AIR','VACUUM') or int(cover[0])-1<=i<int(cover[1])-1:continue
        local=policy.get('by_front_surface',{}).get(str(i+1),{})
        if local.get('glass',names[i+1])!=names[i+1]:raise ValueError('Material override mismatch')
        required=float(local.get('min_face_separation_mm',policy.get('min_face_separation_mm',
            local.get('min_finished_mm',policy.get('min_finished_mm',0.)))))
        if not isfinite(required) or required<0:raise ValueError('Invalid face separation floor')
        rf=float(rows[i]['mechanical_radius_mm']);rb=float(rows[i+1]['mechanical_radius_mm'])
        cf=float(rows[i].get('curvature_mm_inv',0.));cb=float(rows[i+1].get('curvature_mm_inv',0.))
        if not all(isfinite(v) for v in (rf,rb,cf,cb)) or min(rf,rb)<=0:
            raise ValueError('Invalid mechanical contour; optical CA is not an OD fallback')
        for j in (i,i+1):
            if types[j] not in ('STANDARD','SPHERE','PLANE') or any(
                float(rows[j].get(k,0.) or 0.)!=0 for k in ('conic','conic_constant')) or any(
                rows[j].get(k) for k in ('aspheric_coefficients','even_coefficients')):
                raise ValueError('Non-spherical profile is unsupported')
        special=ann_surface==i+1
        if special:
            cut=float(ann.get('start_radius_mm',ann.get('cutoff_radius_mm')));rf=float(ann['outer_radius_mm'])
            if not 0<cut<rf or abs(rb-rf)>1e-8:raise ValueError('Incomplete annulus contour')
            if abs(float(ann['axial_plane_z_mm'])-z[i]-sag(cf,cut))>1e-8:
                raise ValueError('Annulus is not continuous')
            front=[dict(lo=0.,hi=cut,z=z[i],c=cf),dict(lo=cut,hi=rf,z=float(ann['axial_plane_z_mm']),c=0.)]
        else:
            if abs(rf-rb)>1e-8:raise ValueError('Unequal face radii need a full stepped contour')
            front=[dict(lo=0.,hi=rf,z=z[i],c=cf)]
        rear=[dict(lo=0.,hi=rb,z=z[i+1],c=cb)]
        common=min(rf,rb);tests={0.,common}
        if special and cut<common:tests.add(cut)
        axial=min(z[i+1]+sag(cb,r)-(float(ann['axial_plane_z_mm']) if special and r>=cut else z[i]+sag(cf,r)) for r in tests)
        # Monotonic axial thickness on each zone: positive endpoints exclude
        # intersecting arcs, which endpoint-to-arc distance alone cannot detect.
        if axial<=0:raise ValueError('Intersecting/nonpositive finished glass profile')
        distance,p,q=face_separation(front,rear)
        limits=thickness_limits(policy,2*max(rf,rb),i+1)
        required=max(required,limits['min_face_separation_mm'])
        # Confirm that the shortest witness crosses the actual glass, rather
        # than an exterior cavity. This screen never calls an exterior gap a
        # verified wall thickness.
        interior=True
        for k in range(1,64):
            t=k/64;r=p[0]+t*(q[0]-p[0]);zz=p[1]+t*(q[1]-p[1])
            fz=float(ann['axial_plane_z_mm']) if special and r>=cut else z[i]+sag(cf,r)
            bz=z[i+1]+sag(cb,r)
            if zz<fz-1e-8 or zz>bz+1e-8:interior=False;break
        item=dict(front_surface=i+1,back_surface=i+2,glass=names[i+1],
            finished_diameter_mm=2*max(rf,rb),CT_mm=z[i+1]-z[i],
            minimum_axial_face_separation_mm=axial,
            minimum_face_separation_mm=distance,shortest_witness_crosses_glass=interior,
            witness_front_r_z_mm=p,witness_back_r_z_mm=q,
            declared_finished_floor_mm=required,
            effective_thickness_limits_mm=limits,
            center_thickness_over_diameter=(z[i+1]-z[i])/(2*max(rf,rb)),
            face_separation_over_diameter=distance/(2*max(rf,rb)),
            meniscus_same_curvature_sign=cf*cb>0,
            face_floor_basis='explicit min_face_separation_mm, else conservative reuse of declared min_finished_mm; no universal thickness default',
            normal_thickness_status=('fail' if interior and distance+TOL<required else ('pass' if interior else 'unverified')),
            special_front_annulus=special)
        elements.append(item)
        if item['CT_mm']+TOL<limits['min_center_mm']:problems.append(dict(kind='diameter_scaled_center_thickness',**item))
        if axial+TOL<limits['min_finished_mm']:problems.append(dict(kind='diameter_scaled_radial_thickness',**item))
        if item['normal_thickness_status']!='pass':problems.append(dict(kind='face_separation',**item))
        for j,radius in ((i,rf),(i+1,rb)):
            if j in faces:continue
            row=rows[j];c=float(row.get('curvature_mm_inv',0.));is_special=ann_surface==j+1
            processing_radius=float(ann.get('start_radius_mm',ann.get('cutoff_radius_mm'))) if is_special else radius+add/2
            optical_zone_radius=float(ann.get('start_radius_mm',ann.get('cutoff_radius_mm'))) if is_special else radius
            ca=float(row['aperture_radius_mm']);R=abs(1/c) if c else None
            if not isfinite(ca) or ca<=0 or ca>optical_zone_radius+TOL:
                raise ValueError('CA is invalid or exceeds finished spherical zone')
            domain=(c==0 or abs(c*processing_radius)<=1+TOL)
            rd=R/(2*processing_radius) if R else None
            angle=degrees(asin(min(1.,abs(c*processing_radius)))) if c and domain else (0. if not c else None)
            face=dict(surface=j+1,radius_mm=1/c if c else None,
                evaluated_processing_diameter_mm=2*processing_radius,
                processing_diameter_basis='spherical zone only; annulus transition/tool overrun undefined' if is_special else 'trial blank OD',
                abs_R_over_processing_D=rd,maximum_surface_normal_angle_deg=angle,
                spherical_domain_pass=domain,optical_CA_diameter_mm=2*ca,
                usable_zone_to_CA_radial_reserve_mm=optical_zone_radius-ca,
                required_optical_edge_reserve_mm=edge_floor,
                clear_to_mechanical_diameter_ratio=ca/radius,
                maximum_clear_to_mechanical_diameter_ratio=ca_ratio_limit,
                deep_curvature_risk=bool(rd is not None and rd<ratio),
                curvature_hard_limit_explicitly_configured=configured_ratio is not None,
                zero_optical_edge_reserve=optical_zone_radius-ca<=TOL)
            faces[j]=face
            if face['deep_curvature_risk']:warnings.append(dict(kind='deep_curvature_experience_warning',**face))
            if not domain or (configured_ratio is not None and face['deep_curvature_risk']) or face['zero_optical_edge_reserve'] or optical_zone_radius-ca+TOL<edge_floor or ca/radius>ca_ratio_limit+TOL:
                problems.append(dict(kind='surface_processing_risk',**face))
    if not elements:raise ValueError('No non-cover lens intervals found')
    if ann:
        problems.append(dict(kind='unverified_special_profile',surface=ann_surface,
            detail='Piecewise spherical/flat annulus has no confirmed transition, tool overrun, fixture, centering or inspection route; it cannot act as a manufacturing escape.'))
    return dict(scope=policy.get('scope','常规同轴球面折射元件保守加工筛查，非ISO/供方能力判定'),
        status='blocked' if problems else 'screen_pass',manufacturing_screen_eligible=not problems,
        manufacturing_eligible=not problems,manufacturing_release=False,
        nominal_axial_thickness_is_not_manufacturability=True,
        risk_ratio_used=ratio,risk_ratio_is_engineering_screen_not_universal_standard=True,
        elements=elements,surfaces=list(faces.values()),blocking_findings=problems,warnings=warnings,
        assembly_status='unverified',final_acceptance=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('--policy',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    raw=a.model.read_bytes();policy=json.loads(a.policy.read_text(encoding='utf-8')) if a.policy else {}
    try:result=screen(json.loads(raw.decode('utf-8-sig')),policy)
    except (KeyError,TypeError,ValueError,OverflowError) as e:
        result=dict(status='unverified',reason=str(e),manufacturing_eligible=False,manufacturing_screen_eligible=False)
    result.update(model_path=str(a.model.resolve()),model_sha256=sha256(raw).hexdigest(),script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status=result['status'],reason=result.get('reason'),thin_faces=[dict(front_surface=e['front_surface'],distance_mm=e['minimum_face_separation_mm'],axial_mm=e['minimum_axial_face_separation_mm']) for e in result.get('elements',[]) if e['normal_thickness_status']=='fail'],deep_surfaces=[e['surface'] for e in result.get('surfaces',[]) if e['deep_curvature_risk']],zero_reserve_surfaces=[e['surface'] for e in result.get('surfaces',[]) if e['zero_optical_edge_reserve']]),ensure_ascii=True))
    raise SystemExit(0 if result['manufacturing_eligible'] else 2)

if __name__=='__main__':main()
