import json, re
from collections import Counter
from pathlib import Path

CODES = set('fall_height slip_trip caught_in_machine struck_by_lifting electrical_energy drowning_inundation fire_explosion confined_space chemical_exposure thermal_weather other'.split())
L = {1:'최하',2:'하',3:'중',4:'상',5:'최상'}
S = {1:'소',2:'중',3:'대',4:'최대'}

def risk_grade(n):
    for upper, grade in [(3,'매우낮음'),(6,'낮음'),(8,'보통'),(12,'약간높음'),(15,'높음'),(20,'매우높음')]:
        if n <= upper: return grade
    raise ValueError('Invalid risk score')

def calculate_risk_level(likelihood, severity):
    if type(likelihood) is not int or likelihood not in L or type(severity) is not int or severity not in S:
        raise ValueError('Invalid likelihood/severity')
    r = likelihood * severity
    return {'likelihood':{'grade':L[likelihood],'score':likelihood}, 'severity':{'grade':S[severity],'score':severity}, 'risk':{'grade':risk_grade(r),'score':r}}

def unique_pairs(pairs):
    result = {}
    for k,v in pairs:
        if k in result: raise ValueError('Duplicate JSON key: '+k)
        result[k]=v
    return result

def reject_constant(x):
    raise ValueError('Nonfinite JSON: '+x)

def parse_prediction(raw):
    if isinstance(raw,dict): return raw
    raw = raw.strip()
    raw = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw, flags=re.I).strip()
    obj=json.loads(raw,object_pairs_hook=unique_pairs,parse_constant=reject_constant)
    if not isinstance(obj,dict): raise ValueError('Expected JSON object')
    return obj

def retrieve_references(code, law_ids, mapping):
    # Conservative filter: retain only model-suggested IDs observed for this hazard in training.
    # Frequency is not a legal applicability check; never add an article solely from frequency.
    candidates=mapping.get(code,{})
    if not isinstance(law_ids,list): raise ValueError('law_ids must be a list')
    result=[]
    for law in law_ids:
        if isinstance(law,str) and law in candidates and law not in result:
            result.append(law)
    return [{'kind':'law','id':law} for law in result[:3]]

def checked_text(value, limit):
    if not isinstance(value,str) or not value.strip() or len(value.strip())>limit:
        raise ValueError('Missing or oversized text')
    return value.strip()

def build_report(raw, image_id, mapping):
    p=parse_prediction(raw)
    status=p['status']; hazards=p['hazards']
    if not isinstance(hazards,dict): raise ValueError('hazards must be an object')
    out={'schema_version':'1.0','image_id':image_id,'status':status,'hazards':{}}
    if status=='no_visible_hazard':
        if hazards: raise ValueError('Conflicting hazard status')
        out['scene_evidence']=checked_text(p['scene_evidence'],240)
    elif status=='hazard':
        if not 1<=len(hazards)<=3 or not set(hazards)<=CODES: raise ValueError('Invalid hazard codes/count')
        for code,h in hazards.items():
            out['hazards'][code]={'evidence':checked_text(h['evidence'],240),'prevention':checked_text(h['prevention'],480),'risk_level':calculate_risk_level(h['likelihood'],h['severity']),'references':retrieve_references(code,h.get('law_ids',[]),mapping)}
    else: raise ValueError('Invalid status')
    validate_prediction(out)
    return out

def validate_prediction(p):
    assert p['schema_version']=='1.0' and re.fullmatch('[0-9a-f]{32}',p['image_id']), 'Invalid ID/version'
    base={'schema_version','image_id','status','hazards'}
    h=p['hazards']; assert isinstance(h,dict)
    if p['status']=='no_visible_hazard':
        assert set(p)==base|{'scene_evidence'} and not h
        checked_text(p['scene_evidence'],240)
    else:
        assert p['status']=='hazard' and set(p)==base and 1<=len(h)<=3 and set(h)<=CODES
        for v in h.values():
            assert set(v)=={'evidence','prevention','risk_level','references'}
            checked_text(v['evidence'],240); checked_text(v['prevention'],480)
            r=v['risk_level']; assert r==calculate_risk_level(r['likelihood']['score'],r['severity']['score'])
            refs=v['references']; assert isinstance(refs,list) and len(refs)<=3
            for ref in refs:
                assert set(ref)=={'kind','id'} and ref['kind']=='law' and re.fullmatch(r'OSH-\d+(?:-\d+)*',ref['id'])
            assert len({ref['id'] for ref in refs})==len(refs)
    assert len(json.dumps(p,ensure_ascii=False,allow_nan=False).encode('utf-8'))<=1048576
    return True

def save_submission(reports,path,expected_ids):
    expected_ids=list(expected_ids); ids=[r['image_id'] for r in reports]
    if len(ids)!=len(set(ids)) or len(expected_ids)!=len(set(expected_ids)) or set(ids)!=set(expected_ids): raise ValueError('ID coverage mismatch')
    for r in reports: validate_prediction(r)
    with Path(path).open('w',encoding='utf-8',newline='\n') as f:
        for r in reports: f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
