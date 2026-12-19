"""Restrict one already-owned CNP from one sensitive destination down to its original DNS rule.
All tests and removal are part of one JSON Patch. No retry with weaker conditions."""
from .policy_check import compile_candidate
from .checks import require, LABEL
from .decision import CART,ORDER
def validate_owner(obj,lab,slot):
    m=obj['metadata']
    require(lab.uid and slot.uid and m.get('uid')==slot.uid and m.get('namespace')==lab.ns and
            m.get('name')==slot.name+'-out' and m.get('labels',{}).get(LABEL)==lab.run,'close_owner')
    require(obj['spec']['endpointSelector']['matchLabels']=={'k8s:app':slot.name} and not obj.get('specs'),'close_selector')
def build(obj,lab,slot):
    validate_owner(obj,lab,slot)
    m=obj['metadata'];spec=obj['spec'];rules=spec['egress']
    require(type(m.get('generation')) is int and m['generation']>0 and len(rules)==2,'prior_not_single')
    dns=rules[0]['toEndpoints'][0]['matchLabels']; ep=rules[1]['toEndpoints'][0]['matchLabels']
    require(dns.get('k8s:k8s-app')=='kube-dns' and dns.get('k8s:io.kubernetes.pod.namespace')=='kube-system','close_dns')
    require(set(slot.active) in ({CART},{ORDER}) and ep.get('k8s:app') in slot.active and ep.get('k8s:io.kubernetes.pod.namespace')==lab.ns,'close_not_sensitive')
    expected=compile_candidate(lab.cat['grpc'],slot.active,lab.ns)['spec']
    require(rules==expected['egress'] and set(spec['endpointSelector'])=={'matchLabels'},'close_rule_shape')
    field=LABEL.replace('~','~0').replace('/','~1')
    checks=[('/metadata/uid',slot.uid),('/metadata/name',slot.name+'-out'),('/metadata/namespace',lab.ns),
      ('/metadata/labels/'+field,lab.run),('/metadata/generation',m['generation']),('/spec',spec)]
    return [dict(op='test',path=k,value=v) for k,v in checks]+[dict(op='remove',path='/spec/egress/1')]
