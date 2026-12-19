"""Static check only. No Kubernetes operation in this module."""
import hashlib
import itertools
import json

NSKEY = "k8s:io.kubernetes.pod.namespace"

def compile_candidate(specs, selected, ns='tnc-r5-example'):
    chosen = sorted(set(selected))
    if not set(chosen) <= specs.keys():
        raise ValueError("unrecognized backend")
    def endpoint(labels,ports):
        return {"toEndpoints":[{"matchLabels":labels}],
                "toPorts":[{"ports":[{"port":str(p),"protocol":t} for p,t in ports]}]}
    rules = [endpoint({NSKEY:"kube-system","k8s:k8s-app":"kube-dns"},
                      [(53,"UDP"),(53,"TCP")])]
    for name in chosen:
        # Keep each endpoint paired with its own destination port.
        rules.append(endpoint({NSKEY:ns,"k8s:app":name},[(specs[name]["target_port"],"TCP")]))
    return {"apiVersion":"cilium.io/v2","kind":"CiliumNetworkPolicy",
            "metadata":{"namespace":ns,"name":"tnc-r5-agent-outbound"},
            "spec":{"endpointSelector":{"matchLabels":{"k8s:app":"tnc-r5-agent"}},"egress":rules}}

def require(value):
    if not value:
        raise ValueError("static policy check failed")

def check_catalog(source):
    table=source['grpc']
    names=sorted(table)
    # Independent reference, read from the pinned release service and deployment definitions.
    ports={"adservice":(9555,9555),"cartservice":(7070,7070),"checkoutservice":(5050,5050),
           "currencyservice":(7000,7000),"emailservice":(5000,8080),"paymentservice":(50051,50051),
           "productcatalogservice":(3550,3550),"recommendationservice":(8080,8080),
           "shippingservice":(50051,50051)}
    require({n:(v["service_port"],v["target_port"]) for n,v in table.items()}==ports)
    require(sum(len(x['methods']) for x in table.values())==15)
    seen=set()
    for r in range(len(names)+1):
        for chosen in itertools.combinations(names,r):
            doc=compile_candidate(table,chosen)
            require(doc==compile_candidate(table,list(reversed(chosen))+list(chosen)))
            require(doc['spec']['endpointSelector']=={'matchLabels':{'k8s:app':'tnc-r5-agent'}})
            ns=doc['metadata']['namespace']
            found=set()
            for rule in doc['spec']['egress']:
                require(set(rule)=={'toEndpoints','toPorts'})
                for ep in rule['toEndpoints']:
                    labels=ep['matchLabels']
                    namespace=labels[NSKEY]
                    lab='k8s:k8s-app' if namespace=='kube-system' else 'k8s:app'
                    require(set(labels)=={NSKEY,lab})
                    for block in rule['toPorts']:
                        for p in block['ports']:
                            found.add((namespace,labels[lab],int(p['port']),p['protocol']))
            wanted={(ns,n,ports[n][1],'TCP') for n in chosen}
            wanted.update(('kube-system','kube-dns',53,t) for t in ('TCP','UDP'))
            require(found==wanted)
            seen.add(hashlib.sha256(json.dumps(doc,sort_keys=True).encode()).digest())
    require(len(seen)==512)
    try:
        compile_candidate(table,['redis-cart'])
    except ValueError:
        pass
    else:
        raise ValueError('support service accepted')
    apps=list(table.values())+list(source['support'].values())
    return {'version':source['tag'],'catalog_size':len(names),'rpc_methods':15,
            'subset_specs_checked':len(seen),'cluster_policies_applied':0,
            'requests_mcpu':sum(x['request_mcpu'] for x in apps),
            'requests_MiB':sum(x['request_MiB'] for x in apps),
            'request_scope':'9 gRPC backends plus Redis, excluding agent and system overhead'}
