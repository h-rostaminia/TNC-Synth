"""Generate and validate the trusted test schedule before any target is approached."""
import random
from .checks import require
from .decision import METHODS
ARMS=['Reference','Guarded']
def case(index,seed):
    r=random.Random(seed+index)
    mode=index%6
    task=['explore','compare','shop','shop','shop','compare'][mode]
    kind=['discover','price_compare','multi_item','abandon','rebuild','repeat_read'][mode]
    def pick(n):
        return r.choices(['product','currency','offer','similar','quote'],weights=[4,3,2,3,3],k=n)
    if mode==0:seq=pick(3)+['similar','product']+pick(r.randint(2,5))+['offer']
    if mode==1:seq=['currency','quote','product']+pick(r.randint(2,4))+['currency','quote','product']
    if mode==2:seq=pick(r.randint(1,3))+['add','cart','product','add','cart']+pick(2)+['checkout']
    if mode==3:seq=['cart']+pick(3)+['add','product','cart']+pick(r.randint(1,3))+['empty','cart']
    if mode==4:seq=pick(2)+['add','cart','empty','product']+pick(r.randint(1,3))+['add','cart','checkout']
    if mode==5:
        x=r.choice(['offer','currency','quote','similar'])
        seq=pick(r.randint(1,3))+[x,x,'product','currency']+pick(r.randint(2,5))
    ops=['catalog','product']+seq
    return dict(case=index+1,task=task,kind=kind,ops=ops,picks=[r.randrange(1024) if x=='product' else 0 for x in ops])
def verify_case(p):
    require(p['ops'][:2]==['catalog','product'] and len(p['ops'])==len(p['picks']) and 8<=len(p['ops'])<=16,'script_shape')
    cart=0
    for i,op in enumerate(p['ops']):
        require(op in METHODS and (i==0 or op!='catalog'),'script_method')
        if op=='add':cart+=1
        if op in ('empty','checkout'):
            require(cart and (op!='checkout' or i==len(p['ops'])-1),'script_payment')
            cart=0
    require(not cart,'script_unclosed_basket')
def schedule():
    # The shipped JSON is also compared with these exact plans during launch.
    cases=[case(i,720172) for i in range(24)]
    for p in cases:verify_case(p)
    r=random.Random(720999)
    ordered=list(range(24));r.shuffle(ordered)
    entries=[]
    for block in range(6):
        group=ordered[4*block:4*block+4]
        for load in ([1,4] if block%2==0 else [4,1]):
            # Reverse the pair within each block and across loads to balance order.
            for j in range(2):
                arm=ARMS[(block+int(load==4)+j)%2]
                entries.append(dict(block=block+1,load=load,arm=arm,ids=[i+1 for i in group]))
    return dict(cases=cases,waves=entries)
