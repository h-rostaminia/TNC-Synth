"""Service-level decisions only. The scheduler authorizes the operation separately."""
from .checks import require
ARMS=['All','CartState','Exact1','Fixed3','Logit3']
CAT='productcatalogservice'
CART='cartservice'
ORDER='checkoutservice'
READ={CAT,'recommendationservice','adservice','shippingservice','currencyservice'}
DIRECT=READ|{CART,ORDER}
METHODS=dict(catalog='ListProducts',product='GetProduct',similar='ListRecommendations',currency='Convert',
             quote='GetQuote',offer='GetAds',add='AddItem',cart='GetCart',empty='EmptyCart',checkout='PlaceOrder')
def logits(model,task,step,method,obs,cart):
    values={'task='+task,'method='+method,'obs='+obs,'basket='+str(bool(cart)),'step='+str(step),'task_method='+task+'_'+method}
    indices=[i for i,f in enumerate(model['features']) if f in values]
    return {c:b+sum(w[i] for i in indices) for c,b,w in zip(model['classes'],model['intercept'],model['weights'])}
def suggest(arm,model,task,rows,cart):
    if len(rows)<2 or arm not in ('Logit3','Fixed3'):
        return []
    if arm=='Fixed3':
        return [CAT,'recommendationservice','currencyservice','shippingservice','adservice']
    scores=logits(model,task,len(rows),rows[-1]['method'],rows[-1]['obs'],cart)
    return sorted(READ,key=lambda k:(-scores[k],k))
def select(arm,previous,ranking,target,cart,step):
    require(arm in ARMS and target in DIRECT and previous<=DIRECT,'illegal_target')
    require(cart or target!=ORDER,'unapproved_checkout')
    if arm=='All':return set(DIRECT)
    if arm=='CartState':return set(DIRECT if cart else DIRECT-{ORDER})
    if arm=='Exact1' or step<2 or target in (CART,ORDER):return {target}
    require(set(ranking)==READ and len(ranking)==5,'ranker_output')
    if target in previous and previous<=READ:return set(previous)
    return {target}|set([s for s in ranking if s!=target][:2])
def after(arm,chosen):
    if arm not in ('All','CartState') and chosen & {CART,ORDER}:return set()
    return set(chosen)
