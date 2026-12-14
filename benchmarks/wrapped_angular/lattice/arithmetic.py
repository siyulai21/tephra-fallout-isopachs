"""Independent dyadic intersections, comparisons and exact direction guard."""
from fractions import Fraction as Q
import math
import numpy as np

SCENARIOS=("rounded","dyadic","real")
LEVELS=(.5,1.,8.,32.)
EPS=1e-9
SCALE=1<<160


def sign(x):
    if x<0: return -1
    if x>0: return 1
    assert x==0
    return 0


def log2_bounds(terms=90):
    lo=sum(Q(2,(2*j+1)*3**(2*j+1)) for j in range(terms))
    first=Q(2,(2*terms+1)*3**(2*terms+1))
    return lo,lo+first*Q(9,8)


def directed(x,greater):
    """First binary64 >= x for greater, or last <= x otherwise."""
    y=float(x)
    if greater:
        if Q(y)<x:
            y=math.nextafter(y,math.inf)
        assert Q(math.nextafter(y,-math.inf))<x<=Q(y)
    else:
        if Q(y)>x:
            y=math.nextafter(y,-math.inf)
        assert Q(y)<=x<Q(math.nextafter(y,math.inf))
    return y


def cutoffs(index,scenario,is_truth):
    """Nominal, definite, possible. Includes equality."""
    nominal=math.log(LEVELS[index]) if is_truth else .5
    direction=1 if is_truth else -1
    if scenario=="rounded":
        return nominal,nominal+direction*EPS,nominal-direction*EPS
    if scenario=="dyadic":
        endpoints=(Q(nominal),Q(nominal))
        eps=Q(EPS)
    else:
        assert scenario=="real"
        factor=(-1,0,3,5)[index]
        endpoints=tuple(factor*x for x in log2_bounds()) if is_truth else (Q(1,2),Q(1,2))
        eps=Q(1,10**9)
    values=[]
    for d in (0,direction,-direction):
        a,b=(directed(x+d*eps,is_truth) for x in endpoints)
        if a!=b:
            raise ArithmeticError("Unable to resolve binary64 threshold")
        values.append(a)
    return tuple(values)


CUTS={(i,s,t):cutoffs(i,s,t) for i in range(4) for s in SCENARIOS for t in (True,False)}


def predicates(values,index,is_truth):
    assert np.isfinite(values).all() and values.dtype==np.float64
    masks={}
    valid=np.zeros(len(values),bool)
    flip={}
    op=np.greater_equal if is_truth else np.less_equal
    level=CUTS[index,"rounded",is_truth][0]
    near=abs(values-level)<=EPS
    for route in SCENARIOS:
        mask=tuple(op(values,x) for x in CUTS[index,route,is_truth])
        nominal,definite,possible=masks[route]=mask
        assert np.all(definite<=nominal) and np.all(nominal<=possible)
        valid|=nominal!=masks["rounded"][0]
        flip[route]=definite!=possible
        valid|=flip[route]
    return masks,near,flip,valid|near


class Weights:
    """An array of dyadic costs represented by rows of exact base-2**32 digits."""
    def __init__(self,weight):
        assert 0<len(weight)<=8192 and all(math.isfinite(x) and x>0 for x in weight)
        numer,denom=zip(*(float(x).as_integer_ratio() for x in weight))
        self.d=max(denom)
        assert all(self.d%d==0 for d in denom)
        self.tokens=tuple(n*(self.d//d) for n,d in zip(numer,denom,strict=True))
        maxbits=max(self.tokens).bit_length()
        limbs=range(0,maxbits,32)
        self.mat=np.array([[x>>j&0xffffffff for x in self.tokens] for j in limbs],dtype=np.uint64)
        self.shifts=tuple(limbs)
        assert self.area(np.ones(len(weight),bool))==sum(self.tokens)

    def area(self,membership):
        assert membership.dtype==np.bool_ and membership.shape==(len(self.tokens),)
        partial=np.sum(self.mat,axis=1,dtype=np.uint64,where=membership)
        assert np.all(partial<=len(membership)*0xffffffff)
        return sum(int(n)<<j for n,j in zip(partial,self.shifts,strict=True))


def overlap(cost,u,v):
    a,b,c=u
    x,y,z=v
    denominator=cost.area(a|x)
    if not denominator:
        raise ArithmeticError("Empty union")
    nominal=Q(cost.area(a&x),denominator)
    if np.array_equal(b,c) and np.array_equal(y,z):
        return (nominal,)*3
    lower=Q(cost.area(b&y),cost.area(c|z))
    definite=cost.area(b|y)
    upper=min(Q(1),Q(cost.area(c&z),definite)) if definite else Q(1)
    assert 0<=lower<=nominal<=upper<=1
    return nominal,lower,upper


def overlaps(cost,u,v):
    out={}
    for route in SCENARIOS:
        if route!="rounded" and all(np.array_equal(x,y)
            for dims in (u,v) for x,y in zip(dims[route],dims["rounded"],strict=True)):
            out[route]=out["rounded"]
        else:
            out[route]=overlap(cost,u[route],v[route])
    return out


def difference(x,y):
    a,b,c=x
    u,v,w=y
    return a-u,b-w,c-v


def exact_mean(vals):
    """Sign and binary64 display of an average. Enclosure width <= 2^-160."""
    assert len(vals)>0
    lower=upper=0
    for value in vals:
        q,r=divmod(value.numerator*SCALE,value.denominator)
        lower+=q
        upper+=q+int(r!=0)
    assert 0<=upper-lower<=len(vals)
    if lower>0 or upper<0:
        return sign(lower), (lower+upper)/(2*SCALE*len(vals)),False
    answer=sum(vals,Q(0))/len(vals)
    assert Q(lower,SCALE*len(vals))<=answer<=Q(upper,SCALE*len(vals))
    return sign(answer),float(answer),True


def controls():
    w=np.ones(10)
    truth=np.ones(10,bool)
    positions=np.arange(10)
    area=Weights(w)
    first=overlap(area,(truth,)*3,(positions<7,)*3)
    second=overlap(area,(truth,)*3,(positions<9,)*3)
    other=overlap(area,(truth,)*3,(positions<8,)*3)
    assert first==(Q(7,10),)*3 and second==(Q(9,10),)*3 and other==(Q(8,10),)*3
    values=[difference(a,other)[0] for a in (first,second)]
    assert exact_mean(values)==(0,0.,True)
    native=(.7-.8+.9-.8)/2
    native_pairs=((.7-.8)+(.9-.8))/2
    assert native_pairs<0
    assert exact_mean([Q(1,2**202)])[0]==1
    assert exact_mean([Q(-1,2**202)])[0]==-1
    assert exact_mean([Q(1,5),Q(-3,7)])[0]==-1
    extra=Weights(np.full(8192,float(2**51+123.)))
    assert extra.area(np.ones(8192,bool))==8192*(2**51+123)
    z=Weights([math.ulp(0.),1.,math.nextafter(1.,-math.inf),1e200])
    assert Q(z.area(np.array([True,True,True,False])),z.d)==Q(math.ulp(0.))+1+Q(math.nextafter(1.,-math.inf))
    counts=dict(near_outside_xor=0,xor_outside_near=0,dyadic_changed=0,real_changed=0)
    for idx in range(4):
        for truth in (True,False):
            sample=np.array(sorted({math.nextafter(value,side)
                for route in SCENARIOS for value in CUTS[idx,route,truth]
                for side in [-math.inf,value,math.inf]}))
            g,near,flip,check=predicates(sample,idx,truth)
            counts["near_outside_xor"]+=int(np.sum(near&~flip["rounded"]))
            counts["xor_outside_near"]+=int(np.sum(~near&flip["rounded"]))
            real=log2_bounds()
            for route in ("dyadic","real"):
                changed=np.logical_or.reduce([m!=n for m,n in zip(g["rounded"],g[route],strict=True)])
                assert np.all(check|~changed)
                counts[route+"_changed"]+=int(sum(changed))
                if route=="dyadic":
                    level=Q(CUTS[idx,"rounded",truth][0])
                    epsilon=Q(EPS)
                else:
                    level=(-1,0,3,5)[idx]*sum(real)/2 if truth else Q(1,2)
                    epsilon=Q(1,10**9)
                for j,x in enumerate(sample):
                    diff=Q(float(x))-level if truth else level-Q(float(x))
                    assert tuple(bool(array[j]) for array in g[route])==(diff>=0,diff>=epsilon,diff>=-epsilon)
    assert all(counts.values())
    return dict(binary_signed_change=native_pairs,direct_binary_change=native,
                exact_signed_change=0,**counts)
