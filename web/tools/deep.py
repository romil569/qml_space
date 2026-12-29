"""Turns each original photo into a gas picture, a depth and edge map, a star list and a gallery copy.

Usage: python deep.py <folder with the original downloads> <id>     (needs numpy, scipy and Pillow)
The photos and their sources are listed in web/src/deep.ts. The depth is an estimate for looks, not a measurement.
"""
import sys,os,numpy as np
from PIL import Image,ImageOps
from scipy import ndimage as nd
Image.MAX_IMAGE_PIXELS=None
D=sys.argv[1].rstrip('/')+'/';ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','public')+'/';O=ROOT+'deep/'
# file, crop(l,t,r,b fractions), kind, black level
S=dict(
 cliffs=(D+'cliffs.png',None,'cliffs',.03),pillars=(D+'pillars.png',(0,.03,1,.90),'pillars',.03),ring=(D+'ring.png',None,'shell',.05),tarantula=(D+'tarantula.png',None,'bowl',.05),
 orion=(D+'heic0601a.jpg',None,'bowl',.05),helix=(D+'heic0307a.jpg',None,'shell',.06),quintet=(D+'quintet4k.png',None,'group',.05),andromeda=(D+'heic2501a.jpg',None,'disc',.05),
 sombrero=(D+'opo0328a.jpg',None,'edge',.035),whirlpool=(D+'heic0506a.jpg',None,'disc',.05),deep=(D+'deep.png',None,'field',.05),xdf=(D+'heic1214a.jpg',None,'field',.05),centre=(D+'gc.jpg',None,'gas',.05))
lin=lambda a:np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4); enc=lambda a:np.where(a<=.0031308,a*12.92,1.055*np.clip(a,1e-9,None)**(1/2.4)-.055)
sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def fbm(h,w,seed,base=4):
    r=np.random.default_rng(seed);o=np.zeros((h,w));a=.5
    for k in range(6):
        n=base*2**k;g=r.random((max(2,round(n*h/max(h,w)))+3,max(2,round(n*w/max(h,w)))+3));o+=a*nd.zoom(g,(h/(g.shape[0]-2),w/(g.shape[1]-2)),order=1)[:h,:w];a*=.5
    return (o-o.min())/(o.max()-o.min())
def main(i):
    f,crop,kind,bl=S[i];im=Image.open(f);im.draft('RGB',(8200,8200)) if f.endswith('jpg') else None;im=im.convert('RGB')
    # gallery: the whole original, only resized
    G=ROOT+'gallery/';os.makedirs(G,exist_ok=True)
    g=ImageOps.contain(im,(3200,2400),Image.LANCZOS) if max(im.size)>3200 else im;g.save(G+i+'.webp',quality=84,method=4);ImageOps.fit(im,(480,320),Image.LANCZOS).save(G+i+'_s.webp',quality=78)
    if crop:im=im.crop(tuple(int(c*s) for c,s in zip(crop,im.size*2)))
    if i=='andromeda':im=ImageOps.expand(ImageOps.contain(im,(4096,4096),Image.LANCZOS),(0,330))
    W=4096;im=ImageOps.contain(im,(W,W),Image.LANCZOS);w,h=im.size;a=np.asarray(im,dtype=np.float32)/255;L=a.max(2)
    if i=='andromeda': # blank steps along the rim of the mosaic: continue the light softly from the nearest real pixels
        q=4;sa=a[::q,::q];bad=nd.binary_dilation(nd.binary_opening(sa.max(2)<.012,iterations=1),iterations=8);dist,ix=nd.distance_transform_edt(bad,return_indices=True);ok=(~bad).astype(np.float32);f0=np.zeros_like(sa);wt=0
        base=nd.gaussian_filter(sa*ok[...,None],(5,5,0))/(nd.gaussian_filter(ok,5)[...,None]+1e-3);near=base[ix[0],ix[1]]
        near=nd.gaussian_filter(near,(12,80,0));near=near*np.array([.55,.6,.75])**(1-np.exp(-dist/22))[...,None]*np.exp(-(dist/34)**1.6)[...,None]*(1+(fbm(*bad.shape,9,14)-.5)*np.clip(dist/20,0,1)*1.3)[...,None]
        gy,gx=np.mgrid[0:1:bad.shape[0]*1j,0:1:bad.shape[1]*1j];near=near*(1-sm(.62,1.0,np.hypot((gx-.47)/.46,(gy-.54+.0*gx)*bad.shape[0]/bad.shape[1]/.125)))[...,None]
        up=lambda m:np.asarray(Image.fromarray(m.astype(np.float32)).resize((w,h),Image.BICUBIC));m=np.clip(up(nd.gaussian_filter(bad.astype(np.float32),2.5)),0,1)[...,None];m=np.maximum(m,up(bad.astype(np.float32))[...,None]>.4)
        a=np.clip(a*(1-m)+np.dstack([up(near[...,c]) for c in range(3)])*m,0,1).astype(np.float32);L=a.max(2)
    # small stars: compact peaks standing well above their surroundings
    stars=np.zeros((0,7),np.float32);gas=a
    if kind not in('field','group'):
        r=max(3,round(max(w,h)/420));sm_=nd.uniform_filter(L,3);bg=nd.minimum_filter(L,2*r+1);bg=nd.maximum_filter(bg,2*r+1);res=L-bg
        pk=(nd.maximum_filter(sm_,2*r+1)==sm_)&(res>.2);lb,cn=nd.label(nd.binary_dilation(pk,iterations=2));cc=np.array(nd.center_of_mass(pk,lb,range(1,cn+1))).round().astype(int);y,x=cc[:,0],cc[:,1];ok=(x>3)&(y>3)&(x<w-4)&(y<h-4);y,x=y[ok],x[ok]
        ring=np.max([L[np.clip(y+int(r*1.6*np.sin(t)),0,h-1),np.clip(x+int(r*1.6*np.cos(t)),0,w-1)] for t in np.linspace(0,2*np.pi,9)[:-1]],0)
        ok=(L[y,x]-ring)>.13;y,x=y[ok],x[ok];amp=(res[y,x]);o=np.argsort(-amp)[:8000];y,x,amp=y[o],x[o],amp[o]
        m=np.zeros((h,w),bool);m[y,x]=1;m=nd.maximum_filter(m,2*r+1)&(res>.05)
        # fill each star with the smoothed gas around it
        s=2;small=a[::s,::s];ms=~m[::s,::s];k=r;ww=nd.gaussian_filter(ms.astype(np.float32),k)+1e-4;fill=np.dstack([nd.gaussian_filter(small[...,c]*ms,k)/ww for c in range(3)]);fill=np.dstack([nd.zoom(fill[...,c],(h/fill.shape[0],w/fill.shape[1]),order=1)[:h,:w] for c in range(3)])
        ma=nd.gaussian_filter(m.astype(np.float32),1.2)[...,None];gas=a*(1-ma)+fill*ma
        # measure each star in linear light: peak above the gas, colour, and width from its total light, so the redrawn star carries the same light
        la=lin(a).astype(np.float32);lf=lin(np.clip(fill,0,1)).astype(np.float32);ex=np.clip(la-lf,0,None);eL=ex.max(2);pk_=nd.maximum_filter(eL,3)[y,x];tot=nd.uniform_filter(eL,2*r+1)[y,x]*(2*r+1)**2
        sig=np.sqrt(tot/np.maximum(pk_,.004)/(2*np.pi));cs=np.dstack([nd.uniform_filter(ex[...,c],5) for c in range(3)])[y,x];col=cs/np.maximum(cs.max(1),1e-4)[:,None]
        stars=np.column_stack([x/w,1-y/h,np.sqrt(np.clip(pk_,0,1)),np.sqrt(np.clip(col,0,1)),np.clip(sig*10,5,255)]).astype(np.float32)
    # depth in 0..1 (1 is nearest to the viewer), built at 1024
    dw,dh=(1024,round(1024*h/w)) if w>=h else (round(1024*w/h),1024);sL=np.asarray(Image.fromarray((np.clip(gas,0,1)*255).astype('uint8')).resize((dw,dh),Image.LANCZOS)).astype(np.float32)/255;l=sL.max(2);yy,xx=np.mgrid[0:1:dh*1j,0:1:dw*1j];asp=dw/dh;cx,cy=(xx-.5)*2,(yy-.5)*2
    b1,b2,b3=(nd.gaussian_filter(l,dw/q) for q in(140,45,14));n=fbm(dh,dw,7)
    if kind=='cliffs': # warm gas wall in front, blue cavity far behind
        warm=nd.gaussian_filter(np.clip((sL[...,0]-sL[...,2])*2.2+.5,0,1),dw/90);d=.08+.52*warm*sm(.15,.75,yy+warm*.25)+.22*yy+.18*(b1-b3)+.12*n
    elif kind=='pillars':
        warm=nd.gaussian_filter(np.clip((sL[...,0]-sL[...,2])*2.0+.45,0,1),dw/70);d=.05+.68*warm+.2*(b1-b3)+.15*n
    elif kind=='shell': # a bubble of gas seen from outside: the middle bulges toward the viewer and the rim falls away softly
        r=np.hypot((xx-.5)*2*max(1,asp),(yy-.5)*2/min(1,asp));d=.3+.46*np.exp(-(r/.62)**2)+.2*(b1-b3)+.14*(n-.5)
    elif kind=='bowl': # bright centre is the deep hollow, outer clouds curl forward
        d=.72-.62*nd.gaussian_filter(l,dw/9)/max(.3,nd.gaussian_filter(l,dw/9).max())+.35*(b1-b3)+.22*(n-.5)
    elif kind=='gas': d=.25+.55*b2/b2.max()+.3*(n-.5)
    elif kind=='edge': # disc seen almost edge on: the near side is the dust lane, the far side is just above it
        line=.085*cx+.03;d=.5+.45*np.clip((cy-line)/.13,-1,1)*np.exp(-(cy/.55)**4)
    elif kind=='disc':
        if i=='andromeda': d=.5+.46*np.clip(cy*1.35,-1,1)
        else: d=.5+.20*cx*.6+.16*cy+.10*(b1-b3)+.12*np.exp(-((cx-.0)**2+cy**2)*14)
    elif kind=='group':
        d=np.full(l.shape,.4); # each galaxy at its own depth; the left one is a much nearer neighbour
        for (px,py,q,s) in((.19,.73,.98,.17),(.66,.22,.22,.13),(.60,.42,.42,.09),(.66,.47,.36,.09),(.62,.84,.28,.10)): e=np.exp(-(((xx-px)/s)**2+((yy-py)/s)**2)**2);d=d*(1-e)+q*e
    else: # deep field: every galaxy keeps one depth of its own
        k=nd.gaussian_filter(l,1.2);lab,nn=nd.label(k>.16);idx=nd.distance_transform_edt(lab==0,return_distances=False,return_indices=True);lab=lab[tuple(idx)];r=np.random.default_rng(5).random(nn+1);size=nd.sum(np.ones_like(l),lab,range(nn+1));dep=np.clip(.06+.55*r+.3*sm(100,9000,size),0,1);d=dep[lab];quads=(lab,k,d)
    d=np.clip(d,.02,.98)
    if kind not in('field',):d=.75*nd.gaussian_filter(d,16 if kind in('cliffs','pillars') else 12)+.25*nd.gaussian_filter(d,4)
    # edge: distance from the border, broken up by noise and by the gas itself, so no straight side survives
    e=np.minimum(np.minimum(xx,1-xx)*min(asp,1.6),np.minimum(yy,1-yy)/max(1/1.6,min(asp,1)) if asp<1 else np.minimum(yy,1-yy))
    corner=np.clip(1-(np.abs(cx)**3+np.abs(cy)**3)**(1/3),0,1)*.5;e=np.minimum(e,corner*1.15)
    n2=fbm(dh,dw,21,3);k={'shell':.6,'disc':.5,'edge':.45,'field':.9}.get(kind,1.);al=sm(.0,.13*k,e-.07*k*n2+.03*b2*k);al*=sm(0,.035,np.minimum(np.minimum(xx,1-xx),np.minimum(yy,1-yy)))
    os.makedirs(O,exist_ok=True)
    A=np.asarray(Image.fromarray((al*255).astype('uint8')).resize((w,h),Image.BICUBIC)).astype(np.float32)/255
    c=lin(np.clip((gas-bl)/(1-bl),0,1));lum=c.max(2,keepdims=True)
    if kind in('shell','disc','edge','field','group'):c*=sm(.0,.02,lum) # empty sky between objects goes fully clear
    c*=A[...,None];q=Image.fromarray((enc(c)*255+.5).clip(0,255).astype('uint8'))
    for lev,m,ql in(('ultra',4096,86),('high',2048,86),('low',1024,80)):os.makedirs(O+lev,exist_ok=True);ImageOps.contain(q,(m,m),Image.LANCZOS).save(O+f'{lev}/{i}.webp',quality=ql,method=4)
    dm=np.dstack([d,al,b2/max(b2.max(),.01)]);Image.fromarray((dm*255+.5).astype('uint8')).save(O+f'{i}_d.webp',lossless=True,method=3) if kind=='field' else Image.fromarray((dm*255+.5).astype('uint8')).resize((dw//2,dh//2),Image.LANCZOS).save(O+f'{i}_d.webp',quality=95,method=4)
    if kind=='field': # one card per galaxy: its box in the picture and its depth
        lab,k,d0=quads;D8=np.asarray(Image.open(O+f'{i}_d.webp').convert('RGB'))[...,0];lit=np.where(k>.045,lab,0);bx=nd.find_objects(lit);out=[]
        for q,b in enumerate(bx,1):
            if b is None:continue
            y0,y1,x0,x1=max(b[0].start-2,0),min(b[0].stop+2,dh),max(b[1].start-2,0),min(b[1].stop+2,dw);cy_,cx_=(y0+y1)//2,(x0+x1)//2;ys,xs=np.nonzero(lab[y0:y1,x0:x1]==q);out.append((x0/dw*65535,(1-y1/dh)*65535,x1/dw*65535,(1-y0/dh)*65535,D8[y0+ys[0],x0+xs[0]]))
        np.array(out,dtype='<u2').tofile(O+i+'_q.bin');print('cards',len(out))
    if len(stars):
        px=(stars[:,0]*(dw-1)).astype(int);py=((1-stars[:,1])*(dh-1)).astype(int);fa=al[py,px];z=d[py,px];rg=np.random.default_rng(3);z=z+rg.normal(0,.22,len(z));z=np.where((z<0)|(z>1),rg.random(len(z)),z)
        if kind in('disc','edge'):z=np.where(stars[:,2]>.6,rg.random(len(z)),z)
        kp=fa>.06;st,z,fa=stars[kp],z[kp],fa[kp]
        rec=np.zeros(len(st),dtype=[('x','<u2'),('y','<u2'),('z','u1'),('c','u1',3),('a','u1'),('p','u1')]);rec['x']=st[:,0]*65535;rec['y']=st[:,1]*65535;rec['z']=z*255;rec['c']=np.clip(st[:,3:6],0,1)*255;rec['a']=np.clip(st[:,2]*np.sqrt(np.clip(fa,0,1)),0,1)*255;rec['p']=st[:,6];rec.tofile(O+i+'.bin')
    print(i,'median width px',round(float(np.median(stars[:,6]))/10,1) if len(stars) else '',(w,h),'stars',len(stars),'aspect',round(w/h,4))
main(sys.argv[2])
