"""Movement and contact for the light table, driven by the same arc length as the sand."""
import math
import cv2 as cv
import numpy as np
from lightsand import W, H, FPS
from shadowhand import ShadowHand, FINGERS, hm


def motion(marks):
    """A lifted transfer, then samples of just this mark. No connecting brush lines."""
    prev = np.array([W+145.,H*.59])
    pose = 'fist'
    for i,m in enumerate(marks):
        start = m.path[0,:2]
        delta = start - prev
        gap = np.linalg.norm(delta)
        arc = np.array([delta[1],-delta[0]]) / max(1,gap)
        # Avoid mechanical zigzags. The upper arm swings, the wrist follows.
        side = 1 if delta[0]>0 else -1
        high = min(.96,.26+gap/420)
        moving = max(3,round(2.3+gap/61))
        if m.gesture != pose:
            moving = max(moving,9)
            high = max(high,.84)
        for j in range(moving):
            u = (j+1)/(moving+1)
            bell = math.sin(math.pi*u)
            p = prev + delta*(u*u*(3-2*u)) + arc*side*min(57,gap*.14)*bell**2
            yield i,p,high*bell,-1
        length = m.distance[-1]
        if m.gesture in ('fist','flat'):
            speed = 63 if i<12 else 44
        elif m.gesture == 'pair':
            speed = 38
        elif m.chapter in ('眉弓与眼睛','画镜框','镜片和鼻梁','笑容','挑亮收笔'):
            speed = 18
        else:
            speed = 25+min(14, length/37)
        speed *= 1+.065*math.sin(i*3.67)
        n = max(4,round(2.25 + length/speed))
        u = np.linspace(0,1,n)
        # A little extra time to plant the pad, ease through bends and let go.
        ease = u + .74*u*(1-u)*(2*u-1)
        indices = np.searchsorted(m.distance,ease*length).clip(0,len(m.path)-1)
        for k in indices:
            yield i,m.path[k,:2],0,int(k)
        prev = m.path[-1,:2]
        pose = m.gesture
    for u in np.linspace(0,1,31):
        p = prev + (np.array([W+70,H+130])-prev) * u*u*(3-2*u)
        p[1] -= 75*math.sin(math.pi*u)**2
        yield len(marks),p,min(1.,u*4),-1
    for _ in range(FPS*4):
        yield len(marks),p,1.,-1


class Artist(ShadowHand):
    """The finger joints are articulated in 3D. Project their shadows onto the glass."""
    def __init__(self):
        super().__init__(W,H,[2190,1950])
        self.random = np.random.default_rng(32)
        self.sparks = np.empty((0,5),np.float32)

    def grains(self,frame,mark,active):
        # Loose falling grains scatter and come to rest over a few frames.
        p = self.sparks
        if len(p):
            p[:,:2] += p[:,2:4]
            p[:,2:4] *= .67
            p[:,4] -= 1
            p = p[p[:,4]>0]
        if active:
            pour = mark.gesture in ('fist','pinch')
            spread = np.clip(mark.path[:,2].max(),5,138)
            n = int(spread*1.45) if pour else 20
            dots = self.random.standard_normal((n,5),dtype=np.float32)
            dots[:,:2] *= spread*(.57 if pour else .44)
            dots[:,:2] += self.xy
            dots[:,2:4] = (dots[:,:2]-self.xy)*.062 + dots[:,2:4]*1.4
            dots[:,4] = self.random.uniform(3,8,n)
            p = np.vstack([p,dots])
        self.sparks = p
        if len(p):
            x,y = np.int32(p[:,:2]).T
            inside=(x>0)&(x<W-1)&(y>0)&(y<H-1)
            x,y=x[inside],y[inside]
            fade=np.minimum(1,p[inside,4:5]/5)
            frame[y,x]=frame[y,x]*(1-.8*fade)
            frame[y+1,x]=frame[y+1,x]*(1-.33*fade)

    def composite(self, frame):
        if self.xy[0] > W+110 or self.xy[1] > H+110:
            return
        J,anc = self.params()
        ang = self.angle()
        ca,sa = math.cos(ang),math.sin(ang)
        # Slightly oblique to the marks so that the viewer can see the contact point.
        scale = 11.15*(1+.035*self.lift)
        matrix = scale*np.array([[ca,sa],[sa,-ca]])
        origin = self.xy*.5
        def project(p):
            return origin+matrix@(np.asarray(p[:2])-anc[:2])
        shapes = []
        def bone(a,b,r,s):
            shapes.append((project(a),project(b),r*scale,s*scale))
        bone((1.25,-.1),(5.5,.08),3.23,3.36)
        bone((5,.01),(10.4,.05),3.38,2.21)
        bone((5.4,-1.7),J['thumb'][1],2.08,1.22)
        web = .31*J['thumb'][1]+.69*J['thumb'][2]
        bone((4.2,-2.01),web,1.48,.92)
        bone((6.2,-1.31),(8.55,-1.0),2.07,1.63)
        for n in FINGERS:
            a=J[n][0]
            bone((4.6,a[1]*.84),a,1.38,.96)
        for name,points in J.items():
            rad = np.array(hm.RAD[name])*[1.16,1.1,1.05,1.1]
            for i in range(3):
                bone(points[i],points[i+1],rad[i],rad[i+1])
        # Keep the wrist and forearm continuously attached all the way to the table edge.
        wrist=project((10.4,.05))
        axis=self.SH*.5-wrist
        axis/=max(1,np.linalg.norm(axis))
        length=min((W/2+74-wrist[0])/max(.001,axis[0]),(H/2+74-wrist[1])/max(.001,axis[1]))
        end=wrist+axis*max(0,length)
        shapes.append((wrist,end,2.22*scale,min(4.48,2.22+.006*max(0,length))*scale))
        bounds=np.array([p for s in shapes for p in s[:2]])
        x0,y0=np.maximum(0,np.int32(bounds.min(axis=0))-83)
        x1,y1=np.minimum([W//2,H//2],np.int32(bounds.max(axis=0))+84)
        if x1<=x0 or y1<=y0:
            return
        mask=np.zeros((y1-y0,x1-x0),np.uint8)
        offset=np.array([x0,y0])
        for a,b,r1,r2 in shapes:
            a,b=a-offset,b-offset
            diff=b-a
            v=np.array([-diff[1],diff[0]]) / max(.001,np.linalg.norm(diff))
            poly=np.int32(np.array([a+v*r1,b+v*r2,b-v*r2,a-v*r1])*16)
            cv.fillConvexPoly(mask,poly,255,cv.LINE_AA,4)
            for p,r in ((a,r1),(b,r2)):
                cv.circle(mask,tuple(np.int32(p*16)),round(r*16),255,-1,cv.LINE_AA,4)
        # Contact remains sharp. Penumbra gets broader up the hand and as the wrist lifts.
        core = cv.GaussianBlur(mask,(0,0),2.12)
        core = cv.convertScaleAbs(np.maximum(core,70)-70,alpha=2.24)
        lift = float(self.lift)
        pour = self.wt['pinch'] + self.wt['fist']
        softness = .74+lift*3.3+pour*.85
        sharp = cv.GaussianBlur(core,(0,0),softness)
        tiny = cv.resize(core,None,fx=.25,fy=.25,interpolation=cv.INTER_AREA)
        broad = cv.resize(cv.GaussianBlur(tiny,(0,0),1.7+lift), (x1-x0,y1-y0))
        dx=np.arange(x0,x1,dtype=np.float32)-float(origin[0])
        dy=np.arange(y0,y1,dtype=np.float32)[:,None]-float(origin[1])
        height=np.clip((ca*dx+sa*dy+12)/290.,0,1)
        alpha=(sharp*(1-height)+broad*height) * ((.993-.095*lift)-.094*height**2)
        speed=float(np.linalg.norm(self.vel))
        if speed>11:
            vec=self.vel*(min(9,speed*.165)/speed)
            n=1+int(max(abs(vec)))
            kernel=np.zeros((2*n+1,2*n+1),np.float32)
            cv.line(kernel,tuple(np.int32(n-vec)),tuple(np.int32(n+vec)),1,1)
            alpha=cv.filter2D(alpha,-1,kernel/kernel.sum())
        roi=frame[y0*2:y1*2,x0*2:x1*2]
        a=cv.resize(alpha,(roi.shape[1],roi.shape[0]))*(1./255)
        # Colour the skin rim with the warm light passing through the fingers.
        edge=cv.GaussianBlur(sharp,(0,0),2.4)
        rim=cv.subtract(sharp,edge)
        shadow=cv.merge([cv.add(rim,5), cv.addWeighted(rim,.82,rim,0,8),cv.addWeighted(rim,1.82,rim,0,14)])
        shadow=cv.resize(shadow,(roi.shape[1],roi.shape[0]))
        cv.blendLinear(shadow,roi,a,1-a,dst=roi)
