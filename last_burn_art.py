"""Rebake the original space textures with numpy and Pillow. No runtime dependencies."""
from pathlib import Path
import numpy as np
from PIL import Image

OUT = Path(__file__).parent / 'assets/last_burn'


def noise(shape, seed, scale=5):
    rng = np.random.default_rng(seed)
    h,w = shape
    field = np.zeros(shape, dtype='f')
    for i in range(8):
        n = scale * 2**i
        tile = Image.fromarray(rng.standard_normal((n,round(n*w/h))).astype('f'))
        field += np.asarray(tile.resize((w,h),Image.Resampling.BICUBIC)) * .64**i
    return field


def paint(name, rgb, alpha=None):
    if alpha is not None:
        rgb = np.dstack((rgb,alpha))
    Image.fromarray(np.uint8(rgb.clip(0,255))).save(OUT / (name+'.png'))


def sky():
    y,x = np.mgrid[-1:1:1080j,-1:1:1920j].astype('f')
    f = noise(x.shape,45)
    g = noise(x.shape,50,9)
    lane = y + .62*x - .24 + f*.13
    clouds = np.exp(-lane**2*4) * np.maximum(.2,1+.28*g+.3*f)**2
    blue = (.5+.5*np.sin(x*4+y+f*.42))[...,None]
    rgb = [4,8,24]+clouds[...,None]*(blue*[7,34,52]+(1-blue)*[39,17,60])
    rgb += np.exp(-abs(lane)*11)[...,None]*[12,22,32]
    rng = np.random.default_rng(42)
    rgb += rng.normal(0,1.3,(*x.shape,1))
    for _ in range(7200):
        i,j = rng.integers([10,10],[1070,1910])
        b = rng.random()**5
        rgb[i,j] += 23+b*145
        if b>.93:
            rgb[i-5:i+6,j-5:j+6] += np.exp(-np.sum(np.mgrid[-5:6,-5:6]**2,axis=0)*.24)[...,None]*[28,54,76]
    Image.fromarray(np.uint8(rgb.clip(0,255))).save(OUT/'sky.jpg',quality=94)


def sphere(kind, seed, tint, warm):
    y,x = np.mgrid[-1.5:1.5:768j,-1.5:1.5:768j].astype('f')
    r = np.hypot(x,y)
    z = np.sqrt(np.maximum(0,1-r*r))
    f = noise(x.shape,seed,10)
    g = noise(x.shape,seed+20,26)
    light = np.maximum(0,-.8*x-.52*y+.26*z)
    rim = np.exp(-abs(1-r)*24)
    if kind in ('sun','red','dwarf'):
        gas = .45*f+.22*g+.6*z
        plasma = np.exp(-np.maximum(r-1,0)*7)*(1+.25*g+.26*f)
        rgb = np.array(tint)+gas[...,None]*warm
        rgb += rim[...,None]*[65,80,40]
        alpha = (plasma*200+rim*180)*(1.5-r)*2
    else:
        if kind == 'giant':
            lat = np.arcsin(np.clip(.34*x+y*.91+.18*z+.019*f+.005*g,-1,1))
            field = .45*np.sin(23*lat)+.21*np.sin(73*lat)+.2*f+.1*g
        else:
            field = .34*f+.18*g+.25*np.tanh(6*(f-.3))
        base = tint+field[...,None]*warm
        rgb = [10,13,35]+base*(light**.8)[...,None]
        rgb += (rim*(.2+light)+light*(1-z)**3)[...,None]*[125,169,190]
        alpha = (np.exp(-abs(r-1)*11)*85+rim*100)*(1.5-r)*2
    rgb[r>1] = tint
    paint(kind,rgb,np.where(r<1,255,alpha))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    sky()
    for i,(name,base,variation) in enumerate([
        ('giant',[215,122,75],[85,106,96]),('ice',[55,150,202],[97,94,58]),
        ('rock',[194,80,52],[64,61,45]),('moon',[145,129,180],[57,57,55]),
        ('sun',[255,162,43],[46,79,115]),('red',[255,88,36],[58,69,34]),
        ('dwarf',[164,223,255],[59,51,60]),('asteroid',[147,112,97],[72,70,62]),
        ('comet',[91,202,234],[55,41,44])]):
        sphere(name,i,base,variation)
