from PIL import Image
from pathlib import Path
S=Path("/insomnia001/home/dp3449/vlm_context/dark_visual_knowledge/handcheck/ui/site/img")
O=Path("/insomnia001/home/dp3449/vlm_context/dark_visual_knowledge/handcheck/ui/review");O.mkdir(exist_ok=True)
ims=sorted(S.glob("*.jpg"))
for k in range(0,len(ims),36):
    sh=Image.new("RGB",(6*260,6*260),"white")
    for j,p in enumerate(ims[k:k+36]):
        im=Image.open(p);im.thumbnail((256,256));sh.paste(im,((j%6)*260,(j//6)*260))
    sh.save(O/f"s{k//36}.jpg",quality=80)
print(len(ims))
