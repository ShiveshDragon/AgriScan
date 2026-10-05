"""Basic visual screening and estimated spot marking; not a trained leaf classifier.
Adapted from the supplied pixel_analysis.py. Colour masks do not diagnose disease.
"""
import cv2
import numpy as np
from PIL import ImageDraw
from .detection import HEALTHY_CLASSES


def screen_leaf_image(image):
    sample = image.copy()
    sample.thumbnail((640, 640))
    rgb = np.asarray(sample)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    # Includes yellow/brown foliage as well as green. Never use this to choose
    # a disease label or to infer healthy status.
    foliage = (h >= 10) & (h <= 95) & (s > 35) & (v > 35)
    coverage = float(foliage.mean())
    texture = float(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).std())
    passed = coverage >= .015 and texture >= 7
    return {'passed': bool(passed), 'foliage_colour_fraction': round(coverage, 4), 'intensity_std': round(texture, 2), 'method': 'Basic colour and texture screening; not a trained leaf/non-leaf classifier'}


def circle_regions(image, detections):
    output = image.copy()
    draw = ImageDraw.Draw(output)
    thickness = max(3, round(max(image.size) / 300))
    for number, detection in enumerate(detections, 1):
        detection['number'] = number
        detection['status'] = 'Healthy' if detection['class'] in HEALTHY_CLASSES else 'Affected'
        detection['circles'] = []
        if detection['status'] == 'Healthy':
            continue
        x1,y1,x2,y2 = detection['bbox_xyxy']
        x1,y1=max(0,int(x1)),max(0,int(y1))
        x2,y2=min(image.width,int(x2)),min(image.height,int(y2))
        if x2 <= x1 or y2 <= y1:
            continue
        crop=np.asarray(image.crop((x1,y1,x2,y2)))
        hsv=cv2.cvtColor(crop,cv2.COLOR_RGB2HSV)
        h,s,v=cv2.split(hsv)
        leaf=((h>=20)&(h<=95)&(s>35)&(v>40)).astype('uint8')*255
        leaf=cv2.morphologyEx(leaf,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
        contours,_=cv2.findContours(leaf,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        support=np.zeros_like(leaf)
        for contour in contours:
            if cv2.contourArea(contour)>=crop.shape[0]*crop.shape[1]*.01:
                cv2.drawContours(support,[contour],-1,255,cv2.FILLED)
        abnormal=(((h<25)&(s>70)&(v<180))|((h>=10)&(h<35)&(s>90)&(v>70))|((v<85)&(s>50))) & (support>0)
        mask=cv2.morphologyEx(abnormal.astype('uint8')*255,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        contours=sorted(contours,key=cv2.contourArea,reverse=True)
        for contour in contours[:8]:
            area=cv2.contourArea(contour)
            if not max(12,crop.shape[0]*crop.shape[1]*.001)<=area<=crop.shape[0]*crop.shape[1]*.35:
                continue
            (cx,cy),radius=cv2.minEnclosingCircle(contour)
            cx,cy=cx+x1,cy+y1
            radius=max(radius+4,8)
            bounds=[max(0,cx-radius),max(0,cy-radius),min(image.width-1,cx+radius),min(image.height-1,cy+radius)]
            draw.ellipse(bounds,outline='#db2828',width=thickness)
            detection['circles'].append({'bounds_xyxy': [round(a,1) for a in bounds], 'kind': 'Estimated discoloured spot'})
        if not detection['circles']:
            bounds=[x1,y1,x2,y2]
            draw.ellipse(bounds,outline='#db2828',width=thickness)
            detection['circles'].append({'bounds_xyxy': bounds,'kind':'Detected leaf region; spot not localised'})
        # A number connects the marked leaf to the result below the photo.
        label=f' {number} '
        pos=(x1,max(0,y1-20))
        draw.rectangle(draw.textbbox(pos,label),fill='#db2828')
        draw.text(pos,label,fill='white')
    return output
