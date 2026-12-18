"""Original background subtraction demo (motion regions, not persistent identities)."""
import argparse
import cv2
def main():
    p=argparse.ArgumentParser();p.add_argument('video');a=p.parse_args()
    cap=cv2.VideoCapture(a.video)
    if not cap.isOpened(): raise FileNotFoundError(a.video)
    subtract=cv2.createBackgroundSubtractorMOG2()
    try:
        while True:
            ok, frame=cap.read()
            if not ok: break
            mask=subtract.apply(frame)
            contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                if cv2.contourArea(c)<500: continue
                x,y,w,h=cv2.boundingRect(c);cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
            cv2.imshow('Motion',frame)
            if cv2.waitKey(1)&255==ord('q'): break
    finally: cap.release();cv2.destroyAllWindows()
if __name__=='__main__':main()
