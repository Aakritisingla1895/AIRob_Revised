"""Offline road image object detection, separate from the missing legacy YAD2K model."""
import argparse
from pathlib import Path
import csv
import json
from collections import defaultdict
import torch
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_tensor
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models import MobileNet_V3_Large_Weights

class RoadDataset(torch.utils.data.Dataset):
    def __init__(self, folder, csv_path, classes=None, limit=0):
        self.folder = Path(folder)
        self.rows = defaultdict(list)
        with open(csv_path, newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                if (self.folder / row['file']).is_file():
                    self.rows[row['file']].append(row)
        self.names = sorted(self.rows)
        if limit: self.names = self.names[:limit]
        self.classes = classes or sorted({r['class'] for rs in self.rows.values() for r in rs})
        if not self.names or not self.classes:
            raise ValueError("No matching annotated images: check CSV and image paths")
    def __len__(self): return len(self.names)
    def __getitem__(self, i):
        name = self.names[i]
        with Image.open(self.folder/name) as im: image = im.convert('RGB')
        w,h = image.size
        boxes, labels = [], []
        for r in self.rows[name]:
            x1,y1,x2,y2 = (float(r[k]) for k in ('x_min','y_min','x_max','y_max'))
            x1,x2 = max(0,x1),min(w,x2)
            y1,y2 = max(0,y1),min(h,y2)
            if x2>x1 and y2>y1 and r['class'] in self.classes:
                boxes.append([x1,y1,x2,y2]); labels.append(self.classes.index(r['class'])+1)
        return to_tensor(image), {'boxes':torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),'labels':torch.tensor(labels,dtype=torch.int64)}

def collate(batch): return tuple(zip(*batch))
def model_for(classes, pretrained=False):
    return fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=MobileNet_V3_Large_Weights.DEFAULT if pretrained else None,num_classes=len(classes)+1)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['audit','train','predict'])
    p.add_argument('--data',type=Path,default=Path(__file__).resolve().parent.parent/'berk_data')
    p.add_argument('--csv',type=Path)
    p.add_argument('--split',default='train')
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--pretrained-backbone',action='store_true')
    p.add_argument('--checkpoint',type=Path,default=Path(__file__).with_name('detector.pt'))
    p.add_argument('--output',type=Path,default=Path(__file__).with_name('predictions'))
    a=p.parse_args()
    folder=a.data/'images'/'100k'/a.split
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if a.mode in ('audit','train'):
        ds=RoadDataset(folder,a.csv or a.data/'labels.csv',limit=a.limit)
        print('Annotated images:',len(ds),'Classes:',ds.classes)
        if a.mode=='audit': return
        model=model_for(ds.classes,a.pretrained_backbone).to(device)
        loader=torch.utils.data.DataLoader(ds,batch_size=a.batch,shuffle=True,collate_fn=collate)
        optim=torch.optim.AdamW(model.parameters(),lr=0.0001)
        model.train()
        for epoch in range(a.epochs):
            total=0
            for images, targets in loader:
                losses=model([x.to(device) for x in images],[{k:v.to(device) for k,v in t.items()} for t in targets])
                loss=sum(losses.values())
                optim.zero_grad();loss.backward();optim.step();total+=loss.item()
            print('Epoch',epoch+1,'loss',total/len(loader))
            a.checkpoint.parent.mkdir(parents=True,exist_ok=True)
            torch.save({'classes':ds.classes,'weights':model.state_dict()},a.checkpoint)
    else:
        ck=torch.load(a.checkpoint,map_location=device,weights_only=True)
        model=model_for(ck['classes']).to(device)
        model.load_state_dict(ck['weights']);model.eval()
        a.output.mkdir(parents=True,exist_ok=True)
        names=sorted(p for p in folder.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png'))
        if a.limit: names=names[:a.limit]
        for path in names:
            with Image.open(path) as im: image=im.convert('RGB')
            with torch.inference_mode(): pred=model([to_tensor(image).to(device)])[0]
            draw=ImageDraw.Draw(image)
            for b,l,s in zip(pred['boxes'].cpu(),pred['labels'].cpu(),pred['scores'].cpu()):
                if s>=.5:
                    box=b.tolist();draw.rectangle(box,outline='red',width=3);draw.text(box[:2],f"{ck['classes'][int(l)-1]} {float(s):.2f}",fill='yellow')
            image.save(a.output/path.name)
        print('Saved',len(names),'images')
if __name__=='__main__': main()
