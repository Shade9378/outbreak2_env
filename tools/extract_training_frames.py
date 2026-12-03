"""Decode only selected video frames to compact grayscale training arrays.

The video is decoded once sequentially, not dumped or loaded into memory.
This optional operation reads recording video, never original game data.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from src.data_pipeline.demonstrations import digest

WIDTH,HEIGHT=64,48


def image_array(rgb):
    return np.asarray(Image.fromarray(rgb).convert('L').resize((WIDTH,HEIGHT)),dtype=np.uint8)[None,:,:]


def extract(folder,video=None):
    import imageio_ffmpeg
    folder=Path(folder);manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    if (folder/'pixels.npy').exists() or (folder/'next_pixels.npy').exists():raise ValueError('Pixel arrays already exist; use a fresh export')
    video=Path(video or Path(manifest['source_session'])/'pcsx2.mp4')
    with np.load(folder/'transitions.npz',allow_pickle=False) as z:
        indexes=z['video_frame'];next_indexes=z['next_video_frame'];valid=z['visual_mask'];next_valid=z['next_visual_mask']
    pixels=np.lib.format.open_memmap(folder/'pixels.npy',mode='w+',dtype=np.uint8,shape=(len(indexes),1,HEIGHT,WIDTH))
    following=np.lib.format.open_memmap(folder/'next_pixels.npy',mode='w+',dtype=np.uint8,shape=pixels.shape)
    pixels[:]=0;following[:]=0
    wanted={}
    for array,indices,mask in ((pixels,indexes,valid),(following,next_indexes,next_valid)):
        for row,(idx,ok) in enumerate(zip(indices,mask)):
            if ok and idx>=0:wanted.setdefault(int(idx),[]).append((array,row))
    if not wanted:raise ValueError('No causally usable visible video frames')
    reader=imageio_ffmpeg.read_frames(str(video),pix_fmt='rgb24')
    try:
        metadata=next(reader);width,height=metadata['size']
        for i,raw in enumerate(reader):
            if i in wanted:
                frame=image_array(np.frombuffer(raw,dtype=np.uint8).reshape(height,width,3))
                for array,row in wanted.pop(i):array[row]=frame
            if not wanted:break
    finally:reader.close()
    if wanted:raise ValueError('Video shorter than indexed frame metadata; discard pixel arrays and inspect session')
    pixels.flush();following.flush()
    manifest['vision']=dict(width=WIDTH,height=HEIGHT,channels=1,encoding='grayscale_uint8',video_sha256=digest(video),
                            pixels_sha256=digest(folder/'pixels.npy'),next_pixels_sha256=digest(folder/'next_pixels.npy'))
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return manifest['vision']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset',type=Path);p.add_argument('--video',type=Path)
    a=p.parse_args();print(json.dumps(extract(a.dataset,a.video),indent=2))
