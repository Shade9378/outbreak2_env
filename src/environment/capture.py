"""Foreground-checked PCSX2 client-area screen capture."""
class PixelCapture:
    def __init__(self,hwnd):
        from tools.debug_recording import WindowsCapture
        import mss
        self.capture=WindowsCapture();self.hwnd=hwnd;self.screen=mss.mss()
        if hwnd not in [w['hwnd'] for w in self.capture.windows()]:
            self.screen.close();raise ValueError('Select a PCSX2 render-window HWND from the recorder')
    def __call__(self):
        import numpy as np
        from tools.extract_training_frames import image_array
        if self.capture.foreground()!=self.hwnd:raise RuntimeError('PCSX2 render window lost focus; stopping policy')
        shot=self.screen.grab(self.capture.region(self.hwnd))
        if self.capture.foreground()!=self.hwnd:raise RuntimeError('PCSX2 render window lost focus during capture; stopping policy')
        return image_array(np.asarray(shot)[:,:,:3][:,:,::-1].copy())
    def close(self):self.screen.close()
